"""Open-loop SE(3) replay of baseline increments; NOT closed-loop LIO."""
import argparse
import copy
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from train_smoke import GRU, TARGETS, HOLDOUT, jacobian_times, metrics

# Extra held-out validation geometries for selecting a conservative gain.
PROXY = {"plane", "corridor", "polar"}


def read_routes(path):
    groups = defaultdict(list)
    with path.open() as f:
        reader = csv.DictReader(f)
        features = [k for k in reader.fieldnames if k.startswith("f_")]
        if len(features) != 34 or not set(TARGETS) <= set(reader.fieldnames):
            raise ValueError("Unexpected schema")
        for r in reader:
            # Do not silently drop a scan and then compose across a gap.
            if r["valid"] != "1" or r["stamp_ns"] != r["estimate_stamp_ns"]:
                raise ValueError("Invalid scan; segment handling required")
            x = np.array([float(r[k]) for k in features])
            y = np.array([float(r[k]) for k in TARGETS])
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Nonfinite row")
            groups[r["scenario"], int(r["seed"])].append((int(r["scan"]), x, y))
    routes = {}
    for key, rows in groups.items():
        rows.sort(key=lambda a: a[0])
        if [a[0] for a in rows] != list(range(1, len(rows)+1)):
            raise ValueError("Non-contiguous scan sequence")
        routes[key] = (np.stack([a[1] for a in rows]), np.stack([a[2] for a in rows]))
    return features, routes


def windows(x, w):
    return np.stack([x[i-w+1:i+1] for i in range(w-1, len(x))])


def trajectory(t, r, correction):
    """Compose increments with right SE3 correction, common identity start."""
    ct = t + r.apply(jacobian_times(correction[:, 3:], correction[:, :3]))
    cr = r * Rotation.from_rotvec(correction[:, 3:])
    p = np.zeros(3)
    q = Rotation.identity()
    positions, rotations = [p.copy()], [q.as_quat()]
    for dt, dr in zip(ct, cr):
        p = p + q.apply(dt)
        q = q * dr
        positions.append(p.copy())
        rotations.append(q.as_quat())
    return np.stack(positions), Rotation.from_quat(rotations)


def score(x, y, pred, features):
    t = x[:, [features.index("f_increment_t_" + a) for a in "xyz"]]
    r = Rotation.from_rotvec(x[:, [features.index("f_increment_r_" + a) for a in "xyz"]])
    gt, gr = trajectory(t, r, y)
    pp, pr = trajectory(t, r, pred)
    d = np.linalg.norm(pp-gt, axis=1)
    angle = np.degrees((pr.inv()*gr).magnitude())
    length = np.linalg.norm(np.diff(gt, axis=0), axis=1).sum()
    return {**metrics(y, pred),
            "ate_m": float(np.sqrt(np.mean(d[1:]**2))),
            "terminal_m": float(d[-1]),
            "terminal_deg": float(angle[-1]),
            "distance_m": float(length),
            "terminal_percent": float(100*d[-1]/max(length, 1e-12))}


def aggregate(rows):
    return {k: float(np.mean([r[k] for r in rows]))
            for k in ("ate_m", "terminal_m", "terminal_deg", "terminal_percent",
                      "translation_tangent_rmse_mm", "rotation_tangent_rmse_deg")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--val-seeds", type=int, default=3)
    p.add_argument("--test-seeds", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    features, routes = read_routes(a.csv)
    seeds = sorted({k[1] for k in routes})
    if min(a.window, a.epochs, a.val_seeds, a.test_seeds) < 1 or len(seeds) < a.val_seeds+a.test_seeds+2:
        p.error("Insufficient independent seeds or invalid settings")
    train = set(seeds[:-(a.val_seeds+a.test_seeds)])
    val = set(seeds[-(a.val_seeds+a.test_seeds):-a.test_seeds])
    test = set(seeds[-a.test_seeds:])
    sets = defaultdict(dict)
    for (scene, seed), (x, y) in routes.items():
        if len(x) < a.window:
            raise ValueError("Too short route")
        if seed in train and scene not in HOLDOUT | PROXY:
            sets["train"][scene, seed] = (x, y)
        elif seed in val and scene not in HOLDOUT:
            sets["val_proxy" if scene in PROXY else "val_seen"][scene, seed] = (x, y)
        elif seed in test:
            sets["test_geometry" if scene in HOLDOUT else "test_motion"][scene, seed] = (x, y)
    if any(not sets[k] for k in ("train", "val_seen", "val_proxy", "test_motion", "test_geometry")):
        raise ValueError("Empty split")
    def collect(group):
        return (np.concatenate([windows(x, a.window) for x,y in group.values()]),
                np.concatenate([y[a.window-1:] for x,y in group.values()]))
    xt, yt = collect(sets["train"])
    xv, yv = collect(sets["val_seen"])
    xm, xs = xt.mean((0,1)), np.maximum(xt.std((0,1)), 1e-12)
    ym, ys = yt.mean(0), np.maximum(yt.std(0), 1e-6)
    norm = lambda x: np.clip((x-xm)/xs, -15, 15)
    tensor = lambda x: torch.tensor(x, dtype=torch.float32)
    tx, ty = tensor(norm(xt)), tensor((yt-ym)/ys)
    vx, vy = tensor(norm(xv)), tensor((yv-ym)/ys)
    z = np.column_stack([norm(xt).reshape(len(xt), -1), np.ones(len(xt))])
    penalty = np.eye(z.shape[1])*10
    penalty[-1,-1] = 0
    ridge = np.linalg.solve(z.T@z+penalty, z.T@((yt-ym)/ys))
    model = GRU(len(features))
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    loss = nn.MSELoss()
    best, state = float("inf"), None
    for epoch in range(a.epochs):
        model.train()
        for ids in np.array_split(rng.permutation(len(tx)), max(1,(len(tx)+127)//128)):
            opt.zero_grad()
            l = loss(model(tx[ids]), ty[ids])
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss(model(vx), vy).item()
        if v < best:
            best, state = v, copy.deepcopy(model.state_dict())
    if state is None:
        raise RuntimeError("Training failed")
    model.load_state_dict(state)
    model.eval()
    def predict(x):
        w = norm(windows(x,a.window))
        zz = np.column_stack([w.reshape(len(w),-1), np.ones(len(w))])
        with torch.no_grad():
            g = model(tensor(w)).numpy()*ys+ym
        pad = np.zeros((a.window-1,6))
        return {"zero": np.zeros((len(x),6)),
                "ridge": np.vstack([pad,(zz@ridge)*ys+ym]),
                "gru": np.vstack([pad,g])}
    cache = {split: [(key,x,y,predict(x)) for key,(x,y) in group.items()]
             for split,group in sets.items() if split != "train"}
    # A single scalar gain is chosen on validation only. Require mean ATE,
    # terminal position/rotation and step RMSE not to worsen >5% in ANY
    # validation scene. Among feasible gains minimize mean ATE ratio.
    # This is a conservative screening rule, not a calibrated safety guarantee.
    valrows = cache["val_seen"] + cache["val_proxy"]
    def by_scene(rows, model_name, gain):
        groups = defaultdict(list)
        for key,x,y,preds in rows:
            groups[key[0]].append(score(x,y,preds[model_name]*gain,features))
        return {k: aggregate(v) for k,v in groups.items()}
    base = by_scene(valrows,"zero",0)
    chosen = {}
    for name in ("ridge","gru"):
        candidates = []
        for gain in (0.,.25,.5,.75,1.):
            res = by_scene(valrows,name,gain)
            checks = ("ate_m","terminal_m","terminal_deg","translation_tangent_rmse_mm",
                      "rotation_tangent_rmse_deg")
            safe = all(res[s][k] <= 1.05*base[s][k]+1e-10 for s in base for k in checks)
            objective = np.mean([res[s]["ate_m"]/max(base[s]["ate_m"],1e-12) for s in base])
            if safe:
                candidates.append((objective,gain))
        chosen[name] = min(candidates)[1]
    # Adaptive translation-only screening. Preserve LIO rotation; weak
    # observability is necessary evidence to intervene, not proof of error.
    # Raw information eigenvalue ratio is a heuristic (mixed metric units).
    imin, imax = features.index("f_info_min"), features.index("f_info_max")
    def ratio(x):
        return np.maximum(x[:, imin], 0.)/np.maximum(x[:, imax], 1e-12)
    train_ratios = np.concatenate([ratio(x) for x,y in sets["train"].values()])
    thresholds = np.unique(np.quantile(train_ratios, [.1,.25,.5]))
    def adapt(x, pred, gain, threshold):
        out = np.zeros_like(pred)
        mask = (ratio(x) <= threshold) & (x[:, imax] > 0)
        out[mask, :3] = gain*pred[mask, :3]
        return out
    def adaptive_scene(rows, name, gain, threshold):
        groups = defaultdict(list)
        for key,x,y,preds in rows:
            groups[key[0]].append(score(x,y,adapt(x,preds[name],gain,threshold),features))
        return {k: aggregate(v) for k,v in groups.items()}
    adaptive = {}
    for name in ("ridge","gru"):
        candidates = [(1.,0.,float(thresholds[0]))]
        for threshold in thresholds:
            for gain in (.25,.5,1.):
                res = adaptive_scene(valrows,name,gain,threshold)
                checks = ("ate_m","terminal_m","terminal_deg","translation_tangent_rmse_mm")
                safe = all(res[s][k] <= 1.05*base[s][k]+1e-10 for s in base for k in checks)
                objective = np.mean([res[s]["ate_m"]/max(base[s]["ate_m"],1e-12) for s in base])
                if safe:
                    candidates.append((float(objective),gain,float(threshold)))
        _, gain, threshold = min(candidates)
        adaptive[name] = {"gain":gain,"threshold":threshold}
    print("validation-selected gains:", chosen, "proxy scenes:", sorted(PROXY))
    print("adaptive translation-only:", adaptive)
    print("observability ratio by split and scene (p10,p50,p90):")
    for split, rows in cache.items():
        scene_ratios = defaultdict(list)
        for key,x,y,preds in rows:
            scene_ratios[key[0]].append(ratio(x))
        for scene, values in sorted(scene_ratios.items()):
            print(split, scene, np.quantile(np.concatenate(values), [.1,.5,.9]))
    report = {"scope":"open-loop SE3 composition, frozen baseline increments, no map feedback",
              "train_seeds":sorted(train),"validation_seeds":sorted(val),"test_seeds":sorted(test),
              "proxy_scenes":sorted(PROXY),"heldout_scenes":sorted(HOLDOUT),
              "gain":chosen,"adaptive":adaptive,"splits":{}}
    for split, rows in cache.items():
        results = defaultdict(list)
        detail = []
        for key,x,y,preds in rows:
            preds["ridge_gated"] = preds["ridge"]*chosen["ridge"]
            preds["gru_gated"] = preds["gru"]*chosen["gru"]
            for name in ("ridge","gru"):
                cfg = adaptive[name]
                preds[name+"_adaptive"] = adapt(x,preds[name],cfg["gain"],cfg["threshold"])
            rr = {name:score(x,y,pred,features) for name,pred in preds.items()}
            detail.append({"scene":key[0],"seed":key[1],"models":rr})
            for name, result in rr.items():
                results[name].append(result)
        summary = {k:aggregate(v) for k,v in results.items()}
        report["splits"][split] = {"routes":detail,"mean":summary}
        print("\n",split,"routes",len(rows))
        for name,r in summary.items():
            print(f"{name:12s} ATE {r['ate_m']:.4f} m  terminal {r['terminal_m']:.4f} m  rotation {r['terminal_deg']:.4f} deg")
        for scene in sorted({d["scene"] for d in detail}):
            rr = [d for d in detail if d["scene"] == scene]
            print(scene, "ATE zero/ridge/gru/gated/adaptive:",
                  " ".join(f"{np.mean([d['models'][n]['ate_m'] for d in rr]):.4f}"
                           for n in ("zero","ridge","gru","ridge_gated","gru_gated","ridge_adaptive","gru_adaptive")))
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Saved",a.output)


if __name__ == "__main__":
    main()
