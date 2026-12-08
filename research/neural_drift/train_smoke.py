"""Offline screening only; not a closed-loop LIO or generalization result."""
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

HOLDOUT = {"crease", "slide", "long"}
TARGETS = ["y_" + p + "_" + a for p in ("rho", "phi") for a in "xyz"]


def load(path, window, test_count=1, val_count=1):
    groups = defaultdict(list)
    with path.open() as f:
        reader = csv.DictReader(f)
        features = [c for c in reader.fieldnames if c.startswith("f_")]
        if len(features) != 34 or not set(TARGETS) <= set(reader.fieldnames):
            raise ValueError("Unexpected exporter schema")
        for r in reader:
            valid = r["valid"] == "1"
            try:
                x = np.array([float(r[k]) for k in features])
                y = np.array([float(r[k]) for k in TARGETS])
                valid = valid and np.isfinite(x).all() and np.isfinite(y).all()
            except (ValueError, TypeError):
                x = y = None
                valid = False
            valid = valid and r["stamp_ns"] == r["estimate_stamp_ns"]
            groups[r["scenario"], int(r["seed"])].append(
                (int(r["scan"]), valid, x, y))
    seeds = sorted({k[1] for k in groups})
    if min(test_count, val_count) < 1 or len(seeds) < test_count + val_count + 2:
        raise ValueError("Need two training seeds and disjoint validation/test seeds")
    train_seeds = set(seeds[:-(test_count + val_count)])
    val_seeds = set(seeds[-(test_count + val_count):-test_count])
    test_seeds = set(seeds[-test_count:])
    splits = defaultdict(list)
    invalid = 0
    for (scene, seed), rows in sorted(groups.items()):
        history = []
        prev = None
        for scan, valid, x, y in sorted(rows, key=lambda r: r[0]):
            if prev is not None and scan != prev + 1:
                history = []
            prev = scan
            if not valid:
                invalid += 1
                history = []
                continue
            history.append(x)
            history = history[-window:]
            if len(history) != window:
                continue
            key = None
            if seed in train_seeds and scene not in HOLDOUT:
                key = "train"
            elif seed in val_seeds and scene not in HOLDOUT:
                key = "validation"
            elif seed in test_seeds:
                key = "test_geometry" if scene in HOLDOUT else "test_seed"
            if key:
                splits[key].append((np.stack(history), y))
    print("groups:", len(groups), "invalid rows:", invalid,
          "train seeds:", sorted(train_seeds), "validation:", sorted(val_seeds),
          "test:", sorted(test_seeds), "held-out scenes:", sorted(HOLDOUT))
    arrays = {}
    for key in ("train", "validation", "test_seed", "test_geometry"):
        if not splits[key]:
            raise ValueError("Empty split: " + key)
        x, y = zip(*splits[key])
        arrays[key] = (np.stack(x), np.stack(y))
        print(key, len(x))
    return features, arrays


def jacobian_times(phi, rho, inverse=False):
    theta = np.linalg.norm(phi, axis=-1, keepdims=True)
    t = np.maximum(theta, 1e-8)
    cross = np.cross(phi, rho)
    cross2 = np.cross(phi, cross)
    if inverse:
        c = np.where(theta < 1e-4, 1/12 + theta**2/720,
                     (1 - 0.5*t/np.tan(0.5*t))/(t*t))
        return rho - 0.5*cross + c*cross2
    a = np.where(theta < 1e-4, 0.5 - theta**2/24, (1-np.cos(t))/t**2)
    b = np.where(theta < 1e-4, 1/6 - theta**2/120, (t-np.sin(t))/t**3)
    return rho + a*cross + b*cross2


def increments(x, features):
    t = x[:, -1, [features.index("f_increment_t_" + a) for a in "xyz"]]
    r = x[:, -1, [features.index("f_increment_r_" + a) for a in "xyz"]]
    return t, Rotation.from_rotvec(r)


def fit_motion_prior(x, y, features):
    # Recover training truth increments via D_gt = D_est Exp(y).
    t, r = increments(x, features)
    gt_t = t + r.apply(jacobian_times(y[:, 3:], y[:, :3]))
    gt_r = r * Rotation.from_rotvec(y[:, 3:])
    return gt_t.mean(axis=0), gt_r.mean()


def motion_prior(x, features, nominal):
    t, r = increments(x, features)
    trans = r.inv().apply(nominal[0] - t)
    phi = (r.inv() * nominal[1]).as_rotvec()
    return np.concatenate([jacobian_times(phi, trans, inverse=True), phi], axis=1)


class GRU(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.gru = nn.GRU(n, 32, batch_first=True)
        self.head = nn.Linear(32, 6)

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


def metrics(y, pred):
    # Tangent residuals, not pose ATE or exact composed SE(3) errors.
    e = y - pred
    return {"translation_tangent_rmse_mm": float(1000*np.sqrt(np.mean(np.sum(e[:, :3]**2, axis=1)))),
            "rotation_tangent_rmse_deg": float(np.degrees(np.sqrt(np.mean(np.sum(e[:, 3:]**2, axis=1))))),
            "signed_mean_mm_deg": (e.mean(axis=0)*np.array([1000]*3+[180/np.pi]*3)).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--test-seeds", type=int, default=1)
    p.add_argument("--val-seeds", type=int, default=1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--output", type=Path, default=Path("screening.json"))
    args = p.parse_args()
    if args.window < 1 or args.epochs < 1:
        p.error("window and epochs must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    features, data = load(args.csv, args.window, args.test_seeds, args.val_seeds)
    xt, yt = data["train"]
    xm = xt.mean(axis=(0, 1))
    xs = np.maximum(xt.std(axis=(0, 1)), 1e-12)
    ym = yt.mean(axis=0)
    ys = np.maximum(yt.std(axis=0), 1e-6)
    norm = lambda x: np.clip((x-xm)/xs, -15, 15)
    nominal = fit_motion_prior(xt, yt, features)
    z = norm(xt).reshape(len(xt), -1)
    z = np.column_stack([z, np.ones(len(z))])
    penalty = np.eye(z.shape[1])*10.0
    penalty[-1, -1] = 0
    ridge = np.linalg.solve(z.T@z + penalty, z.T@((yt-ym)/ys))
    tensor = lambda a: torch.tensor(a, dtype=torch.float32)
    tx, ty = tensor(norm(xt)), tensor((yt-ym)/ys)
    xv, yv = data["validation"]
    vx, vy = tensor(norm(xv)), tensor((yv-ym)/ys)
    model = GRU(len(features))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss = nn.MSELoss()
    best = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        for ids in np.array_split(rng.permutation(len(tx)), max(1, (len(tx)+127)//128)):
            opt.zero_grad()
            l = loss(model(tx[ids]), ty[ids])
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss(model(vx), vy).item()
        if v < best:
            best, best_state = v, copy.deepcopy(model.state_dict())
        if epoch == 0 or (epoch+1)%5 == 0:
            print("epoch", epoch+1, "validation normalized MSE", round(v, 6))
    if best_state is None:
        raise RuntimeError("Training failed")
    model.load_state_dict(best_state)
    model.eval()
    report = {"scope": "offline tangent error screening; synthetic input; no closed-loop evaluation",
              "window": args.window, "epochs": args.epochs,
              "features": features, "splits": {}}
    for key, (x, y) in data.items():
        if key == "train":
            continue
        zz = norm(x).reshape(len(x), -1)
        zz = np.column_stack([zz, np.ones(len(zz))])
        with torch.no_grad():
            g = model(tensor(norm(x))).numpy()*ys + ym
        preds = {"zero": np.zeros_like(y), "mean_bias": np.broadcast_to(ym, y.shape),
                 "motion_prior": motion_prior(x, features, nominal),
                 "ridge": (zz@ridge)*ys+ym, "gru": g}
        report["splits"][key] = {"n": len(y), "models": {k: metrics(y, v) for k,v in preds.items()}}
        print("\n", key, "n=", len(y))
        for name, result in report["splits"][key]["models"].items():
            print(f"{name:14s} {result['translation_tangent_rmse_mm']:10.4f} mm {result['rotation_tangent_rmse_deg']:10.4f} deg")
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
