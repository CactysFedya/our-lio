"""Frozen adaptive compensation on new baseline increments; NOT closed-loop learned LIO."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from rollout_screen import read_routes, windows, score, PROXY, HOLDOUT
from train_smoke import GRU

WINDOW = 10
TRAIN = set(range(16001, 16015))
VAL = set(range(16015, 16019))
TEST = set(range(17019, 17025))
THRESHOLD = 0.00026018135755600174
GAIN = 1.0


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def fit(path):
    # Reproduce the fourth experiment's fitting protocol.
    features, routes = read_routes(path)
    if {s for _,s in routes} != set(range(16001,16025)):
        raise ValueError("Expected original adaptive dataset (seeds 16001..16024)")
    def collect(seeds, excluded):
        rr = [(x,y) for (scene,seed),(x,y) in routes.items()
              if seed in seeds and scene not in excluded]
        return (np.concatenate([windows(x,WINDOW) for x,y in rr]),
                np.concatenate([y[WINDOW-1:] for x,y in rr]))
    xt,yt = collect(TRAIN,HOLDOUT|PROXY)
    xv,yv = collect(VAL,HOLDOUT|PROXY)
    xm,xs = xt.mean((0,1)),np.maximum(xt.std((0,1)),1e-12)
    ym,ys = yt.mean(0),np.maximum(yt.std(0),1e-6)
    norm = lambda x: np.clip((x-xm)/xs,-15,15)
    tensor = lambda x: torch.tensor(x,dtype=torch.float32)
    tx,ty = tensor(norm(xt)),tensor((yt-ym)/ys)
    vx,vy = tensor(norm(xv)),tensor((yv-ym)/ys)
    z = np.column_stack([norm(xt).reshape(len(xt),-1),np.ones(len(xt))])
    penalty = np.eye(z.shape[1])*10
    penalty[-1,-1] = 0
    ridge = np.linalg.solve(z.T@z+penalty,z.T@((yt-ym)/ys))
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    model = GRU(len(features))
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    loss = nn.MSELoss()
    best,state = float("inf"),None
    for epoch in range(30):
        model.train()
        for ids in np.array_split(rng.permutation(len(tx)),max(1,(len(tx)+127)//128)):
            opt.zero_grad()
            l = loss(model(tx[ids]),ty[ids])
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss(model(vx),vy).item()
        if v < best:
            best,state = v,copy.deepcopy(model.state_dict())
    if state is None:
        raise RuntimeError("Training failed")
    return dict(schema="neural-drift-frozen-v1",baseline="b",window=WINDOW,
                features=features,x_mean=xm.tolist(),x_std=xs.tolist(),
                y_mean=ym.tolist(),y_std=ys.tolist(),ridge=ridge.tolist(),
                gru={k:v.tolist() for k,v in state.items()},
                threshold=THRESHOLD,gain=GAIN,train_seeds=sorted(TRAIN),
                val_seeds=sorted(VAL),source_sha256=sha(path),
                numpy_version=np.__version__,torch_version=str(torch.__version__),
                primary="ridge_adaptive",best_validation_mse=best)


def evaluate(bundle,path,classical):
    features,routes=read_routes(path)
    if features != bundle["features"]:
        raise ValueError("Feature mismatch")
    if set(s for _,s in routes) != set(range(17001,17025)):
        raise ValueError("Expected classical-b.csv with seeds 17001..17024")
    model=GRU(len(features))
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32)
                           for k,v in bundle["gru"].items()})
    model.eval()
    xm,xs=np.array(bundle["x_mean"]),np.array(bundle["x_std"])
    ym,ys=np.array(bundle["y_mean"]),np.array(bundle["y_std"])
    ridge=np.array(bundle["ridge"])
    baseline={(r["scene"],r["seed"]):r["variants"]["b"]
              for r in classical["routes"]}
    if classical["test_seeds"] != sorted(TEST):
        raise ValueError("Classical test split mismatch")
    detail=[]
    for key,(x,y) in sorted(routes.items()):
        scene,seed=key
        if seed not in TEST:
            continue
        w=np.clip((windows(x,WINDOW)-xm)/xs,-15,15)
        z=np.column_stack([w.reshape(len(w),-1),np.ones(len(w))])
        with torch.no_grad():
            g=model(torch.tensor(w,dtype=torch.float32)).numpy()*ys+ym
        preds={"ridge_adaptive":(z@ridge)*ys+ym,"gru_adaptive":g}
        lo=x[:,features.index("f_info_min")]
        hi=x[:,features.index("f_info_max")]
        mask=(hi>0)&(np.maximum(lo,0)/np.maximum(hi,1e-12)<=bundle["threshold"])
        mask[:WINDOW-1]=False
        base=score(x,y,np.zeros_like(y),features)
        direct=baseline[key]
        for k in ("ate_m","terminal_m","terminal_deg","distance_m"):
            if direct[k] is None or not np.isclose(base[k],direct[k],rtol=1e-7,atol=1e-8):
                raise ValueError(f"Baseline composition mismatch {key} {k}: {base[k]} vs {direct[k]}")
        row={"scene":scene,"seed":seed,"active_fraction":float(mask.mean()),
             "models":{"zero":base}}
        for name,p in preds.items():
            correction=np.zeros_like(y)
            full=np.vstack([np.zeros((WINDOW-1,6)),p])
            correction[mask,:3]=bundle["gain"]*full[mask,:3]
            row["models"][name]=score(x,y,correction,features)
        detail.append(row)
    if len(detail)!=90:
        raise ValueError("Expected 90 paired test routes")
    report={"scope":"frozen open-loop SE3 composition; no learned state/map feedback",
            "test_source_sha256":sha(path),"groups":{},"routes":detail}
    for group,rr in (("test_motion",[r for r in detail if r["scene"] not in HOLDOUT]),
                     ("test_geometry",[r for r in detail if r["scene"] in HOLDOUT])):
        print("\n",group,len(rr),"routes")
        summary={}
        for name in ("zero","ridge_adaptive","gru_adaptive"):
            rows=[r["models"][name] for r in rr]
            row={}
            for metric in ("ate_m","terminal_m","terminal_deg","terminal_percent"):
                v=[r[metric] for r in rows]
                row[metric+"_mean"]=mean(v)
                row[metric+"_p95"]=float(np.quantile(v,.95))
                row[metric+"_max"]=max(v)
            row["worse_routes"]=sum(
                r["models"][name]["ate_m"]>r["models"]["zero"]["ate_m"]+1e-9 for r in rr)
            # Predeclared material regression tolerance: 2 cm OR 5% of baseline,
            # whichever is larger. This is a research screen, not a safety guarantee.
            row["material_worse_routes"]=sum(
                r["models"][name]["ate_m"]>r["models"]["zero"]["ate_m"]+
                max(.02,.05*r["models"]["zero"]["ate_m"]) for r in rr)
            row["active_fraction"]=0. if name=="zero" else mean(r["active_fraction"] for r in rr)
            if name!="zero":
                b=summary["zero"]
                row["screen_pass"]=bool(
                    row["ate_m_mean"]<b["ate_m_mean"] and
                    row["ate_m_p95"]<=b["ate_m_p95"] and
                    row["terminal_m_mean"]<b["terminal_m_mean"] and
                    row["material_worse_routes"]==0 and
                    abs(row["terminal_deg_mean"]-b["terminal_deg_mean"])<1e-8)
            summary[name]=row
            print(f"{name:14s} ATE {row['ate_m_mean']:.4f} m "
                  f"p95 {row['ate_m_p95']:.4f} m terminal {row['terminal_m_mean']:.4f} m "
                  f"rotation {row['terminal_deg_mean']:.4f} deg "
                  f"material regressions {row['material_worse_routes']}/{len(rr)} "
                  f"active {row['active_fraction']:.1%} pass {row.get('screen_pass','baseline')}")
        for scene in sorted({r["scene"] for r in rr}):
            ss=[r for r in rr if r["scene"]==scene]
            print(scene,"ATE zero/ridge/gru:",
                  " ".join(f"{mean(r['models'][n]['ate_m'] for r in ss):.4f}"
                           for n in ("zero","ridge_adaptive","gru_adaptive")))
        report["groups"][group]=summary
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--test",type=Path,required=True)
    p.add_argument("--classical",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    bundle=fit(a.train)
    # Freeze all fitted weights and settings before touching the test file.
    a.model.write_text(json.dumps(bundle,indent=2,allow_nan=False)+"\n")
    print("Frozen model",a.model,"sha256",sha(a.model),flush=True)
    report=evaluate(bundle,a.test,json.loads(a.classical.read_text()))
    report["model_sha256"]=sha(a.model)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Saved",a.output)


if __name__=="__main__":
    main()
