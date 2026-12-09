"""Retrospective diagnostic, not model qualification or closed-loop LIO."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from rollout_screen import read_routes, windows, score
from train_smoke import GRU, HOLDOUT, jacobian_times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    bundle = json.loads(a.model.read_text())
    features, routes = read_routes(a.data)
    if features != bundle["features"] or bundle["baseline"] != "b":
        raise ValueError("Incompatible frozen model")
    if set(s for _,s in routes) != set(range(17019,17025)):
        raise ValueError("Use the previously evaluated six test seeds")
    matrices = defaultdict(dict)
    with a.data.open() as f:
        for r in csv.DictReader(f):
            if r["variant"] != "b" or r["valid"] != "1":
                raise ValueError("Expected complete b diagnostics")
            h = np.zeros((3,3))
            for j in range(3):
                for k in range(j,3):
                    h[j,k] = h[k,j] = float(r[f"d_body_tt_{j}{k}"])
            if not np.isfinite(h).all():
                raise ValueError("Nonfinite translation information")
            key = r["scenario"],int(r["seed"])
            i = int(r["scan"])
            if i in matrices[key]:
                raise ValueError("Duplicate diagnostic scan")
            matrices[key][i] = h
    if set(matrices) != set(routes):
        raise ValueError("Diagnostics route mismatch")
    model = GRU(len(features))
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32)
                           for k,v in bundle["gru"].items()})
    model.eval()
    xm,xs=np.array(bundle["x_mean"]),np.array(bundle["x_std"])
    ym,ys=np.array(bundle["y_mean"]),np.array(bundle["y_std"])
    ridge=np.array(bundle["ridge"])
    window=int(bundle["window"])
    # Fixed diagnostic threshold, not optimized on these test routes.
    relative=1e-3
    details=[]
    for key,(x,y) in sorted(routes.items()):
        n=len(x)
        if sorted(matrices[key]) != list(range(1,n+1)):
            raise ValueError("Diagnostic scan mismatch")
        h=np.stack([matrices[key][i] for i in range(1,n+1)])
        lam,v=np.linalg.eigh(h)
        largest=lam[:,-1]
        if np.any(lam[:,0]<-1e-8*np.maximum(largest,1.)):
            raise ValueError("Indefinite information matrix")
        weak=(lam<=relative*largest[:,None]) & (largest[:,None]>0)
        q=(v*weak[:,None,:])@v.transpose(0,2,1)
        w=np.clip((windows(x,window)-xm)/xs,-15,15)
        z=np.column_stack([w.reshape(len(w),-1),np.ones(len(w))])
        with torch.no_grad():
            g=model(torch.tensor(w,dtype=torch.float32)).numpy()*ys+ym
        lo=x[:,features.index("f_info_min")]
        hi=x[:,features.index("f_info_max")]
        gate=(hi>0)&(np.maximum(lo,0)/np.maximum(hi,1e-12)<=bundle["threshold"])
        gate[:window-1]=False
        def padded(p):
            out=np.zeros_like(y)
            out[window-1:,:3]=p[:,:3]*bundle["gain"]
            out[~gate]=0.
            return out
        def projected(p):
            out=np.zeros_like(y)
            out[:,:3]=np.einsum("nij,nj->ni",q,p[:,:3])
            return out
        # Exact right-translation target with rotations left unchanged.
        # Uses truth labels ONLY for oracle diagnostics, never deployment.
        target=jacobian_times(y[:,3:],y[:,:3])
        oracle=np.zeros_like(y)
        oracle[gate,:3]=target[gate]
        oracle_full=np.zeros_like(y)
        oracle_full[:,:3]=target
        preds={"zero":np.zeros_like(y),"ridge":padded((z@ridge)*ys+ym),
               "gru":padded(g),"oracle_gate":oracle,
               "oracle_all":oracle_full}
        for name in ("ridge","gru","oracle_gate"):
            preds[name+"_weak"]=projected(preds[name])
        models={name:score(x,y,p,features) for name,p in preds.items()}
        # Exact translation residual rather than log-coordinate proxy.
        for name,p in preds.items():
            error=target-p[:,:3]
            models[name]["translation_exact_rmse_m"]=float(np.sqrt(np.mean(np.sum(error**2,axis=1))))
            models[name]["harmful_active_steps"]=int(np.sum(gate & (
                np.sum(error**2,axis=1)>np.sum(target**2,axis=1)+1e-12)))
        details.append(dict(scene=key[0],seed=key[1],gate_fraction=float(gate.mean()),
                            weak_gate_fraction=float((gate & weak.any(axis=1)).mean()),
                            weak_target_energy_fraction=float(
                                np.sum(np.einsum("nij,nj->ni",q,target)[gate]**2)/
                                max(np.sum(target[gate]**2),1e-30)),models=models))
    if len(details)!=90:
        raise ValueError("Expected 90 paired routes")
    groups={}
    for group,rr in (("test_motion",[r for r in details if r["scene"] not in HOLDOUT]),
                     ("test_geometry",[r for r in details if r["scene"] in HOLDOUT])):
        print("\n",group,len(rr),"routes")
        print("gate / weak gate fraction",mean(r["gate_fraction"] for r in rr),
              mean(r["weak_gate_fraction"] for r in rr))
        summary={}
        for name in rr[0]["models"]:
            rows=[r["models"][name] for r in rr]
            ate=[r["ate_m"] for r in rows]
            row=dict(ate_mean_m=mean(ate),ate_p95_m=float(np.quantile(ate,.95)),
                     terminal_mean_m=mean(r["terminal_m"] for r in rows),
                     exact_step_rmse_mean_m=mean(r["translation_exact_rmse_m"] for r in rows),
                     harmful_active_steps=sum(r["harmful_active_steps"] for r in rows),
                     material_regressions=sum(
                         r["models"][name]["ate_m"]>r["models"]["zero"]["ate_m"]+
                         max(.02,.05*r["models"]["zero"]["ate_m"]) for r in rr))
            summary[name]=row
            print(f"{name:18s} ATE {row['ate_mean_m']:.4f} m p95 {row['ate_p95_m']:.4f} "
                  f"terminal {row['terminal_mean_m']:.4f} "
                  f"regressions {row['material_regressions']}/{len(rr)} "
                  f"harmful steps {row['harmful_active_steps']}")
        for scene in sorted({r["scene"] for r in rr}):
            ss=[r for r in rr if r["scene"]==scene]
            print(scene,"ATE zero/ridge/ridge_weak/gru/gru_weak/oracle_gate/oracle_gate_weak:",
                  " ".join(f"{mean(r['models'][n]['ate_m'] for r in ss):.4f}"
                           for n in ("zero","ridge","ridge_weak","gru","gru_weak",
                                     "oracle_gate","oracle_gate_weak")),
                  "weak target energy",f"{mean(r['weak_target_energy_fraction'] for r in ss):.3f}")
        groups[group]=summary
    a.output.write_text(json.dumps(dict(scope="retrospective open-loop diagnostic; oracle uses truth; no qualification",
                                        relative_translation_threshold=relative,
                                        groups=groups,routes=details),indent=2,allow_nan=False)+"\n")
    print("Saved",a.output)


if __name__=="__main__":
    main()
