"""Retrospective physics diagnostic. Only imu_only is a separate full trajectory.
Other variants compose frozen LIO increments, with no state/map feedback."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from rollout_screen import read_routes, score
from train_smoke import HOLDOUT, jacobian_times


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    bundle=json.loads(a.model.read_text())
    features,routes=read_routes(a.data)
    if features!=bundle["features"] or bundle["baseline"]!="b":
        raise ValueError("Incompatible model")
    diag=defaultdict(dict)
    with a.data.open() as f:
        for r in csv.DictReader(f):
            if r["variant"]!="b" or r["d_prior_valid"]!="1" or r["d_imu_only_valid"]!="1":
                raise ValueError("Missing or invalid diagnostic prediction")
            key=r["scenario"],int(r["seed"])
            i=int(r["scan"])
            if i in diag[key]:
                raise ValueError("Duplicate diagnostic scan")
            h=np.zeros((3,3))
            for j in range(3):
                for k in range(j,3):
                    h[j,k]=h[k,j]=float(r[f"d_body_tt_{j}{k}"])
            shifts=np.array([[float(r[prefix+axis]) for axis in "xyz"]
                             for prefix in ("d_prior_shift_","d_cv_shift_")])
            imu=np.array([float(r["d_imu_only_position_error_m"]),
                          float(r["d_imu_only_rotation_error_rad"])])
            if not all(np.isfinite(v).all() for v in (h,shifts,imu)):
                raise ValueError("Nonfinite diagnostic")
            diag[key][i]=(h,shifts,imu)
    if set(diag)!=set(routes):
        raise ValueError("Route mismatch")
    detail=[]
    for key,(x,y) in sorted(routes.items()):
        n=len(x)
        if sorted(diag[key])!=list(range(1,n+1)):
            raise ValueError("Missing scans")
        h,shifts,imu=map(np.stack,zip(*(diag[key][i] for i in range(1,n+1))))
        lam,v=np.linalg.eigh(h)
        largest=lam[:,-1]
        if np.any(lam[:,0]<-1e-8*np.maximum(largest,1.)):
            raise ValueError("Indefinite information")
        weak=(lam<=1e-3*largest[:,None])&(largest[:,None]>0)
        q=(v*weak[:,None,:])@v.transpose(0,2,1)
        lo=x[:,features.index("f_info_min")]
        hi=x[:,features.index("f_info_max")]
        gate=(hi>0)&(np.maximum(lo,0)/np.maximum(hi,1e-12)<=bundle["threshold"])
        gate[:int(bundle["window"])-1]=False
        target=jacobian_times(y[:,3:],y[:,:3])
        preds={"zero":np.zeros_like(y)}
        for name,j in (("imu_prior",0),("constant_velocity",1)):
            all_shift=np.zeros_like(y)
            all_shift[:,:3]=shifts[:,j,:]
            gated=all_shift.copy()
            gated[~gate]=0
            projected=gated.copy()
            projected[:,:3]=np.einsum("nij,nj->ni",q,gated[:,:3])
            preds[name+"_all"]=all_shift
            preds[name+"_gate"]=gated
            preds[name+"_weak"]=projected
        models={}
        for name,pred in preds.items():
            r=score(x,y,pred,features)
            er=target-pred[:,:3]
            r["step_translation_rmse_m"]=float(np.sqrt(np.mean(np.sum(er**2,axis=1))))
            r["harmful_active_steps"]=int(np.sum(gate&(np.sum(er**2,axis=1)>np.sum(target**2,axis=1)+1e-12)))
            models[name]=r
        models["imu_only"]={"ate_m":float(np.sqrt(np.mean(imu[:,0]**2))),
                            "terminal_m":float(imu[-1,0]),
                            "terminal_deg":float(np.degrees(imu[-1,1]))}
        detail.append(dict(scene=key[0],seed=key[1],models=models))
    groups={}
    for group,rr in (("test_motion",[r for r in detail if r["scene"] not in HOLDOUT]),
                     ("test_geometry",[r for r in detail if r["scene"] in HOLDOUT])):
        if not rr:
            raise ValueError("Empty group")
        print("\n",group,len(rr),"routes")
        summary={}
        for name in rr[0]["models"]:
            rows=[r["models"][name] for r in rr]
            ate=[r["ate_m"] for r in rows]
            row=dict(ate_mean_m=mean(ate),ate_p95_m=float(np.quantile(ate,.95)),
                     terminal_mean_m=mean(r["terminal_m"] for r in rows),
                     rotation_mean_deg=mean(r["terminal_deg"] for r in rows),
                     material_regressions=sum(
                         r["models"][name]["ate_m"]>r["models"]["zero"]["ate_m"]+
                         max(.02,.05*r["models"]["zero"]["ate_m"]) for r in rr))
            if name!="imu_only":
                row["harmful_active_steps"]=sum(r["harmful_active_steps"] for r in rows)
                row["step_translation_rmse_m"]=mean(r["step_translation_rmse_m"] for r in rows)
            summary[name]=row
            print(f"{name:24s} ATE {row['ate_mean_m']:.4f} m p95 {row['ate_p95_m']:.4f} "
                  f"terminal {row['terminal_mean_m']:.4f} rot {row['rotation_mean_deg']:.4f} deg "
                  f"regressions {row['material_regressions']}/{len(rr)}")
        for scene in sorted({r["scene"] for r in rr}):
            ss=[r for r in rr if r["scene"]==scene]
            print(scene,"ATE zero/imu_prior_gate/imu_prior_weak/cv_gate/cv_weak/imu_only:",
                  " ".join(f"{mean(r['models'][n]['ate_m'] for r in ss):.4f}"
                           for n in ("zero","imu_prior_gate","imu_prior_weak",
                                     "constant_velocity_gate","constant_velocity_weak","imu_only")))
        groups[group]=summary
    a.output.write_text(json.dumps(dict(scope=__doc__,groups=groups,routes=detail),
                                   indent=2,allow_nan=False)+"\n")
    print("Saved",a.output)


if __name__=="__main__":
    main()
