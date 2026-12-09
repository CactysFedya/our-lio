"""Offline residual screening on gravity-static LIO; no learned state/map feedback."""
import argparse
import copy
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from rollout_screen import read_routes, windows, score, PROXY, HOLDOUT
from train_smoke import jacobian_times, TARGETS

W=10
THRESHOLD=.00026018135755600174
TRAIN=set(range(18001,18015))
VAL=set(range(18015,18019))
TEST=set(range(18019,18025))
# Explicit allowlist. No truth, seed, scenario, future state or evaluation errors.
EXTRA=[p+a for p in ("d_prior_shift_","d_cv_shift_","d_prev_body_vel_",
                     "d_post_body_vel_") for a in "xyz"]
EXTRA += ["d_body_tt_"+str(j)+str(k) for j in range(3) for k in range(j,3)]
EXTRA += ["d_mean_abs_residual_m"]


def load(path,mode):
    f, routes=read_routes(path)
    extra=defaultdict(dict)
    with path.open() as stream:
        for r in csv.DictReader(stream):
            if r["variant"]!="b" or r["d_init_mode"]!=mode or r["d_prior_valid"]!="1":
                raise ValueError("Unexpected baseline or invalid prediction")
            key=r["scenario"],int(r["seed"])
            i=int(r["scan"])
            if i in extra[key]:
                raise ValueError("Duplicate scan")
            z=np.array([float(r[k]) for k in EXTRA])
            if not np.isfinite(z).all():
                raise ValueError("Nonfinite causal features")
            # Normalize translational information by its trace. Keep the
            # six symmetric entries, not just a scalar condition ratio.
            trace=z[12]+z[15]+z[17]
            z[12:18]/=max(trace,1e-12)
            extra[key][i]=z
    if set(extra)!=set(routes) or {s for _,s in routes}!=TRAIN|VAL|TEST or len(routes)!=360:
        raise ValueError("Expected 360 paired routes, seeds 18001..18024")
    out={}
    for key,(x,y) in sorted(routes.items()):
        if len(x)!=100 or sorted(extra[key])!=list(range(1,101)):
            raise ValueError("Incomplete route")
        z=np.stack([extra[key][i] for i in range(1,101)])
        lo=x[:,f.index("f_info_min")]
        hi=x[:,f.index("f_info_max")]
        gate=(hi>0)&(np.maximum(lo,0)/np.maximum(hi,1e-12)<=THRESHOLD)
        gate[:W-1]=False
        # Current right-translation target, holding rotation unchanged.
        t=jacobian_times(y[:,3:],y[:,:3])
        inc=Rotation.from_rotvec(x[:,[f.index("f_increment_r_"+a) for a in "xyz"]])
        q=Rotation.identity()
        rot=[]
        for dr in inc:
            q=q*dr
            rot.append(q.as_matrix())
        out[key]=dict(x=x,y=y,rich=np.column_stack([x,z]),target=t,
                      gate=gate,rot=np.stack(rot))
    return f,out


class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.gru=nn.GRU(n,32,batch_first=True)
        self.head=nn.Linear(32,3)
    def forward(self,x):
        return self.head(self.gru(x)[1][-1])


def fit(train,val,kind,rich,sequence,epochs):
    feature="rich" if rich else "x"
    def stack(rr):
        return (np.stack([windows(r[feature],W) for r in rr]),
                np.stack([r["target"][W-1:] for r in rr]),
                np.stack([r["gate"][W-1:] for r in rr]),
                np.stack([r["rot"][W-1:] for r in rr]))
    xt,yt,gt,rt=stack(train)
    xv,yv,gv,rv=stack(val)
    if not gt.any() or not gv.any():
        raise ValueError("No active training or validation samples")
    xm=xt.mean((0,1,2))
    xs=np.maximum(xt.std((0,1,2)),1e-12)
    scale=max(float(np.sqrt(np.mean(yt[gt]**2))),1e-6)
    norm=lambda x:np.clip((x-xm)/xs,-15,15)
    xx=norm(xt)
    config=dict(feature=feature,x_mean=xm.tolist(),x_std=xs.tolist(),scale=scale,
                window=W,threshold=THRESHOLD,kind=kind,sequence=sequence)
    if kind=="ridge":
        z=xx[gt].reshape(int(gt.sum()),-1)
        z=np.column_stack([z,np.ones(len(z))])
        reg=np.eye(z.shape[1])*10.
        reg[-1,-1]=0.
        weight=np.linalg.solve(z.T@z+reg,z.T@(yt[gt]/scale))
        config["weights"]=weight.tolist()
        return config
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    net=Net(xt.shape[-1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32)
    tx,ty,tg,tr=map(tensor,(xx,yt/scale,gt,rt))
    vx,vy,vg,vr=map(tensor,(norm(xv),yv/scale,gv,rv))
    def loss(x,y,g,r):
        b,n,w,d=x.shape
        pred=net(x.reshape(b*n,w,d)).reshape(b,n,3)
        e=(pred-y)*g[...,None]
        step=e.square().sum()/torch.clamp(3*g.sum(),min=1.)
        if not sequence:
            return step
        # Causal windows, supervision of cumulative translation residual
        # in the fixed baseline start frame. This is not closed-loop ATE.
        cumulative=torch.cumsum(torch.matmul(r,e[...,None]).squeeze(-1),dim=1)
        return step+cumulative.square().mean()/100.
    best,state=float("inf"),None
    for epoch in range(epochs):
        net.train()
        for ids in np.array_split(rng.permutation(len(tx)),max(1,(len(tx)+7)//8)):
            opt.zero_grad()
            l=loss(tx[ids],ty[ids],tg[ids],tr[ids])
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        with torch.no_grad():
            v=loss(vx,vy,vg,vr).item()
        if v<best:
            best,state=v,copy.deepcopy(net.state_dict())
        if epoch==0 or (epoch+1)%10==0:
            print("GRU sequence",sequence,"epoch",epoch+1,"validation loss",v,flush=True)
    if state is None:
        raise RuntimeError("Training failed")
    config["weights"]={k:v.tolist() for k,v in state.items()}
    config["validation_loss"]=best
    return config


def predict(cfg,r):
    x=windows(r[cfg["feature"]],W)
    x=np.clip((x-np.array(cfg["x_mean"]))/np.array(cfg["x_std"]),-15,15)
    if cfg["kind"]=="ridge":
        z=np.column_stack([x.reshape(len(x),-1),np.ones(len(x))])
        p=z@np.array(cfg["weights"])
    else:
        m=Net(x.shape[-1])
        m.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in cfg["weights"].items()})
        m.eval()
        with torch.no_grad():
            p=m(torch.tensor(x,dtype=torch.float32)).numpy()
    out=np.zeros_like(r["y"])
    out[W-1:,:3]=p*cfg["scale"]
    out[~r["gate"]]=0.
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--calibrated",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=30)
    a=p.parse_args()
    if a.epochs<1:
        p.error("epochs must be positive")
    torch.set_num_threads(2)
    f,routes=load(a.calibrated,"gravity-static")
    tr=[r for (s,k),r in routes.items() if k in TRAIN and s not in HOLDOUT|PROXY]
    va=[r for (s,k),r in routes.items() if k in VAL and s not in HOLDOUT]
    specs=(("ridge_old","ridge",False,False),("ridge_rich","ridge",True,False),
           ("gru_step","gru",True,False),("gru_sequence","gru",True,True))
    models={}
    for name,kind,rich,seq in specs:
        print("Fitting",name,flush=True)
        models[name]=fit(tr,va,kind,rich,seq,a.epochs)
    bundle=dict(schema="gravity-residual-v1",features=f,extra_features=EXTRA,
                train_seeds=sorted(TRAIN),validation_seeds=sorted(VAL),
                threshold=THRESHOLD,primary="gru_sequence",models=models)
    a.model.write_text(json.dumps(bundle,indent=2,allow_nan=False)+"\n")
    model_sha=hashlib.sha256(a.model.read_bytes()).hexdigest()
    print("Frozen model SHA256",model_sha,flush=True)
    fb,base=load(a.baseline,"baseline")
    if fb!=f or set(base)!=set(routes):
        raise ValueError("Baseline mismatch")
    details=[]
    for key,r in routes.items():
        if key[1] not in TEST:
            continue
        b=base[key]
        rr={"baseline":score(b["x"],b["y"],np.zeros_like(b["y"]),f),
            "gravity_static":score(r["x"],r["y"],np.zeros_like(r["y"]),f)}
        if not np.isclose(rr["baseline"]["distance_m"],rr["gravity_static"]["distance_m"],rtol=1e-8,atol=1e-8):
            raise ValueError("Mismatched truth path")
        for name,cfg in models.items():
            rr[name]=score(r["x"],r["y"],predict(cfg,r),f)
        details.append(dict(scene=key[0],seed=key[1],models=rr))
    groups={}
    for group,rr in (("test_motion",[r for r in details if r["scene"] not in HOLDOUT]),
                     ("test_geometry",[r for r in details if r["scene"] in HOLDOUT])):
        print("\n",group,len(rr),"routes")
        summary={}
        for name in rr[0]["models"]:
            vals=[r["models"][name] for r in rr]
            row={}
            for metric in ("ate_m","terminal_m","terminal_deg"):
                v=[r[metric] for r in vals]
                row[metric+"_mean"]=mean(v)
                row[metric+"_p95"]=float(np.quantile(v,.95))
            for control in ("baseline","gravity_static"):
                row["regressions_vs_"+control]=sum(
                    r["models"][name]["ate_m"]>r["models"][control]["ate_m"]+
                    max(.02,.05*r["models"][control]["ate_m"]) for r in rr)
            if name in models:
                c=summary["gravity_static"]
                row["screen_pass"]=bool(row["ate_m_mean"]<c["ate_m_mean"] and
                    row["ate_m_p95"]<=c["ate_m_p95"] and row["terminal_m_mean"]<c["terminal_m_mean"] and
                    row["regressions_vs_gravity_static"]==0 and
                    abs(row["terminal_deg_mean"]-c["terminal_deg_mean"])<1e-8)
            summary[name]=row
            print(f"{name:16s} ATE {row['ate_m_mean']:.4f} m p95 {row['ate_m_p95']:.4f} "
                  f"terminal {row['terminal_m_mean']:.4f} "
                  f"regressions vs original/calibrated {row['regressions_vs_baseline']}/{row['regressions_vs_gravity_static']} "
                  f"pass {row.get('screen_pass','control')}")
        groups[group]=summary
        for scene in sorted({r["scene"] for r in rr}):
            ss=[r for r in rr if r["scene"]==scene]
            print(scene,"ATE"," ".join(f"{n}={mean(r['models'][n]['ate_m'] for r in ss):.4f}"
                                       for n in ss[0]["models"]))
    a.output.write_text(json.dumps(dict(scope=__doc__,model_sha256=model_sha,
                                        groups=groups,routes=details),indent=2,allow_nan=False)+"\n")
    print("Saved",a.output)


if __name__=="__main__":
    main()
