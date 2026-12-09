"""Retrospective causal ablation: true initial orientation/velocity only.
All subsequent estimates use the same sensor data and live map.
Not a deployable estimator or independent qualification."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

MODES=("baseline","orientation","velocity","both","gravity-oracle","gravity-static")


def load(path,mode):
    routes=defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["variant"]!="b" or r["d_init_mode"]!=mode:
                raise ValueError(f"{path}: wrong variant or mode")
            key=r["scenario"],int(r["seed"])
            i=int(r["scan"])
            if i in routes[key]:
                raise ValueError("Duplicate scan")
            routes[key][i]=r
    out={}
    for key,rr in routes.items():
        if sorted(rr)!=list(range(1,101)):
            raise ValueError(f"Incomplete route {key}")
        rows=[rr[i] for i in range(1,101)]
        if any(r["stamp_ns"]!=r["estimate_stamp_ns"] for r in rows):
            raise ValueError(f"Unaligned route {key}")
        def values(field):
            v=[float(r[field]) for r in rows]
            if not all(math.isfinite(x) for x in v):
                raise ValueError(f"Nonfinite {field} at {key}")
            return v
        pos=values("d_position_error_m")
        angle=values("d_rotation_error_rad")
        vel=values("d_aligned_velocity_error_mps" if "d_aligned_velocity_error_mps" in rows[0] else "d_world_velocity_error_mps")
        tilt=values("d_tilt_error_rad")
        imu=values("d_imu_only_position_error_m")
        out[key]=dict(ate_m=math.sqrt(mean(x*x for x in pos)),
                      terminal_m=pos[-1],terminal_deg=math.degrees(angle[-1]),
                      velocity_rmse_mps=math.sqrt(mean(x*x for x in vel)),
                      tilt_rmse_deg=math.degrees(math.sqrt(mean(x*x for x in tilt))),
                      imu_ate_m=math.sqrt(mean(x*x for x in imu)),
                      distance_m=sum(values("d_truth_step_m")),
                      valid=sum(r["valid"]=="1" for r in rows))
    return out


def p95(v):
    v=sorted(v)
    i=.95*(len(v)-1)
    j=int(i)
    return v[j]+(i-j)*(v[min(j+1,len(v)-1)]-v[j])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES[:4]))
    a=p.parse_args()
    modes=a.modes
    if "baseline" not in modes or len(set(modes))!=len(modes):
        p.error("Select distinct modes including baseline")
    data={m:load(a.directory/f"init-{m}.csv",m) for m in modes}
    keys=set(data["baseline"])
    if len(keys)!=90 or {k[1] for k in keys}!=set(range(17019,17025)):
        raise ValueError("Expected 90 paired diagnostic routes")
    if any(set(d)!=keys for d in data.values()):
        raise ValueError("Mismatched routes")
    for k in keys:
        d0=data["baseline"][k]["distance_m"]
        if any(not math.isclose(d[k]["distance_m"],d0,rel_tol=1e-10,abs_tol=1e-10)
               for d in data.values()):
            raise ValueError("Truth distance mismatch")
    groups={"all":sorted(keys)}
    for scene in sorted({k[0] for k in keys}):
        groups[scene]=sorted(k for k in keys if k[0]==scene)
    report=dict(scope="retrospective initialization and gravity ablations; live map; known-static calibration is simulated, not a continuous stop-to-motion sequence",groups={},routes=[])
    for key in sorted(keys):
        report["routes"].append(dict(scene=key[0],seed=key[1],
                                     modes={m:data[m][key] for m in modes}))
    for group,kk in groups.items():
        print("\n",group,len(kk),"routes")
        summary={}
        for m in modes:
            rr=[data[m][k] for k in kk]
            row={f+"_mean":mean(r[f] for r in rr)
                 for f in ("ate_m","terminal_m","terminal_deg","velocity_rmse_mps",
                           "tilt_rmse_deg","imu_ate_m")}
            row["ate_p95_m"]=p95([r["ate_m"] for r in rr])
            row["valid_scans"]=sum(r["valid"] for r in rr)
            row["material_regressions"]=sum(
                data[m][k]["ate_m"]>data["baseline"][k]["ate_m"]+
                max(.02,.05*data["baseline"][k]["ate_m"]) for k in kk)
            summary[m]=row
            print(f"{m:12s} ATE {row['ate_m_mean']:.4f} m "
                  f"p95 {row['ate_p95_m']:.4f} m "
                  f"velocity {row['velocity_rmse_mps_mean']:.4f} m/s "
                  f"tilt {row['tilt_rmse_deg_mean']:.4f} deg "
                  f"IMU ATE {row['imu_ate_m_mean']:.4f} m "
                  f"valid {row['valid_scans']}/{100*len(kk)} "
                  f"regressions {row['material_regressions']}")
        report["groups"][group]=summary
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Saved",a.output)


if __name__=="__main__":
    main()
