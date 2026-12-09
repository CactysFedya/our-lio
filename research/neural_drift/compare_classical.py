"""Paired closed-loop classical baseline comparison; no learned corrections."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

VARIANTS = ("b", "rank", "obs-diag", "obs-project")
HOLDOUT = {"crease", "slide", "long"}


def load(path, variant, scans):
    routes = defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["variant"] != variant:
                raise ValueError(f"{path}: wrong variant")
            key = r["scenario"], int(r["seed"])
            i = int(r["scan"])
            if i in routes[key]:
                raise ValueError(f"{path}: duplicate {key}/{i}")
            routes[key][i] = r
    results = {}
    for key, route in routes.items():
        if sorted(route) != list(range(1, scans+1)):
            raise ValueError(f"{path}: incomplete route {key}")
        rows = [route[i] for i in range(1, scans+1)]
        errors, angles = [], []
        distance = sum(float(r["d_truth_step_m"]) for r in rows)
        for r in rows:
            if r["stamp_ns"] != r["estimate_stamp_ns"]:
                continue
            try:
                e = float(r["d_position_error_m"])
                a = float(r["d_rotation_error_rad"])
            except ValueError:
                continue
            if math.isfinite(e) and math.isfinite(a):
                errors.append(e)
                angles.append(a)
        complete = len(errors) == scans
        results[key] = dict(
            scans=scans, aligned=len(errors),
            valid=sum(r["valid"] == "1" for r in rows),
            distance_m=distance,
            ate_m=math.sqrt(mean(e*e for e in errors)) if complete else None,
            terminal_m=errors[-1] if complete else None,
            terminal_deg=math.degrees(angles[-1]) if complete else None,
        )
    return results


def quantile(values, q):
    v = sorted(values)
    i = (len(v)-1)*q
    a = int(i)
    return v[a]+(v[min(a+1,len(v)-1)]-v[a])*(i-a)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--scans", type=int, default=100)
    p.add_argument("--test-seeds", type=int, default=6)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = {v: load(a.directory / f"classical-{v}.csv", v, a.scans)
            for v in VARIANTS}
    keys = set(data["b"])
    if not keys or any(set(d) != keys for d in data.values()):
        raise ValueError("Variant routes do not match")
    for key in keys:
        d0 = data["b"][key]["distance_m"]
        if any(not math.isclose(d[key]["distance_m"], d0, rel_tol=1e-10, abs_tol=1e-10)
               for d in data.values()):
            raise ValueError(f"Different truth path length: {key}")
    seeds = sorted({key[1] for key in keys})
    if not 0 < a.test_seeds < len(seeds):
        p.error("Invalid test seed count")
    test = set(seeds[-a.test_seeds:])
    groups = {"all": sorted(keys),
              "test_motion": sorted(k for k in keys if k[1] in test and k[0] not in HOLDOUT),
              "test_geometry": sorted(k for k in keys if k[1] in test and k[0] in HOLDOUT)}
    report = {"scope": "classical estimator with live map, no learned corrections",
              "test_seeds": sorted(test), "groups": {}, "routes": []}
    for key in sorted(keys):
        report["routes"].append({"scene":key[0],"seed":key[1],
                                  "variants":{v:data[v][key] for v in VARIANTS}})
    for group, kk in groups.items():
        if not kk:
            raise ValueError(f"Empty group: {group}")
        paired = [k for k in kk if all(d[k]["ate_m"] is not None for d in data.values())]
        print(f"\n{group}: {len(paired)}/{len(kk)} fully aligned paired routes")
        summary = {}
        for v in VARIANTS:
            rr = [data[v][k] for k in paired]
            all_rows = [data[v][k] for k in kk]
            row = {"complete_routes":sum(r["ate_m"] is not None for r in all_rows),
                   "aligned_scans":sum(r["aligned"] for r in all_rows),
                   "valid_scans":sum(r["valid"] for r in all_rows),
                   "expected_scans":len(kk)*a.scans}
            if rr:
                for metric in ("ate_m","terminal_m","terminal_deg"):
                    vv = [r[metric] for r in rr]
                    row[metric+"_mean"] = mean(vv)
                    row[metric+"_p95"] = quantile(vv,.95)
                    row[metric+"_max"] = max(vv)
                row["worse_ate_vs_b_routes"] = sum(
                    data[v][k]["ate_m"] > data["b"][k]["ate_m"] + 1e-9 for k in paired)
                print(f"{v:12s} ATE {row['ate_m_mean']:.4f} m "
                      f"p95 {row['ate_m_p95']:.4f} m terminal {row['terminal_m_mean']:.4f} m "
                      f"angle {row['terminal_deg_mean']:.4f} deg "
                      f"valid {row['valid_scans']}/{row['expected_scans']} "
                      f"worse vs b {row['worse_ate_vs_b_routes']}/{len(paired)}")
            else:
                print(v, row)
            summary[v] = row
        print("scene mean ATE: b / rank / obs-diag / obs-project")
        for scene in sorted({k[0] for k in paired}):
            kscene = [k for k in paired if k[0] == scene]
            print(scene, " ".join(f"{mean(data[v][k]['ate_m'] for k in kscene):.4f}"
                                  for v in VARIANTS))
        report["groups"][group] = {"expected_routes":len(kk),
                                    "paired_routes":len(paired),"variants":summary}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Saved",a.output)
    if any(d[k]["ate_m"] is None or d[k]["valid"] != a.scans
           for d in data.values() for k in keys):
        print("WARNING: incomplete or rejected updates; do not silently drop routes in learned evaluation.")


if __name__ == "__main__":
    main()
