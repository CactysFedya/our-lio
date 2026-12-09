#!/usr/bin/env python3
"""Summarize paired final-scan metrics without dropping rejected scans."""
import collections
import csv
import json
import math
import statistics
import sys

path, seed, scenarios, scans = sys.argv[1:]
seed, scenarios, scans = map(int, (seed, scenarios, scans))
profiles = {"v1", "rank", "geo-center", "geo-normal", "group-effective",
            "group-effective-normal", "group-effective-normal-center"}
maps = {"oracle", "surveyed", "self-frozen", "live"}
rows = list(csv.DictReader(open(path)))
assert len(rows) == scenarios * len(maps) * len(profiles) * scans
groups = collections.defaultdict(list)
for r in rows:
    assert None not in r and all(v is not None for v in r.values()), "Malformed CSV row"
    assert int(r["seed"]) == seed
    assert r["map"] in maps and r["variant"] in profiles
    groups[r["scenario"], r["map"], r["variant"]].append(r)
assert len(groups) == scenarios * len(maps) * len(profiles)
fields = ("position_m", "gauge_position_m", "nees_pose", "z_error_m",
          "gauge_z_error_m", "z_variance_m2", "z_nees", "z_displacement_error_m",
          "floor_thickness_m")
def number(row, field):
    try:
        x = float(row[field])
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None

result = []
for (scenario, mode, variant), rs in sorted(groups.items()):
    rs.sort(key=lambda r: int(r["scan"]))
    assert [int(r["scan"]) for r in rs] == list(range(1, scans + 1))
    aligned = [r for r in rs if r["truth_stamp_ns"] == r["estimate_stamp_ns"]]
    final = rs[-1]
    result.append(dict(scenario=scenario, seed=seed, map=mode, variant=variant,
                       scans=scans, accepted=sum(r["accepted"] == "1" for r in rs),
                       aligned=len(aligned),
                       final_accepted=final["accepted"] == "1",
                       final_aligned=final["truth_stamp_ns"] == final["estimate_stamp_ns"],
                       final={f: number(final, f) for f in fields},
                       first={f: number(rs[0], f) for f in fields},
                       finite_counts={f: sum(number(r, f) is not None for r in rs) for f in fields}))
print(json.dumps(result, indent=2, allow_nan=False))
