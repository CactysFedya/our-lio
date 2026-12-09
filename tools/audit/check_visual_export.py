#!/usr/bin/env python3
"""Verify the visual baseline exports against the emitted trajectory and log."""
import csv
import math
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
def tum(name):
    rows = [list(map(float, s.split())) for s in (root / name).read_text().splitlines()]
    assert len(rows) == 19
    assert all(len(r) == 8 and all(map(math.isfinite, r)) for r in rows)
    assert all(abs(r[0]-i*.1)<1e-10 for i,r in enumerate(rows))
    assert all(abs(sum(x*x for x in r[4:])-1)<1e-9 for r in rows)
    return rows

truth, base, stable = [tum(n) for n in ("truth.tum", "baseline.tum", "stability.tum")]
with (root/"errors.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 19
for i,r in enumerate(rows):
    assert int(r["stamp_ns"]) == i*100000000
    for name, pose in (("baseline",base),("stability",stable)):
        delta = [pose[i][k]-truth[i][k] for k in (1,2,3)]
        assert math.isclose(float(r[name+"_position_m"]), math.sqrt(sum(x*x for x in delta)), abs_tol=1e-12)
        assert math.isclose(float(r[name+"_z_m"]), delta[-1], abs_tol=1e-12)
for name,width in (("truth-static.ply",3),("truth-initial-dynamic.ply",3),("baseline-map.ply",6),("stability-map.ply",6)):
    lines = (root/name).read_text().splitlines()
    assert lines[:2] == ["ply","format ascii 1.0"]
    count = int(next(l for l in lines if l.startswith("element vertex ")).split()[-1])
    points = [list(map(float,l.split())) for l in lines[lines.index("end_header")+1:]]
    assert count == len(points) and count>0
    assert all(len(p)==width and all(map(math.isfinite,p)) for p in points)
    print(name, count)
log = pathlib.Path(sys.argv[2]).read_text()
for name, label in (("baseline","V3.2"),("stability","OUR")):
    rms = math.sqrt(sum(float(r[name+"_position_m"])**2 for r in rows[7:])/12)
    printed = float(next(l for l in log.splitlines() if l.startswith(label+" RMS translation error:")).split(":")[1].split()[0])
    assert math.isclose(rms,printed,abs_tol=1e-9)
    print(name, "RMS m", rms)
print("PASS visual export: 19 aligned poses per trajectory, PLY, CSV and RMS")
