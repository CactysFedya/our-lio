#!/usr/bin/env python3

import sys
from pathlib import Path

import numpy as np


def pct(x, q):
    return float(np.percentile(x, q))


def main():
    if len(sys.argv) != 2:
        raise SystemExit(
            "usage: final_map_summary.py final_map.csv"
        )

    path = Path(sys.argv[1])

    data = np.genfromtxt(
        path,
        delimiter=",",
        names=True,
        dtype=None,
        encoding=None,
    )

    if data.size == 0:
        raise RuntimeError("empty map")

    data = np.atleast_1d(data)

    valid = data["valid"] == 1
    d = data[valid]

    obs = d["observations"].astype(float)
    eff = d["effective_observations"].astype(float)
    plan = d["planarity"].astype(float)

    p_p = d["p_persistent"].astype(float)
    p_t = d["p_transient"].astype(float)
    p_d = d["p_dynamic"].astype(float)

    updates = d["stability_updates"].astype(float)
    trust = d["map_persistence_trust"].astype(float)

    trained = updates >= 3

    print("=" * 54)
    print(" FINAL SURFEL MAP SUMMARY")
    print("=" * 54)
    print(f"file                    : {path}")
    print(f"surfels total           : {len(data)}")
    print(f"surfels valid           : {len(d)}")
    print()

    print("GEOMETRIC SUPPORT")
    print(f"observations mean       : {obs.mean():.3f}")
    print(f"observations median     : {np.median(obs):.3f}")
    print(f"observations p95        : {pct(obs,95):.3f}")
    print()

    print(f"effective obs mean      : {eff.mean():.3f}")
    print(f"effective obs median    : {np.median(eff):.3f}")
    print(f"effective obs p95       : {pct(eff,95):.3f}")
    print()

    ratio = np.divide(
        eff,
        np.maximum(obs, 1.0),
    )

    print(f"effective/raw mean      : {ratio.mean():.4f}")
    print(f"effective/raw median    : {np.median(ratio):.4f}")
    print()

    print("GEOMETRY")
    print(f"planarity mean          : {plan.mean():.4f}")
    print(f"planarity median        : {np.median(plan):.4f}")
    print(f"planarity p95           : {pct(plan,95):.4f}")
    print()

    print("TEMPORAL STATE")
    print(f"trained >=3 updates     : {trained.sum()}")
    print(f"trained fraction        : {trained.mean():.4f}")

    if trained.any():
        pt = p_p[trained]
        tt = p_t[trained]
        dt = p_d[trained]

        cls = np.argmax(
            np.column_stack([pt, tt, dt]),
            axis=1,
        )

        persistent = np.count_nonzero(cls == 0)
        transient = np.count_nonzero(cls == 1)
        dynamic = np.count_nonzero(cls == 2)

        n = len(cls)

        print()
        print(f"persistent argmax       : {persistent} ({persistent/n:.2%})")
        print(f"transient argmax        : {transient} ({transient/n:.2%})")
        print(f"dynamic argmax          : {dynamic} ({dynamic/n:.2%})")

        print()
        print(f"Ppersistent mean        : {pt.mean():.4f}")
        print(f"Ptransient mean         : {tt.mean():.4f}")
        print(f"Pdynamic mean           : {dt.mean():.4f}")

        print()
        print(f"map trust mean          : {trust[trained].mean():.4f}")
        print(f"map trust median        : {np.median(trust[trained]):.4f}")
    else:
        print(
            "temporal classification : N/A "
            "(no trained temporal states)"
        )


if __name__ == "__main__":
    main()
