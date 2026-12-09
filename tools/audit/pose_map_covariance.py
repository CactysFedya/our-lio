#!/usr/bin/env python3
"""D1: linear Gaussian pose/map cross-covariance diagnostic (stdlib only)."""
import argparse
import csv
import math
import random
from pathlib import Path

POLICIES = ("joint", "independent_map", "fixed_map")
CASES = (
    ("known_map", 0.0, 0.01, 0.0, 0.0004),
    ("independent_map", 0.0, 0.01, 0.0064, 0.0004),
    ("shared_translation", 0.01, 0.0, 0.0, 0.0004),
    ("partial_shared", 0.0081, 0.0016, 0.0009, 0.0004),
)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def close(actual, expected, message, rel=1e-10, absolute=1e-12):
    require(math.isclose(actual, expected, rel_tol=rel, abs_tol=absolute),
            f"{message}: {actual} != {expected}")

def innovation(cov, noise):
    p, m, c = cov
    return p + m - 2 * c + noise

def update(cov, noise, kx, km):
    p, m, c = cov
    s = innovation(cov, noise)
    a, b = p - c, c - m
    return (p - 2*kx*a + kx*kx*s,
            m - 2*km*b + km*km*s,
            c - kx*b - km*a + kx*km*s)

def check_cov(cov):
    p, m, c = cov
    require(all(math.isfinite(x) for x in cov), "Nonfinite covariance")
    require(p >= -1e-12 and m >= -1e-12 and p*m-c*c >= -1e-12,
            f"Covariance not PSD: {cov}")

def analytic(prior, noise, policy, steps):
    actual = prior
    p, m, c = prior
    declared = prior if policy == "joint" else (p, m if policy == "independent_map" else 0., 0.)
    rows = []
    for step in range(1, steps+1):
        p, m, c = declared
        s = innovation(declared, noise)
        true_s = innovation(actual, noise)
        require(s > 0 and true_s > 0, "Invalid innovation variance")
        kx = (p-c)/s
        km = (c-m)/s if policy == "joint" else 0.
        actual = update(actual, noise, kx, km)
        declared = update(declared, noise, kx, km)
        if policy != "joint":
            # The approximation keeps the original map covariance and discards cross-covariance.
            declared = (declared[0], m, 0.)
        check_cov(actual)
        check_cov(declared)
        require(declared[0] > 0, "Nonpositive pose variance")
        rows.append(dict(step=step, gain_pose=kx, gain_map=km,
                         innovation_var=s, true_innovation_var=true_s,
                         pose_var=declared[0], true_pose_var=actual[0],
                         map_var=declared[1], true_map_var=actual[1],
                         cross_cov=declared[2], true_cross_cov=actual[2],
                         expected_nis=true_s/s, expected_nees=actual[0]/declared[0]))
    return rows

def monte_carlo(case, schedules, trials, seed):
    _, shared, pose_only, map_only, noise = case
    rng = random.Random(seed)
    steps = len(schedules["joint"])
    sums = {policy: [[0., 0., 0., 0.] for _ in range(steps)] for policy in POLICIES}
    roots = [math.sqrt(v) for v in (shared, pose_only, map_only, noise)]
    for _ in range(trials):
        common = rng.gauss(0., roots[0])
        x = common + rng.gauss(0., roots[1])
        m = common + rng.gauss(0., roots[2])
        noises = [rng.gauss(0., roots[3]) for _ in range(steps)]
        for policy in POLICIES:
            ex, em = x, m
            for i, (row, v) in enumerate(zip(schedules[policy], noises)):
                residual = ex-em+v
                ex -= row["gain_pose"]*residual
                em -= row["gain_map"]*residual
                total = sums[policy][i]
                total[0] += residual*residual
                total[1] += ex*ex
                total[2] += em*em
                total[3] += ex*em
    return sums

def run(trials, steps, seed):
    output = []
    for case_index, case in enumerate(CASES):
        name, shared, pose_only, map_only, noise = case
        prior = (shared+pose_only, shared+map_only, shared)
        schedules = {p: analytic(prior, noise, p, steps) for p in POLICIES}
        sums = monte_carlo(case, schedules, trials, seed+case_index)
        for policy, rows in schedules.items():
            for i, row in enumerate(rows):
                residual2, pose2, map2, cross = (x/trials for x in sums[policy][i])
                close(residual2, row["true_innovation_var"], "MC innovation", rel=.06)
                close(pose2, row["true_pose_var"], "MC pose", rel=.06)
                close(map2, row["true_map_var"], "MC map", rel=.06)
                # Cross moments may be zero: use an absolute bound scaled by marginal stds.
                scale = math.sqrt(row["true_pose_var"]*row["true_map_var"])
                close(cross, row["true_cross_cov"], "MC cross", rel=.06, absolute=.06*scale+1e-12)
                if policy == "joint":
                    close(row["expected_nis"], 1., "Exact NIS")
                    close(row["expected_nees"], 1., "Exact NEES")
                    close(row["cross_cov"], row["true_cross_cov"], "Exact cross")
                output.append(dict(scenario=name, policy=policy, seed=seed+case_index,
                                   trials=trials, **row, mc_pose_var=pose2, mc_map_var=map2,
                                   mc_cross_cov=cross, mc_nis=residual2/row["innovation_var"],
                                   mc_nees=pose2/row["pose_var"]))
        if name == "shared_translation":
            for row in schedules["joint"]:
                close(row["gain_pose"], 0., "Gauge pose gain")
                close(row["gain_map"], 0., "Gauge map gain")
                close(row["pose_var"], shared, "Gauge variance must remain")
                close(row["cross_cov"], shared, "Gauge cross must remain")
            for policy in ("fixed_map", "independent_map"):
                require(schedules[policy][-1]["expected_nees"] > 2.,
                        "Missing shared-gauge overconfidence counterexample")
        if name == "known_map":
            for policy in POLICIES:
                for exact, other in zip(schedules["joint"], schedules[policy]):
                    close(exact["pose_var"], other["pose_var"], "Known map agreement")
    return output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30000)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=61501)
    parser.add_argument("--out", type=Path, default=Path("pose-map-results.csv"))
    args = parser.parse_args()
    require(args.trials >= 20000 and 8 <= args.steps <= 32, "Use >=20000 trials and 8–32 steps")
    rows = run(args.trials, args.steps, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["step"] == args.steps:
            print(f'{row["scenario"]:20} {row["policy"]:16} '
                  f'NEES expected={row["expected_nees"]:9.3f} MC={row["mc_nees"]:9.3f} '
                  f'pose sigma claimed={math.sqrt(row["pose_var"]):.5f} '
                  f'true={math.sqrt(row["true_pose_var"]):.5f} m')
    print(f"PASS {len(rows)} analytic/Monte Carlo comparisons")

if __name__ == "__main__":
    main()
