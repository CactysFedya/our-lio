#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np


def load_csv(path):
    data = np.genfromtxt(
        path,
        delimiter=",",
        names=True,
        dtype=None,
        encoding=None,
    )

    if data.size == 0:
        raise RuntimeError(f"empty CSV: {path}")

    return np.atleast_1d(data)


def safe_corr(a, b):
    if len(a) < 2:
        return float("nan")

    if np.std(a) == 0.0 or np.std(b) == 0.0:
        return float("nan")

    return float(
        np.corrcoef(a, b)[0, 1]
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--map",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--consensus",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--raw-voxel-size",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--max-radius",
        type=float,
        default=0.4,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    surfels = load_csv(args.map)
    raw = load_csv(args.consensus)

    # -----------------------------------------------------
    # Map only valid finalized surfels.
    # -----------------------------------------------------

    if "valid" in surfels.dtype.names:
        surfels = surfels[
            surfels["valid"] == 1
        ]

    xyz = np.column_stack([
        surfels["x"].astype(float),
        surfels["y"].astype(float),
        surfels["z"].astype(float),
    ])

    # -----------------------------------------------------
    # Build raw spatial hash.
    # -----------------------------------------------------

    raw_hash = {}

    for row in raw:
        key = (
            int(row["ix"]),
            int(row["iy"]),
            int(row["iz"]),
        )

        raw_hash[key] = (
            int(row["bin_count"]),
            float(row["bin_fraction"]),
            int(row["scan_count"]),
            int(row["point_count"]),
        )

    voxel = args.raw_voxel_size

    # Extra one-cell margin because distance is measured
    # from surfel position to raw voxel CENTER.
    span = (
        int(
            np.ceil(
                args.max_radius / voxel
            )
        )
        + 1
    )

    n = len(xyz)

    nearest_distance = np.full(
        n,
        np.inf,
        dtype=float,
    )

    nearest_bin_count = np.zeros(
        n,
        dtype=np.int32,
    )

    nearest_bin_fraction = np.zeros(
        n,
        dtype=float,
    )

    nearest_scan_count = np.zeros(
        n,
        dtype=np.int32,
    )

    nearest_point_count = np.zeros(
        n,
        dtype=np.int64,
    )

    max_r2 = args.max_radius ** 2

    # -----------------------------------------------------
    # Nearest occupied raw-consensus voxel.
    #
    # IMPORTANT:
    # choose nearest geometry, NOT highest consensus.
    # Otherwise a moving object near a static wall could
    # incorrectly inherit the wall's temporal support.
    # -----------------------------------------------------

    for i, p in enumerate(xyz):
        base = np.floor(
            p / voxel
        ).astype(np.int64)

        best_d2 = np.inf
        best_value = None

        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for dz in range(-span, span + 1):
                    key = (
                        int(base[0] + dx),
                        int(base[1] + dy),
                        int(base[2] + dz),
                    )

                    value = raw_hash.get(key)

                    if value is None:
                        continue

                    center = np.array(
                        [
                            (key[0] + 0.5) * voxel,
                            (key[1] + 0.5) * voxel,
                            (key[2] + 0.5) * voxel,
                        ],
                        dtype=float,
                    )

                    delta = p - center
                    d2 = float(
                        np.dot(
                            delta,
                            delta,
                        )
                    )

                    if d2 < best_d2:
                        best_d2 = d2
                        best_value = value

        if (
            best_value is not None
            and best_d2 <= max_r2
        ):
            nearest_distance[i] = np.sqrt(
                best_d2
            )

            (
                nearest_bin_count[i],
                nearest_bin_fraction[i],
                nearest_scan_count[i],
                nearest_point_count[i],
            ) = best_value

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    print("=" * 64)
    print(" MAP -> RAW TEMPORAL CONSENSUS")
    print("=" * 64)
    print(f"map                     : {args.map}")
    print(f"consensus               : {args.consensus}")
    print(f"surfels                 : {n}")
    print(f"raw consensus voxels    : {len(raw)}")
    print()

    radii = (
        0.20,
        0.30,
        0.40,
    )

    for radius in radii:
        matched = (
            nearest_distance <= radius
        )

        nm = int(
            np.count_nonzero(matched)
        )

        print("-" * 64)
        print(f"MATCH RADIUS <= {radius:.2f} m")
        print("-" * 64)

        print(
            f"matched                 : "
            f"{nm} ({nm / n:.2%})"
        )

        print(
            f"unmatched               : "
            f"{n - nm} ({(n - nm) / n:.2%})"
        )

        if nm == 0:
            print()
            continue

        bc = nearest_bin_count[matched]
        bf = nearest_bin_fraction[matched]
        dist = nearest_distance[matched]

        low = bc <= 2

        medium = (
            (bc >= 3) &
            (bc <= 6)
        )

        high7 = bc >= 7
        high8 = bc >= 8
        high9 = bc >= 9

        print()
        print("TEMPORAL CONSENSUS OF MATCHED SURFELS")

        print(
            f"low 1-2 bins            : "
            f"{np.count_nonzero(low)} "
            f"({np.mean(low):.2%})"
        )

        print(
            f"medium 3-6 bins         : "
            f"{np.count_nonzero(medium)} "
            f"({np.mean(medium):.2%})"
        )

        print(
            f"high >=7 bins           : "
            f"{np.count_nonzero(high7)} "
            f"({np.mean(high7):.2%})"
        )

        print(
            f"high >=8 bins           : "
            f"{np.count_nonzero(high8)} "
            f"({np.mean(high8):.2%})"
        )

        print(
            f"all 9 bins              : "
            f"{np.count_nonzero(high9)} "
            f"({np.mean(high9):.2%})"
        )

        print()
        print(
            f"bin_count mean          : "
            f"{bc.mean():.3f}"
        )

        print(
            f"bin_count median        : "
            f"{np.median(bc):.3f}"
        )

        print(
            f"bin_fraction mean       : "
            f"{bf.mean():.4f}"
        )

        print()
        print(
            f"distance median         : "
            f"{np.median(dist):.4f} m"
        )

        print(
            f"distance p95            : "
            f"{np.percentile(dist, 95):.4f} m"
        )

        print()

    # -----------------------------------------------------
    # Independent validation of OUR temporal classes.
    #
    # Only meaningful when temporal state was actually
    # trained (FULL etc.). Baseline automatically skips it.
    # -----------------------------------------------------

    if (
        "stability_updates" in surfels.dtype.names
        and "p_persistent" in surfels.dtype.names
    ):
        updates = surfels[
            "stability_updates"
        ].astype(float)

        trained = updates >= 3

        nominal_match = (
            nearest_distance <= 0.30
        )

        usable = trained & nominal_match

        if np.any(trained):
            pp = surfels[
                "p_persistent"
            ].astype(float)

            pt = surfels[
                "p_transient"
            ].astype(float)

            pd = surfels[
                "p_dynamic"
            ].astype(float)

            classes = np.argmax(
                np.column_stack([
                    pp,
                    pt,
                    pd,
                ]),
                axis=1,
            )

            print("=" * 64)
            print(" TEMPORAL CLASS vs INDEPENDENT RAW CONSENSUS")
            print(" nominal spatial radius = 0.30 m")
            print("=" * 64)

            names = (
                "persistent",
                "transient",
                "dynamic",
            )

            for class_id, name in enumerate(names):
                mask = (
                    usable &
                    (classes == class_id)
                )

                count = int(
                    np.count_nonzero(mask)
                )

                print()
                print(f"{name.upper()}")

                print(
                    f"matched trained surfels : "
                    f"{count}"
                )

                if count == 0:
                    continue

                bc = nearest_bin_count[mask]

                print(
                    f"raw bins mean           : "
                    f"{bc.mean():.3f}"
                )

                print(
                    f"raw bins median         : "
                    f"{np.median(bc):.3f}"
                )

                print(
                    f"raw >=7 bins            : "
                    f"{np.mean(bc >= 7):.2%}"
                )

                print(
                    f"raw <=2 bins            : "
                    f"{np.mean(bc <= 2):.2%}"
                )

            print()
            print("CONTINUOUS CORRELATIONS")

            raw_score = nearest_bin_fraction[
                usable
            ]

            print(
                f"Ppersistent vs raw      : "
                f"{safe_corr(pp[usable], raw_score):.4f}"
            )

            print(
                f"Pdynamic vs raw         : "
                f"{safe_corr(pd[usable], raw_score):.4f}"
            )

            if (
                "map_persistence_trust"
                in surfels.dtype.names
            ):
                trust = surfels[
                    "map_persistence_trust"
                ].astype(float)

                print(
                    f"map trust vs raw        : "
                    f"{safe_corr(trust[usable], raw_score):.4f}"
                )

            print()

    # -----------------------------------------------------
    # Optional annotated output for later visualization.
    # -----------------------------------------------------

    if args.output is not None:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output = np.column_stack([
            xyz,
            nearest_distance,
            nearest_bin_count,
            nearest_bin_fraction,
            nearest_scan_count,
            nearest_point_count,
        ])

        np.savetxt(
            args.output,
            output,
            delimiter=",",
            header=(
                "x,y,z,"
                "raw_nearest_distance_m,"
                "raw_bin_count,"
                "raw_bin_fraction,"
                "raw_scan_count,"
                "raw_point_count"
            ),
            comments="",
        )

        print(
            f"annotated output        : {args.output}"
        )


if __name__ == "__main__":
    main()
