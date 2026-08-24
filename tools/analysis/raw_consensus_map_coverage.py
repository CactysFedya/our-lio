#!/usr/bin/env python3

import argparse
from collections import defaultdict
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
        "--cell-size",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--max-radius",
        type=float,
        default=0.4,
    )

    args = parser.parse_args()

    surfels = load_csv(args.map)
    raw = load_csv(args.consensus)

    if "valid" in surfels.dtype.names:
        surfels = surfels[
            surfels["valid"] == 1
        ]

    map_xyz = np.column_stack([
        surfels["x"].astype(float),
        surfels["y"].astype(float),
        surfels["z"].astype(float),
    ])

    cell = args.cell_size

    #
    # Spatial hash of map surfels.
    #
    map_hash = defaultdict(list)

    for i, p in enumerate(map_xyz):
        key = tuple(
            np.floor(
                p / cell
            ).astype(np.int64)
        )

        map_hash[key].append(i)

    span = (
        int(
            np.ceil(
                args.max_radius / cell
            )
        )
        + 1
    )

    max_r2 = args.max_radius ** 2

    print("=" * 68)
    print(" RAW TEMPORAL CONSENSUS -> MAP COVERAGE")
    print("=" * 68)
    print(f"map                     : {args.map}")
    print(f"consensus               : {args.consensus}")
    print(f"map surfels             : {len(map_xyz)}")
    print()

    for threshold in (7, 8, 9):
        reference = raw[
            raw["bin_count"] >= threshold
        ]

        raw_xyz = np.column_stack([
            (
                reference["ix"].astype(float)
                + 0.5
            ) * cell,
            (
                reference["iy"].astype(float)
                + 0.5
            ) * cell,
            (
                reference["iz"].astype(float)
                + 0.5
            ) * cell,
        ])

        nearest = np.full(
            len(raw_xyz),
            np.inf,
            dtype=float,
        )

        for j, p in enumerate(raw_xyz):
            base = np.floor(
                p / cell
            ).astype(np.int64)

            best_d2 = np.inf

            for dx in range(-span, span + 1):
                for dy in range(-span, span + 1):
                    for dz in range(-span, span + 1):
                        key = (
                            int(base[0] + dx),
                            int(base[1] + dy),
                            int(base[2] + dz),
                        )

                        indices = map_hash.get(key)

                        if not indices:
                            continue

                        candidates = map_xyz[indices]

                        delta = (
                            candidates - p
                        )

                        d2 = np.einsum(
                            "ij,ij->i",
                            delta,
                            delta,
                        )

                        local = float(
                            np.min(d2)
                        )

                        if local < best_d2:
                            best_d2 = local

            if best_d2 <= max_r2:
                nearest[j] = np.sqrt(
                    best_d2
                )

        print("-" * 68)
        print(
            f"RAW REFERENCE >= {threshold}/9 TEMPORAL BINS"
        )
        print("-" * 68)

        print(
            f"reference voxels        : "
            f"{len(reference)}"
        )

        for radius in (
            0.20,
            0.30,
            0.40,
        ):
            matched = (
                nearest <= radius
            )

            n = int(
                np.count_nonzero(
                    matched
                )
            )

            print(
                f"coverage <= {radius:.2f} m      : "
                f"{n} "
                f"({n / len(reference):.2%})"
            )

        finite = np.isfinite(nearest)

        if np.any(finite):
            values = nearest[finite]

            print(
                f"nearest median          : "
                f"{np.median(values):.4f} m"
            )

            print(
                f"nearest p95             : "
                f"{np.percentile(values,95):.4f} m"
            )

        print()


if __name__ == "__main__":
    main()
