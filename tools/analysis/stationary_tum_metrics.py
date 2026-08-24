#!/usr/bin/env python3

import math
import sys
from pathlib import Path

import numpy as np


def q_normalize(q):
    n = np.linalg.norm(q)
    if n == 0:
        raise ValueError("zero quaternion")
    return q / n


def q_conjugate(q):
    x, y, z, w = q
    return np.array([-x, -y, -z, w])


def q_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b

    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def relative_angle_deg(q0, qi):
    q0 = q_normalize(q0)
    qi = q_normalize(qi)

    qr = q_multiply(
        q_conjugate(q0),
        qi,
    )

    qr = q_normalize(qr)

    # q and -q represent same rotation.
    w = np.clip(abs(qr[3]), 0.0, 1.0)

    return math.degrees(
        2.0 * math.acos(w)
    )


def percentile(x, p):
    return float(np.percentile(x, p))


if len(sys.argv) != 2:
    raise SystemExit(
        "usage: stationary_tum_metrics.py trajectory.tum"
    )

path = Path(sys.argv[1])

data = np.loadtxt(path)

if data.ndim == 1:
    data = data.reshape(1, -1)

if data.shape[1] != 8:
    raise SystemExit(
        f"expected TUM 8 columns, got {data.shape[1]}"
    )

t = data[:, 0]
p = data[:, 1:4]
q = data[:, 4:8]

t_rel = t - t[0]

# ---------------------------------------------------------
# Zero-motion error relative to initial estimate
# ---------------------------------------------------------

dp = p - p[0]

position_error = np.linalg.norm(
    dp,
    axis=1,
)

orientation_error = np.array([
    relative_angle_deg(
        q[0],
        qi,
    )
    for qi in q
])

# ---------------------------------------------------------
# Frame-to-frame jitter
# ---------------------------------------------------------

step_translation = np.linalg.norm(
    np.diff(p, axis=0),
    axis=1,
)

step_rotation = np.array([
    relative_angle_deg(
        q[i],
        q[i + 1],
    )
    for i in range(len(q) - 1)
])


def crossing(values, threshold):
    idx = np.flatnonzero(
        values >= threshold
    )

    if len(idx) == 0:
        return None

    i = int(idx[0])

    return (
        i,
        float(t_rel[i]),
        float(values[i]),
    )


print("==============================================")
print(" STATIONARY LIO METRICS")
print("==============================================")

print(f"samples             : {len(t)}")
print(f"duration            : {t_rel[-1]:.3f} s")

print()
print("POSITION ERROR FROM INITIAL")
print(
    f"final               : "
    f"{position_error[-1] * 100.0:.3f} cm"
)
print(
    f"RMS                 : "
    f"{math.sqrt(np.mean(position_error**2)) * 100.0:.3f} cm"
)
print(
    f"median              : "
    f"{np.median(position_error) * 100.0:.3f} cm"
)
print(
    f"p95                 : "
    f"{percentile(position_error, 95) * 100.0:.3f} cm"
)
print(
    f"max                 : "
    f"{np.max(position_error) * 100.0:.3f} cm"
)

print()
print("ORIENTATION ERROR FROM INITIAL")
print(
    f"final               : "
    f"{orientation_error[-1]:.4f} deg"
)
print(
    f"RMS                 : "
    f"{math.sqrt(np.mean(orientation_error**2)):.4f} deg"
)
print(
    f"median              : "
    f"{np.median(orientation_error):.4f} deg"
)
print(
    f"p95                 : "
    f"{percentile(orientation_error, 95):.4f} deg"
)
print(
    f"max                 : "
    f"{np.max(orientation_error):.4f} deg"
)

print()
print("FRAME-TO-FRAME TRANSLATION JITTER")
print(
    f"RMS                 : "
    f"{math.sqrt(np.mean(step_translation**2)) * 1000.0:.3f} mm"
)
print(
    f"p95                 : "
    f"{percentile(step_translation, 95) * 1000.0:.3f} mm"
)
print(
    f"max                 : "
    f"{np.max(step_translation) * 1000.0:.3f} mm"
)

print()
print("FRAME-TO-FRAME ROTATION JITTER")
print(
    f"RMS                 : "
    f"{math.sqrt(np.mean(step_rotation**2)):.4f} deg"
)
print(
    f"p95                 : "
    f"{percentile(step_rotation, 95):.4f} deg"
)
print(
    f"max                 : "
    f"{np.max(step_rotation):.4f} deg"
)

print()
print("FIRST THRESHOLD CROSSINGS")

for threshold_m in (
    0.02,
    0.05,
    0.10,
):
    result = crossing(
        position_error,
        threshold_m,
    )

    label = f"position >= {threshold_m*100:.0f} cm"

    if result is None:
        print(f"{label:22}: never")
    else:
        i, ts, value = result

        print(
            f"{label:22}: "
            f"t={ts:.3f}s "
            f"scan={i} "
            f"value={value*100:.3f}cm"
        )

for threshold_deg in (
    0.5,
    1.0,
    2.0,
    5.0,
):
    result = crossing(
        orientation_error,
        threshold_deg,
    )

    label = f"rotation >= {threshold_deg:g} deg"

    if result is None:
        print(f"{label:22}: never")
    else:
        i, ts, value = result

        print(
            f"{label:22}: "
            f"t={ts:.3f}s "
            f"scan={i} "
            f"value={value:.3f}deg"
        )
