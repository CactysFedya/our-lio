#!/usr/bin/env python3
"""Instrument the pinned V2 C7 benchmark, never the estimator core."""
import pathlib
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
expected = "761461c8c41d80078984c98e9d357845615e52af"
actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
if actual != expected:
    raise SystemExit(f"Unexpected source revision: {actual}")
path = root / "tests/pose_consistency_benchmark.cpp"
source = path.read_text()
edits = [
  [
    "if (variant == \"group-effective\" || variant.starts_with(\"recheck-group\"))",
    "if (variant.starts_with(\"group-effective\") || variant.starts_with(\"recheck-group\"))"
  ],
  [
    "variant == \"geo-center\" || variant == \"geo-all\" || variant == \"geo-it3\" ||\n      variant.starts_with(\"recheck-geom\");",
    "variant == \"geo-center\" || variant == \"geo-all\" || variant == \"geo-it3\" ||\n      variant.starts_with(\"recheck-geom\") || variant == \"group-effective-normal-center\";"
  ],
  [
    "variant == \"geo-normal\" || variant == \"geo-all\" || variant == \"geo-it3\" ||\n      variant.starts_with(\"recheck-geom\");",
    "variant == \"geo-normal\" || variant == \"geo-all\" || variant == \"geo-it3\" ||\n      variant.starts_with(\"recheck-geom\") || variant.starts_with(\"group-effective-normal\");"
  ],
  [
    "std::cout << \",,,,,,,,,,,,,,\\n\";",
    "std::cout << \",,,,,,,,,,,,,,,,,,,\\n\";"
  ],
  [
    "std::cout << ',' << gauge_position << ',' << gauge_rotation << '\\n';",
    "const double z_error = state.pose.translation.z() - truth.translation.z();\n    const double gauge_z_error =\n        state.pose.translation.z() - gauge.transform(truth.translation).z();\n    const double z_variance = p(5, 5);\n    std::cout << ',' << gauge_position << ',' << gauge_rotation\n              << ',' << z_error << ',' << gauge_z_error << ',' << z_variance\n              << ',' << (z_variance > 0 ? z_error * z_error / z_variance\n                                        : std::numeric_limits<double>::quiet_NaN())\n              << ',' << (state.pose.translation.z() - data.initial.pose.translation.z()\n                        - (truth.translation.z() - truth_start.translation.z())) << '\\n';"
  ],
  [
    "\"oracle_residual_m,oracle_s_m2,gauge_position_m,gauge_rotation_rad\\n\";",
    "\"oracle_residual_m,oracle_s_m2,gauge_position_m,gauge_rotation_rad,\"\n         \"z_error_m,gauge_z_error_m,z_variance_m2,z_nees,z_displacement_error_m\\n\";"
  ],
  [
    "{\"v1\", \"dirty\", \"b\", \"rank\", \"rank-full\", \"it1\", \"it3\",\n              \"geo-center\", \"geo-normal\", \"group-effective\", \"obs-diag\",\n              \"obs-project\", \"recheck-innovation\", \"recheck-geom-innovation\",\n              \"recheck-it3-innovation\"}",
    "{\"v1\", \"rank\", \"geo-center\", \"geo-normal\", \"group-effective\",\n              \"group-effective-normal\", \"group-effective-normal-center\"}"
  ]
]
for before, after in edits:
    if source.count(before) != 1:
        raise SystemExit("Unexpected benchmark source: " + before)
    source = source.replace(before, after)
path.write_text(source)
