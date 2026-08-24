#!/usr/bin/env python3

import sys
from pathlib import Path
import yaml


def point_cloud(name, topic, color, size=5):
    return {
        "Alpha": 1,
        "Autocompute Intensity Bounds": True,
        "Axis": "Z",
        "Channel Name": "intensity",
        "Class": "rviz_default_plugins/PointCloud2",
        "Color": color,
        "Color Transformer": "FlatColor",
        "Decay Time": 0,
        "Enabled": True,
        "Invert Rainbow": False,
        "Max Color": "255; 255; 255",
        "Min Color": "0; 0; 0",
        "Name": name,
        "Position Transformer": "XYZ",
        "Selectable": True,
        "Size (Pixels)": size,
        "Size (m)": 0.01,
        "Style": "Points",
        "Topic": {
            "Depth": 5,
            "Durability Policy": "Transient Local",
            "Filter size": 10,
            "History Policy": "Keep Last",
            "Reliability Policy": "Reliable",
            "Value": topic,
        },
        "Use Fixed Frame": True,
        "Use rainbow": False,
        "Value": True,
    }


if len(sys.argv) != 3:
    raise SystemExit(
        "usage: prepare_our_lio_rviz.py INPUT OUTPUT"
    )

src = Path(sys.argv[1])
dst = Path(sys.argv[2])

data = yaml.safe_load(src.read_text())

manager = data["Visualization Manager"]

manager["Global Options"]["Fixed Frame"] = "our_lio_init"

# Existing FAST-LIVO2 displays.
for display in manager.get("Displays", []):
    # Replace explicit odom references.
    if display.get("Reference Frame") == "odom":
        display["Reference Frame"] = "our_lio_init"

    children = display.get("Displays", [])

    for child in children:
        topic = child.get("Topic")

        if not isinstance(topic, dict):
            continue

        value = topic.get("Value")

        if value == "/cloud_registered":
            topic["Value"] = "/our_lio/cloud_registered"

            # OUR-LIO publishes XYZ + intensity.
            if child.get("Color Transformer") == "RGB8":
                child["Color Transformer"] = "FlatColor"

        elif value == "/aft_mapped_to_init":
            topic["Value"] = "/our_lio/odometry"


# Remove an old generated stability group if script is run again.
manager["Displays"] = [
    d
    for d in manager["Displays"]
    if d.get("Name") != "OUR-LIO Stability"
]

stability_group = {
    "Class": "rviz_common/Group",
    "Enabled": True,
    "Name": "OUR-LIO Stability",
    "Displays": [
        point_cloud(
            "Persistent",
            "/our_lio/map_persistent",
            "40; 220; 70",
            5,
        ),
        point_cloud(
            "Transient",
            "/our_lio/map_transient",
            "255; 210; 40",
            6,
        ),
        point_cloud(
            "Dynamic",
            "/our_lio/map_dynamic",
            "255; 45; 45",
            7,
        ),
    ],
}

manager["Displays"].append(
    stability_group
)

dst.parent.mkdir(
    parents=True,
    exist_ok=True,
)

dst.write_text(
    yaml.safe_dump(
        data,
        sort_keys=False,
        allow_unicode=True,
    )
)

print(dst)
