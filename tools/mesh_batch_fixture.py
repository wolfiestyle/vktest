#!/usr/bin/env python3
"""Generate a glTF draw-submission benchmark with no external assets."""

import argparse
import base64
import json
import math
import struct
from pathlib import Path


def grid(count):
    columns = math.ceil(math.sqrt(count * 1.5))
    rows = math.ceil(count / columns)
    step = min(3.0 / columns, 2.0 / rows)
    for index in range(count):
        row, column = divmod(index, columns)
        yield [(column - (columns - 1) / 2) * step, (row - (rows - 1) / 2) * step, 0.0], step


def fixture(count, packed):
    triangle = [(-0.35, -0.30, 0.0), (0.35, -0.30, 0.0), (0.0, 0.35, 0.0)]
    if packed:
        vertices = [
            (translation[0] + x * scale, translation[1] + y * scale, z)
            for translation, scale in grid(count)
            for x, y, z in triangle
        ]
        nodes = [{"mesh": 0}]
    else:
        vertices = triangle
        nodes = [
            {"mesh": 0, "translation": translation, "scale": [scale, scale, 1.0]}
            for translation, scale in grid(count)
        ]

    positions = struct.pack("<" + "f" * (3 * len(vertices)), *(value for vertex in vertices for value in vertex))
    bounds = list(zip(*vertices))
    uri = "data:application/octet-stream;base64," + base64.b64encode(positions).decode("ascii")
    return {
        "asset": {"version": "2.0", "generator": "vkengine mesh batch benchmark"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "extensionsRequired": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "materials": [{
            "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.3, 0.1, 1.0]},
            "extensions": {"KHR_materials_unlit": {}},
        }],
        "buffers": [{"byteLength": len(positions), "uri": uri}],
        "bufferViews": [{"buffer": 0, "byteLength": len(positions)}],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "count": len(vertices),
            "type": "VEC3",
            "min": [min(axis) for axis in bounds],
            "max": [max(axis) for axis in bounds],
        }],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--instances", type=int, default=4096, help="number of triangles to render")
    parser.add_argument("--packed", action="store_true", help="bake the grid into one mesh and one draw")
    args = parser.parse_args()
    if args.instances < 1:
        parser.error("--instances must be positive")
    args.output.write_text(json.dumps(fixture(args.instances, args.packed), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
