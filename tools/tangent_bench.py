"""Compare two vktest release builds on the synthetic grid or glTF Sample Assets.

Save the baseline binary before rebuilding. For example, run
python tools/tangent_bench.py target/vktest-angle.exe target/release/vktest.exe
Add --models PATH pointing to glTF-Sample-Assets/Models for the real scenes.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import tempfile


def fixture(directory, side):
    # Unique vertices force streaming beyond the vertex reuse cache.
    vertex = struct.Struct("<12f")
    count = 3 * side * side
    binary = directory / "grid.bin"
    with binary.open("wb") as out:
        for y in range(side):
            for x in range(side):
                for u, v in [(0, 0), (1, 0), (0, 1)]:
                    out.write(vertex.pack(2*(x+u)/side-1, 2*(y+v)/side-1, 0,
                                          0, 0, 1, 1, 0, 0, 1, u, v))
    length = binary.stat().st_size
    accessors = [
        dict(bufferView=0, byteOffset=offset, componentType=5126, count=count, type=kind)
        for offset, kind in [(0, "VEC3"), (12, "VEC3"), (24, "VEC4"), (40, "VEC2")]
    ]
    accessors[0].update(min=[-1, -1, 0], max=[1, 1, 0])
    attrs = dict(POSITION=0, NORMAL=1, TANGENT=2, TEXCOORD_0=3)
    png = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC"
           "AAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    model = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])],
                 nodes=[dict(mesh=0)], meshes=[dict(primitives=[dict(attributes=attrs, material=0)])],
                 materials=[dict(normalTexture=dict(index=0))], textures=[dict(source=0)],
                 images=[dict(uri=png)], buffers=[dict(uri=binary.name, byteLength=length)],
                 bufferViews=[dict(buffer=0, byteLength=length, byteStride=vertex.size)],
                 accessors=accessors)
    path = directory / "grid.gltf"
    path.write_text(json.dumps(model))
    return path


SCENES = {
    "FlightHelmet": ("0.42,0.38,0.85", "0,0.35,0"),
    "Sponza": ("9,1.7,0", "-5,3,0"),
    "ABeautifulGame": ("0.33,0.55,0.65", "0,0.04,0"),
    "DamagedHelmet": ("1,0.35,2.6", "0,0,0"),
}


def measure(exe, model, frames, camera=None):
    cmd = [exe, model, "--vsync", "off", "--no-gui", "--lock-camera", "--frame-limit", str(frames)]
    if camera:
        position, target = camera
        cmd.extend(["--window-size", "1920x1080", "--msaa", "4", "--camera-fov", "50"])
    else:
        position, target = "0,0,3", "0,0,0"
        cmd.extend(["--solid-background", "--window-size", "512x512", "--msaa", "1", "--no-hdr-composite"])
    cmd.extend(["--camera-position", position, "--camera-target", target])
    result = subprocess.run(cmd, capture_output=True, encoding="utf8", errors="replace",
                            env=dict(os.environ, RUST_LOG="warn,vkengine::frame_performance=trace"))
    log = result.stdout + result.stderr
    samples = re.findall(r"gpu_time[=: ]+([0-9.]+)(ns|µs|ms|s)", log)
    if result.returncode or len(samples) < 2:
        raise RuntimeError(log[-2500:] + "\nNeed at least two GPU samples including warmup. Increase the frame count.")
    scale = {"ns": 1e-6, "µs": 1e-3, "ms": 1, "s": 1000}
    return [float(t)*scale[unit] for t, unit in samples[1:]]


def compare(builds, model, passes, camera=None):
    times = [[], []]
    for frames, order in passes:
        for index in order:
            exe = builds[index]
            samples = measure(exe.resolve(), model, frames, camera)
            print(model.stem, exe, len(samples), "GPU samples, median ms", statistics.median(samples), flush=True)
            times[index].extend(samples)
    old, new = map(statistics.median, times)
    print(f"{model.stem} median GPU frame time {old:.4f} -> {new:.4f} ms ({new/old-1:+.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--models", type=Path, help="glTF Sample Assets Models directory")
    parser.add_argument("--frames", type=int, default=12000, help="frames per synthetic grid run")
    parser.add_argument("--side", type=int, default=900)
    args = parser.parse_args()
    builds = [args.baseline, args.candidate]
    if args.models:
        for name, camera in SCENES.items():
            model = args.models / name / "glTF" / (name + ".gltf")
            compare(builds, model, [(6000, [0, 1, 1, 0]), (15000, [1, 0, 0, 1])], camera)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            print(f"{3*args.side**2:,} vertices")
            compare(builds, fixture(Path(tmp), args.side), [(args.frames, [0, 1, 1, 0])])
