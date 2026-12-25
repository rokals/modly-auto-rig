#!/usr/bin/env python3
"""Stands in for skintokens-cli: same command line, same output layout, with a skeleton placed by proportions."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import glb  # noqa: E402

LIMBS = {"arm": [(0.10, 0.68, 0), (0.27, 0.62, 0), (0.52, 0.53, 0), (0.74, 0.42, 0)],
         "leg": [(0.12, 0.34, 0), (0.15, 0.20, 0.05), (0.16, 0.06, -0.05), (0.19, 0.02, 0.10)]}
FINGERS = [(-0.06, -0.08, 0.20), (0.06, -0.08, 0.10), (0.10, -0.08, -0.05), (0.08, -0.08, -0.20)]


def body():
    joints = [("bone_0", -1, (0, 0.38, 0)), ("bone_1", 0, (0, 0.46, 0)), ("bone_2", 1, (0, 0.55, 0)),
              ("bone_3", 2, (0, 0.63, 0)), ("bone_4", 3, (0, 0.70, 0.05)), ("bone_5", 4, (0, 0.76, 0.05))]
    for side in (1, -1):
        for limb, start in (("arm", 3), ("leg", 0)):
            parent = start
            for x, y, z in LIMBS[limb]:
                joints.append((f"bone_{len(joints)}", parent, (side * x, y, z)))
                parent = len(joints) - 1
            if limb == "arm":
                for dx, dy, dz in FINGERS:
                    base = np.array((side * (0.74 + dx), 0.42 + dy, dz))
                    joints.append((f"bone_{len(joints)}", parent, tuple(base)))
                    joints.append((f"bone_{len(joints)}", len(joints) - 1, tuple(base + (side * dx * 0.5, -0.04, 0))))
    return joints


def main():
    command, _, source, target, *options = sys.argv[1:]
    assert command == "rig"
    Path("calls.txt").open("a").write(" ".join(options) + "\n")
    if options[options.index("--device") + 1] in os.environ.get("FAKE_FAILS", "").split(","):
        print("cannot allocate TokenRig KV cache", file=sys.stderr)
        return 1
    if os.environ.get("FAKE_REFUSES"):
        print("GLB has no indexed triangle geometry", file=sys.stderr)
        return 1
    shape = glb.geometry(*glb.read(Path(source)))
    points = shape["points"]
    low, high = points.min(axis=0), points.max(axis=0)
    joints = body()
    half = (high - low) / 2
    place = np.array([p for _, _, p in joints]) * (half[0], 2 * half[1], half[2]) + ((low + high) / 2 * (1, 0, 1) + low * (0, 1, 0))
    # Each vertex follows the closest bones.
    scores = np.zeros((len(points), len(joints)))
    for joint, (_, parent, _) in enumerate(joints):
        if parent < 0:
            continue
        a, along = place[parent], place[joint] - place[parent]
        share = np.clip((points - a) @ along / max(along @ along, 1e-12), 0, 1)
        gap = np.linalg.norm(points - a - share[:, None] * along, axis=1) + 1e-4
        scores[:, parent] = np.maximum(scores[:, parent], gap ** -6)
        if not any(other == joint for _, other, _ in joints):
            tip = np.linalg.norm(points - place[joint], axis=1) + 1e-4
            scores[:, joint] = tip ** -6
    chosen = np.argsort(-scores, axis=1)[:, :4]
    weights = np.take_along_axis(scores, chosen, axis=1)
    weights /= weights.sum(axis=1, keepdims=True)

    data = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, len(joints)]}], "nodes": []}
    build = glb.Builder(data)
    for joint, (name, parent, _) in enumerate(joints):
        node = {"name": name, "translation": (place[joint] - (place[parent] if parent >= 0 else 0)).tolist()}
        found = [child for child, (_, other, _) in enumerate(joints) if other == joint]
        data["nodes"].append({**node, "children": found} if found else node)
    data["nodes"].append({"name": "SkinnedMesh", "mesh": 0, "skin": 0})
    data["meshes"] = [{"primitives": [{"attributes": {
        "POSITION": build.add(points.astype("<f4"), "VEC3", 34962, True),
        "JOINTS_0": build.add(chosen.astype("<u2"), "VEC4", 34962),
        "WEIGHTS_0": build.add(weights.astype("<f4"), "VEC4", 34962)},
        "indices": build.add(shape["faces"].astype("<u4").reshape(-1, 1), "SCALAR", 34963)}]}]
    bind = np.repeat(np.eye(4)[None], len(joints), axis=0)
    bind[:, 3, :3] = -place
    data["skins"] = [{"joints": list(range(len(joints))), "skeleton": 0,
                      "inverseBindMatrices": build.add(bind.reshape(-1, 16).astype("<f4"), "MAT4")}]
    glb.write(Path(target), data, build.blob)
    return 0


if __name__ == "__main__":
    sys.exit(main())
