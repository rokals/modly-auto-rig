"""Auto Rig: a Modly process node.

Protocol: one JSON line on stdin { input, params, workspaceDir }, JSON lines on stdout
{ type: progress | log | done | error }.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import engine
import glb
import skeleton


def emit(message: dict):
    print(json.dumps(message), flush=True)


def log(text: str):
    emit({"type": "log", "message": text})


def progress(percent: float, label: str):
    emit({"type": "progress", "percent": round(percent), "label": label})


def turned(points: np.ndarray, degrees: int) -> np.ndarray:
    angle = np.radians(degrees)
    matrix = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    return points @ matrix.T


def make_skin(points: np.ndarray, faces: np.ndarray, params: dict) -> dict:
    """Skeleton and weights for these points, which look towards +Z."""
    # One vertex per position: the two sides of a UV seam must get the same weights, or the skin tears.
    _, first, index = np.unique(points.astype(np.float32), axis=0, return_index=True, return_inverse=True)
    index = index.ravel()
    welded = index[faces]
    welded = welded[(welded[:, 0] != welded[:, 1]) & (welded[:, 1] != welded[:, 2]) & (welded[:, 0] != welded[:, 2])]
    last = [0]

    def tick(seconds):
        percent = round(10 + 70 * (1 - 0.5 ** (seconds / 90)))  # the engine does not say how far it is
        if percent != last[0]:
            last[0] = percent
            progress(percent, "Rigging…")

    with tempfile.TemporaryDirectory(prefix="autorig") as folder:
        glb.write_plain(Path(folder) / "in.glb", points[first], welded)
        output = engine.rig(Path(folder), int(params.get("seed", 0)), params.get("device", "auto"),
                            int(params.get("beams", 10)), params.get("clean", "no") == "yes", log, tick)
        skin = glb.read_skin(output)
    if len(skin["joints"]) != len(first):
        raise RuntimeError("The rigging engine returned another mesh.")
    return skeleton.sort_parents_first({**skin, "joints": skin["joints"][index], "weights": skin["weights"][index]})


def run(data: dict):
    source = (data.get("input") or {}).get("filePath")
    if not source or not Path(source).is_file():
        raise FileNotFoundError(f"Connect a mesh to this node (file not found: {source})")
    params, stamp = data.get("params") or {}, int(time.time() * 1000)
    workspace = Path(data.get("workspaceDir") or os.environ["WORKSPACE_DIR"])
    progress(3, "Loading mesh…")
    content, blob = glb.read(Path(source))
    shape = glb.geometry(content, blob)
    if len(shape["faces"]) > 300_000:
        log(f"{len(shape['faces'])} triangles is a lot for a rig: place Clean Decimate before")
    turn, style = int(params.get("turn", 180)), params.get("names", "unreal")
    points = turned(shape["points"], turn)
    skin = make_skin(points, shape["faces"], params)
    skin, roles = skeleton.rename(skin, style)
    if roles:
        log(f"Two-legged character recognised: {len(roles)} named bones out of {len(skin['names'])}")
        if style == "unreal":
            skin = skeleton.add_root(skin, points)
            roles = {name: joint + 1 for name, joint in roles.items()}
    else:
        log(f"{len(skin['names'])} bones, kept with their generated names: this is not a usual two-legged skeleton. "
            "If it should be one, check Turn, then change Try.")

    progress(85, "Drawing the poses…")
    try:
        from preview import sheet

        folder = workspace / "Previews"
        folder.mkdir(parents=True, exist_ok=True)
        picture = folder / f"auto-rig-{stamp}.png"
        sheet(points, shape["faces"], shape["uv"], glb.base_image(content, blob), skin, roles).save(picture)
        log(f"Look at the poses before going on: {picture}")
    except Exception as error:  # the rig is worth keeping without its picture
        log(f"No picture of the poses: {error}")

    progress(95, "Saving…")
    folder = workspace / "Workflows"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"auto-rig-{stamp}.glb"
    glb.add_skin(content, blob, shape, {**skin, "positions": turned(skin["positions"], -turn)}, output)
    progress(100, "Done")
    emit({"type": "done", "result": {"filePath": str(output)}})


def main():
    try:
        run(json.loads(sys.stdin.readline()))
    except Exception as error:
        emit({"type": "error", "message": str(error)})


if __name__ == "__main__":
    main()
