import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import engine  # noqa: E402
import glb  # noqa: E402
import preview  # noqa: E402
import setup  # noqa: E402
import skeleton  # noqa: E402

linux = pytest.mark.skipif(sys.platform == "win32", reason="the fake engine is a script")


@pytest.fixture
def source(tmp_path):
    """A textured body with its arms out, whose vertices are split along the UV seams, under a moved node."""
    boxes = [((0.3, 0.5, 0.2), (0, 0.6, 0)), ((0.2, 0.2, 0.2), (0, 0.95, 0)), ((1.0, 0.1, 0.1), (0, 0.75, 0)),
             ((0.1, 0.4, 0.1), (0.1, 0.2, 0)), ((0.1, 0.4, 0.1), (-0.1, 0.2, 0))]
    body = trimesh.util.concatenate([trimesh.creation.box(size, trimesh.transformations.translation_matrix(at))
                                     .subdivide().subdivide() for size, at in boxes])
    body.unmerge_vertices()
    uv = np.random.default_rng(0).random((len(body.vertices), 2))
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), (200, 40, 30)))
    body.visual = trimesh.visual.TextureVisuals(uv, material=material)
    scene = trimesh.Scene()
    scene.add_geometry(body, transform=trimesh.transformations.translation_matrix((3, 1, 2)))
    path = tmp_path / "in.glb"
    scene.export(path)
    return path


def run(source, workspace, fails="", refuses="", **params):
    models = workspace / "models"
    models.mkdir(exist_ok=True)
    for name in engine.MODEL_FILES:
        (models / name).write_bytes(b"GGUF")
    line = json.dumps({"input": {"filePath": str(source)}, "params": params, "workspaceDir": str(workspace)})
    result = subprocess.run([sys.executable, str(ROOT / "processor.py")], input=line + "\n", capture_output=True, text=True,
                            env={**os.environ, "SKINTOKENS_CLI": str(ROOT / "tests" / "fake_engine.py"),
                                 "SKINTOKENS_MODELS": str(models), "FAKE_FAILS": fails, "FAKE_REFUSES": refuses,
                                 "PYTHONDONTWRITEBYTECODE": "1"})
    return [json.loads(text) for text in result.stdout.splitlines()]


@linux
@pytest.mark.parametrize("turn", [0, 180])
def test_rig(source, tmp_path, turn):
    messages = run(source, tmp_path, turn=str(turn), seed=4)
    assert messages[-1]["type"] == "done", messages[-1]
    before, after = glb.read(source), glb.read(Path(messages[-1]["result"]["filePath"]))
    data, blob = after
    shape = glb.geometry(*after)
    assert np.allclose(shape["points"], glb.geometry(*before)["points"])
    assert Image.open(io.BytesIO(glb.base_image(*after))).getpixel((0, 0)) == (200, 40, 30)
    names = [data["nodes"][joint]["name"] for joint in data["skins"][0]["joints"]]
    assert names[0] == "root" and {"pelvis", "head", "hand_l", "foot_r", "thumb_01_l", "pinky_02_r"} <= set(names)

    # The bones sit in the body, whatever the turn, and the bind pose leaves the mesh in place.
    found = glb.read_skin(Path(messages[-1]["result"]["filePath"]))
    low, high = shape["points"].min(axis=0) - 0.05, shape["points"].max(axis=0) + 0.05
    assert ((found["positions"] > low) & (found["positions"] < high)).all()
    left = found["positions"][names.index("hand_l")][0] - found["positions"][0][0]
    assert left > 0 if turn == 0 else left < 0
    bind = glb.accessor(data, blob, data["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    world = np.repeat(np.eye(4)[None], len(names), axis=0)
    world[:, :3, 3] = found["positions"]
    assert np.allclose(world @ bind, shape["world"], atol=1e-5)
    attributes = data["meshes"][0]["primitives"][0]["attributes"]
    weights = glb.accessor(data, blob, attributes["WEIGHTS_0"])
    assert np.allclose(weights.sum(axis=1), 1, atol=1e-5)

    # Both sides of a seam move together.
    _, index = np.unique(shape["points"].astype(np.float32), axis=0, return_inverse=True)
    first = np.unique(index.ravel(), return_index=True)[1]
    assert np.array_equal(weights, weights[first][index.ravel()])
    assert list((tmp_path / "Previews").glob("*.png"))


@linux
def test_falls_back_to_ram(source, tmp_path):
    messages = run(source, tmp_path, fails="vulkan")
    assert messages[-1]["type"] == "done"
    assert any("in RAM" in message.get("message", "") for message in messages)
    assert run(source, tmp_path, fails="vulkan", device="vulkan")[-1]["type"] == "error"


@linux
def test_refused_mesh_is_not_tried_again(source, tmp_path):
    messages = run(source, tmp_path, refuses="1")
    assert messages[-1]["type"] == "error" and "no indexed triangle" in messages[-1]["message"]
    assert sum("Rigging on" in message.get("message", "") for message in messages) == 1


def test_plan():
    assert engine.plan("cpu", 10, None) == [("cpu", 10)]
    assert engine.plan("auto", 10, 20) == [("vulkan", 10), ("vulkan", 5), ("cpu", 10)]
    assert engine.plan("auto", 10, 7) == [("vulkan", 7), ("vulkan", 3), ("cpu", 10)]
    assert engine.plan("auto", 10, 1) == [("cpu", 10)]
    assert engine.plan("vulkan", 10, 1) == [("vulkan", 1)]


def test_names():
    sys.path.insert(0, str(ROOT / "tests"))
    from fake_engine import body

    joints = body()
    skin = {"names": [name for name, _, _ in joints], "parents": [parent for _, parent, _ in joints],
            "positions": np.array([place for _, _, place in joints], float), "joints": np.zeros((1, 4), int),
            "weights": np.array([[1.0, 0, 0, 0]])}
    names = skeleton.rename(skin, "mixamo")[0]["names"]
    assert len(set(names)) == len(names)
    assert {"mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:LeftForeArm", "mixamorig:RightToeBase",
            "mixamorig:LeftHandThumb1"} <= set(names)
    # A chain of bones, such as a snake, is not a character.
    snake = {**skin, "names": ["a", "b", "c"], "parents": [-1, 0, 1], "positions": np.eye(3)}
    assert skeleton.rename(snake, "unreal") == (snake, {})


def test_mitten():
    children = [[1, 2], [], []]
    positions = np.array([[0, 0, 0], [0.1, 0, 0.3], [0.5, 0, 0]], float)
    named = skeleton.name_fingers(children, positions, 0, "l")
    assert sorted(named.values()) == ["middle_01_l", "thumb_01_l"]


def test_pose_turns_around_the_joint():
    skin = {"parents": [-1, 0], "positions": np.array([[0, 0, 0], [1.0, 0, 0]]), "joints": np.array([[1, 0, 0, 0]]),
            "weights": np.array([[1.0, 0, 0, 0]])}
    moved, _ = preview.pose(np.array([[2.0, 0, 0]]), skin, {1: preview.rotation((0, 0, 90))})
    assert np.allclose(moved, [[1, 1, 0]])


def test_download_goes_on_where_it_stopped(tmp_path):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    content, asked = bytes(range(256)) * 40, []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.headers.get("Range"))
            start = int(asked[-1][6:-1]) if asked[-1] else 0
            self.send_response(206 if asked[-1] else 200)
            self.send_header("Content-Length", str(len(content) - start))
            self.end_headers()
            self.wfile.write(content[start:])

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    (tmp_path / "model.part").write_bytes(content[:1000])
    setup.fetch(f"http://127.0.0.1:{server.server_port}/model", tmp_path / "model")
    server.shutdown()
    assert (tmp_path / "model").read_bytes() == content and asked == ["bytes=1000-"]


def test_missing_mesh(tmp_path):
    assert run(tmp_path / "none.glb", tmp_path)[-1]["type"] == "error"
