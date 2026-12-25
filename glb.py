"""Reads a GLB, and adds a skeleton to it without touching its materials and textures."""
import json
import struct
from pathlib import Path

import numpy as np

TYPES = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read(path: Path):
    raw = Path(path).read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError("Auto Rig needs a GLB mesh.")
    length = struct.unpack("<I", raw[12:16])[0]
    data, blob = json.loads(raw[20:20 + length]), b""
    if len(raw) > 28 + length:
        blob = raw[28 + length:28 + length + struct.unpack("<I", raw[20 + length:24 + length])[0]]
    return data, blob


def write(path: Path, data: dict, blob: bytes):
    blob = bytes(blob) + b"\0" * (-len(blob) % 4)
    data["buffers"] = [{"byteLength": len(blob)}]
    header = json.dumps(data, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(blob), len(header), 0x4E4F534A))
        handle.write(header)
        handle.write(struct.pack("<II", len(blob), 0x004E4942))
        handle.write(blob)


def accessor(data: dict, blob: bytes, index: int) -> np.ndarray:
    entry = data["accessors"][index]
    kind, width = np.dtype(TYPES[entry["componentType"]]), WIDTHS[entry["type"]]
    view = data["bufferViews"][entry["bufferView"]]
    start, stride = view.get("byteOffset", 0) + entry.get("byteOffset", 0), view.get("byteStride") or kind.itemsize * width
    rows = np.lib.stride_tricks.as_strided(np.frombuffer(blob, np.uint8)[start:], (entry["count"], kind.itemsize * width),
                                           (stride, 1))
    values = np.ascontiguousarray(rows).view(kind).reshape(entry["count"], width)
    if entry.get("normalized"):
        values = np.maximum(values / np.iinfo(kind).max, -1).astype(np.float32)
    return values


def node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                               [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                               [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) \
        * np.array(node.get("scale", (1, 1, 1)))
    matrix[:3, 3] = node.get("translation", (0, 0, 0))
    return matrix


def mesh_node(data: dict):
    """(index, world matrix) of the only node with a mesh."""
    nodes, found = data.get("nodes", []), []

    def visit(index, parent):
        world = parent @ node_matrix(nodes[index])
        if "mesh" in nodes[index]:
            found.append((index, world))
        for child in nodes[index].get("children", []):
            visit(child, world)

    for root in data["scenes"][data.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4))
    if len(found) != 1:
        raise ValueError(f"This file holds {len(found)} objects: Auto Rig needs a single one.")
    return found[0]


def geometry(data: dict, blob: bytes) -> dict:
    """World positions and faces of every primitive, one after the other, with UVs and the base colour for the preview."""
    index, world = mesh_node(data)
    points, faces, uvs, sizes = [], [], [], []
    for part in data["meshes"][data["nodes"][index]["mesh"]]["primitives"]:
        local = accessor(data, blob, part["attributes"]["POSITION"]).astype(float)
        order = accessor(data, blob, part["indices"]).ravel() if "indices" in part else np.arange(len(local))
        uv = part["attributes"].get("TEXCOORD_0")
        faces.append(order.astype(np.int64).reshape(-1, 3) + sum(sizes))
        points.append(local @ world[:3, :3].T + world[:3, 3])
        uvs.append(accessor(data, blob, uv).astype(float) if uv is not None else np.zeros((len(local), 2)))
        sizes.append(len(local))
    return {"points": np.concatenate(points), "faces": np.concatenate(faces), "uv": np.concatenate(uvs), "sizes": sizes,
            "node": index, "world": world}


def base_image(data: dict, blob: bytes):
    """Bytes of the base colour image, or None."""
    try:
        texture = data["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        view = data["bufferViews"][data["images"][data["textures"][texture]["source"]]["bufferView"]]
    except (KeyError, IndexError):
        return None
    start = view.get("byteOffset", 0)
    return blob[start:start + view["byteLength"]]


class Builder:
    def __init__(self, data: dict, blob: bytes = b""):
        self.data, self.blob = data, bytearray(blob)
        for key in ("accessors", "bufferViews", "nodes"):
            data.setdefault(key, [])

    def add(self, array: np.ndarray, kind: str, target=None, bounds=False) -> int:
        while len(self.blob) % 4:
            self.blob.append(0)
        view = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": array.nbytes}
        self.data["bufferViews"].append({**view, "target": target} if target else view)
        self.blob.extend(np.ascontiguousarray(array).tobytes())
        component = next(code for code, name in TYPES.items() if np.dtype(name) == array.dtype)
        entry = {"bufferView": len(self.data["bufferViews"]) - 1, "componentType": component, "count": len(array),
                 "type": kind}
        if bounds:
            entry |= {"min": array.min(axis=0).tolist(), "max": array.max(axis=0).tolist()}
        self.data["accessors"].append(entry)
        return len(self.data["accessors"]) - 1


def write_plain(path: Path, points: np.ndarray, faces: np.ndarray):
    data = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}]}
    builder = Builder(data)
    data["meshes"] = [{"primitives": [{
        "attributes": {"POSITION": builder.add(points.astype("<f4"), "VEC3", 34962, True)},
        "indices": builder.add(faces.astype("<u4").reshape(-1, 1), "SCALAR", 34963)}]}]
    write(path, data, builder.blob)


def read_skin(path: Path) -> dict:
    """Skeleton and weights written by the engine. Its joints only have translations."""
    data, blob = read(path)
    skin, nodes = data["skins"][0], data["nodes"]
    joints = skin["joints"]
    parents = {child: index for index, node in enumerate(nodes) for child in node.get("children", [])}
    position = {joint: np.array(nodes[joint].get("translation", (0, 0, 0)), float) for joint in range(len(nodes))}

    def world(joint):
        return position[joint] + (world(parents[joint]) if joint in parents else 0)

    part = data["meshes"][0]["primitives"][0]["attributes"]
    rank = {joint: number for number, joint in enumerate(joints)}
    return {"names": [nodes[joint].get("name", f"joint_{number}") for number, joint in enumerate(joints)],
            "parents": [rank.get(parents.get(joint), -1) for joint in joints],
            "positions": np.array([world(joint) for joint in joints]),
            "joints": accessor(data, blob, part["JOINTS_0"]).astype(np.int64),
            "weights": accessor(data, blob, part["WEIGHTS_0"]).astype(float)}


def add_skin(data: dict, blob: bytes, shape: dict, skin: dict, path: Path):
    """The parents come before their children in skin."""
    builder = Builder(data, blob)
    nodes, first = data["nodes"], len(data["nodes"])
    for name, parent, position in zip(skin["names"], skin["parents"], skin["positions"]):
        local = position - (skin["positions"][parent] if parent >= 0 else 0)
        nodes.append({"name": name, "translation": local.tolist()})
        if parent >= 0:
            nodes[first + parent].setdefault("children", []).append(len(nodes) - 1)
    # The matrix of the mesh node is ignored on a skinned mesh, so it goes into the bind matrices.
    bind = np.repeat(shape["world"][None], len(skin["names"]), axis=0)
    bind[:, :3, 3] -= skin["positions"]
    data["skins"] = [{"name": "Skeleton", "joints": list(range(first, len(nodes))), "skeleton": first,
                      "inverseBindMatrices": builder.add(bind.transpose(0, 2, 1).reshape(-1, 16).astype("<f4"), "MAT4")}]
    for node in nodes[:first]:
        node.pop("skin", None)
    data.pop("animations", None)
    nodes[shape["node"]]["skin"] = 0
    # Roots first: viewers complain when a skinned mesh sits under a moving node.
    data["scenes"][data.get("scene", 0)]["nodes"].append(first)
    start = 0
    for part, size in zip(data["meshes"][nodes[shape["node"]]["mesh"]]["primitives"], shape["sizes"]):
        part["attributes"]["JOINTS_0"] = builder.add(skin["joints"][start:start + size].astype("<u2"), "VEC4", 34962)
        part["attributes"]["WEIGHTS_0"] = builder.add(skin["weights"][start:start + size].astype("<f4"), "VEC4", 34962)
        start += size
    write(path, data, builder.blob)
