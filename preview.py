"""Picture of the rigged model in a few poses, to judge the skeleton at a glance."""
import io

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from trimesh.ray.ray_pyembree import RayMeshIntersector

SIZE = 640
# Degrees around the axes of the scene, for a character that looks towards +Z.
POSES = {
    "Bones": {},
    "Arms up": {"upperarm_l": (0, 0, 65), "upperarm_r": (0, 0, -65), "head": (-15, 0, 0)},
    "Walk": {"thigh_l": (-40, 0, 0), "calf_l": (15, 0, 0), "thigh_r": (25, 0, 0), "calf_r": (45, 0, 0),
             "upperarm_l": (35, 0, 0), "upperarm_r": (-35, 0, 0), "lowerarm_l": (0, -45, 0), "lowerarm_r": (0, 45, 0)},
    "Crouch": {"thigh_l": (-75, 0, 0), "calf_l": (85, 0, 0), "thigh_r": (-75, 0, 0), "calf_r": (85, 0, 0),
               "spine_01": (25, 0, 0), "head": (0, 45, 0), "lowerarm_l": (0, -60, 0), "lowerarm_r": (0, 60, 0)}}


def rotation(angles) -> np.ndarray:
    return trimesh.transformations.euler_matrix(*np.radians(angles))[:3, :3]


def cross(first, second):
    return first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]


def pose(points: np.ndarray, skin: dict, turns: dict):
    """(deformed points, joint positions). turns: {joint: rotation matrix}. Parents come first."""
    count = len(skin["parents"])
    spin, place = np.empty((count, 3, 3)), np.empty((count, 3))
    for joint, parent in enumerate(skin["parents"]):
        rest = skin["positions"][joint]
        turn = turns.get(joint, np.eye(3))
        if parent < 0:
            spin[joint], place[joint] = turn, rest
        else:
            spin[joint] = spin[parent] @ turn
            place[joint] = place[parent] + spin[parent] @ (rest - skin["positions"][parent])
    result = np.zeros_like(points)
    for column in range(skin["joints"].shape[1]):
        joints = skin["joints"][:, column]
        moved = np.einsum("nij,nj->ni", spin[joints], points - skin["positions"][joints]) + place[joints]
        result += moved * skin["weights"][:, column, None]
    return result, place


def render(points, faces, uv, texture, joints=None, parents=None) -> Image.Image:
    # Three-quarter front view.
    view = rotation((0, -25, 0)) if joints is None else np.eye(3)
    points = points @ view.T
    low, high = points.min(axis=0), points.max(axis=0)
    span, centre = max(high[0] - low[0], high[1] - low[1]) * 1.1, (low + high) / 2
    mesh = trimesh.Trimesh(points, faces, process=False)
    step = (np.arange(SIZE) + 0.5) / SIZE - 0.5
    across, down = np.meshgrid(step * span + centre[0], -step * span + centre[1])
    origins = np.column_stack([across.ravel(), down.ravel(), np.full(SIZE * SIZE, high[2] + span)])
    ray = np.tile([0.0, 0.0, -1.0], (len(origins), 1))
    triangle = RayMeshIntersector(mesh).intersects_first(origins, ray)
    hit = np.flatnonzero(triangle >= 0)
    triangle = triangle[hit]
    corners, flat = mesh.triangles[triangle], origins[hit][:, :2]
    a, b, c = (corners[:, number, :2] for number in range(3))
    area = cross(b - a, c - a)
    area[area == 0] = 1e-12
    second, third = cross(flat - a, c - a) / area, cross(b - a, flat - a) / area
    share = np.column_stack([1 - second - third, second, third])
    # Shared positions, or the shading shows the UV seams.
    _, first, index = np.unique(points.astype(np.float32), axis=0, return_index=True, return_inverse=True)
    smooth = trimesh.Trimesh(points[first], index.ravel()[faces], process=False).vertex_normals[index.ravel()]
    normal = np.einsum("nk,nkj->nj", share, smooth[faces[triangle]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    light = 0.4 + 0.6 * np.clip(normal @ (np.array([0.4, 0.6, 0.7]) / np.linalg.norm([0.4, 0.6, 0.7])), 0, 1)
    colour = np.full((len(hit), 3), 190.0)
    if texture is not None:
        where = np.einsum("nk,nkj->nj", share, uv[faces[triangle]]) % 1
        height, width = texture.shape[:2]
        colour = texture[(where[:, 1] * (height - 1)).astype(int), (where[:, 0] * (width - 1)).astype(int)].astype(float)
    pixels = np.full((SIZE * SIZE, 3), (228, 230, 235), np.uint8)
    pixels[hit] = np.clip(colour * light[:, None], 0, 255)
    image = Image.fromarray(pixels.reshape(SIZE, SIZE, 3))
    if joints is not None:
        image = Image.blend(image, Image.new("RGB", image.size, (255, 255, 255)), 0.45)
        draw = ImageDraw.Draw(image)
        spots = np.column_stack([(joints[:, 0] - centre[0]) / span + 0.5, 0.5 - (joints[:, 1] - centre[1]) / span]) * SIZE
        for joint, parent in enumerate(parents):
            if parent >= 0:
                draw.line([*spots[parent], *spots[joint]], fill=(20, 90, 200), width=3)
        for x, y in spots:
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(230, 60, 30))
    return image


def sheet(points, faces, uv, image: bytes | None, skin: dict, roles: dict) -> Image.Image:
    texture = np.asarray(Image.open(io.BytesIO(image)).convert("RGB")) if image else None
    poses = {title: {roles[name]: rotation(angles) for name, angles in turns.items() if name in roles}
             for title, turns in POSES.items()}
    if not roles:
        # Unknown creature: every bone bends a little, one way then the other.
        bend = {joint: rotation((8, 0, 8)) for joint, parent in enumerate(skin["parents"]) if parent >= 0}
        poses = {"Bones": {}, "Bend": bend, "Bend back": {joint: turn.T for joint, turn in bend.items()}}
    result = Image.new("RGB", (SIZE * len(poses), SIZE))
    for number, (title, turns) in enumerate(poses.items()):
        moved, joints = pose(points, skin, turns)
        bones = (joints, skin["parents"]) if title == "Bones" else ()
        tile = render(moved, faces, uv, texture, *bones)
        ImageDraw.Draw(tile).text((14, 12), title, fill=(30, 30, 40), font_size=24)
        result.paste(tile, (SIZE * number, 0))
    return result
