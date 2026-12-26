"""Recognises a two-legged character in a generated skeleton and names its bones.

The character looks towards +Z, Y is up, and its left is on +X.
"""
import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MIXAMO = {"pelvis": "Hips", "neck_01": "Neck", "head": "Head", "clavicle": "Shoulder", "upperarm": "Arm",
          "lowerarm": "ForeArm", "hand": "Hand", "thigh": "UpLeg", "calf": "Leg", "foot": "Foot", "ball": "ToeBase"}


def children_of(parents: list) -> list:
    found = [[] for _ in parents]
    for joint, parent in enumerate(parents):
        if parent >= 0:
            found[parent].append(joint)
    return found


def chain(children: list, joint: int) -> list:
    """From a joint down to the next fork or to the end."""
    path = [joint]
    while len(children[path[-1]]) == 1:
        path.append(children[path[-1]][0])
    return path


def recognise(parents: list, positions: np.ndarray) -> dict | None:
    """{joint: Unreal name} of a two-legged character, or None."""
    children = children_of(parents)
    roots = [joint for joint, parent in enumerate(parents) if parent < 0]
    if len(roots) != 1:
        return None
    height = np.ptp(positions[:, 1]) or 1.0
    # The hips are the first fork with two long limbs going down, one on each side.
    hips = None
    for joint in chain(children, roots[0])[::-1]:
        legs = [chain(children, child) for child in children[joint]]
        legs = [path for path in legs if positions[path, 1].min() < positions[joint, 1] - 0.15 * height and len(path) >= 3]
        if len(legs) == 2 and (positions[legs[0][0], 0] - positions[legs[1][0], 0]) != 0:
            hips = joint
            break
    if hips is None:
        return None
    trunk = [child for child in children[hips] if child not in (legs[0][0], legs[1][0])
             and positions[child, 1] >= positions[hips, 1] - 0.05 * height]
    # Up the trunk to the first joint with an arm on each side.
    names, spine, joint = {hips: "pelvis"}, [], None
    if not trunk:
        return None
    joint = max(trunk, key=lambda child: positions[child, 1])

    def reach(start):
        path = chain(children, start)
        return positions[path[-1], 0] - positions[hips, 0]

    while True:
        spine.append(joint)
        sides = [child for child in children[joint] if len(chain(children, child)) >= 3]
        left = [child for child in sides if reach(child) > 0.1 * height]
        right = [child for child in sides if reach(child) < -0.1 * height]
        if left and right:
            break
        up = [child for child in children[joint] if positions[child, 1] > positions[joint, 1]]
        if not up or len(spine) > 8:
            return None
        joint = max(up, key=lambda child: positions[child, 1])
    arms = (max(left, key=reach), min(right, key=reach))
    names.update({joint: f"spine_{number:02d}" for number, joint in enumerate(spine, 1)})
    rest = [child for child in children[joint] if child not in arms and positions[child, 1] > positions[joint, 1]]
    if rest:
        neck = chain(children, max(rest, key=lambda child: positions[child, 1]))
        names[neck[0]] = "neck_01" if len(neck) > 1 else "head"
        if len(neck) > 1:
            names[neck[1]] = "head"
    for side, start in zip("lr", arms):
        path = chain(children, start)
        labels = ("clavicle", "upperarm", "lowerarm", "hand") if len(path) >= 4 else ("upperarm", "lowerarm", "hand")
        names.update({joint: f"{label}_{side}" for joint, label in zip(path, labels)})
        hand = path[len(labels) - 1]
        names.update(name_fingers(children, positions, hand, side))
    legs.sort(key=lambda path: -positions[path[0], 0])
    for side, path in zip("lr", legs):
        names.update({joint: f"{label}_{side}" for joint, label in zip(path, ("thigh", "calf", "foot", "ball"))})
    return names


def name_fingers(children: list, positions: np.ndarray, hand: int, side: str) -> dict:
    fingers = [chain(children, child) for child in children[hand]]
    if not 2 <= len(fingers) <= 5:
        return {}
    bases = np.array([positions[path[0]] for path in fingers])
    gaps = np.linalg.norm(bases[:, None] - bases[None], axis=2)
    thumb = int(gaps.sum(axis=1).argmax())
    order = sorted(range(len(fingers)), key=lambda number: gaps[thumb, number])
    # Four fingers: thumb, index, middle and pinky. Two: a mitten, which closes with the middle finger.
    labels = ("thumb", "middle") if len(fingers) == 2 else FINGERS if len(fingers) == 5 else (*FINGERS[:len(fingers) - 1], "pinky")
    return {joint: f"{labels[rank]}_{number:02d}_{side}" for rank, finger in enumerate(order)
            for number, joint in enumerate(fingers[finger][:3], 1)}


def to_mixamo(name: str) -> str:
    base, _, side = name.rpartition("_")
    if side in ("l", "r"):
        where = "Left" if side == "l" else "Right"
        if base in MIXAMO:
            return f"mixamorig:{where}{MIXAMO[base]}"
        finger, _, number = base.partition("_")
        return f"mixamorig:{where}Hand{finger.capitalize()}{int(number)}"
    if name.startswith("spine_"):
        number = int(name[6:]) - 1
        return f"mixamorig:Spine{number or ''}"
    return f"mixamorig:{MIXAMO[name]}"


def rename(skin: dict, style: str) -> tuple:
    """(skin with final names, {role: joint}). Roles are the Unreal names, empty when nothing was recognised."""
    found = recognise(skin["parents"], skin["positions"])
    if not found:
        return skin, {}
    roles = {name: joint for joint, name in found.items()}
    if style == "raw":
        return skin, roles
    names = list(skin["names"])
    extra = 0
    for joint in range(len(names)):
        if joint in found:
            names[joint] = found[joint] if style == "unreal" else to_mixamo(found[joint])
        else:
            extra += 1
            names[joint] = f"extra_{extra:02d}"
    return {**skin, "names": names}, roles


def sort_parents_first(skin: dict) -> dict:
    parents, order = skin["parents"], []
    children = children_of(parents)
    stack = [joint for joint, parent in enumerate(parents) if parent < 0]
    while stack:
        joint = stack.pop(0)
        order.append(joint)
        stack = children[joint] + stack
    if len(order) != len(parents):
        raise ValueError("The generated skeleton has a loop: try another number in Try.")
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    return {**skin, "names": [skin["names"][joint] for joint in order], "positions": skin["positions"][order],
            "parents": [int(rank[parents[joint]]) if parents[joint] >= 0 else -1 for joint in order],
            "joints": rank[skin["joints"]]}


def add_root(skin: dict, points: np.ndarray) -> dict:
    """Unreal expects a root bone on the ground, above the hips."""
    low, high = points.min(axis=0), points.max(axis=0)
    ground = np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
    return {**skin, "names": ["root", *skin["names"]], "positions": np.vstack([ground, skin["positions"]]),
            "parents": [-1, *(parent + 1 for parent in skin["parents"])], "joints": skin["joints"] + 1}
