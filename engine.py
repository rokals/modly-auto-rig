"""Runs skintokens-cli (https://github.com/localai-org/skin-tokens.cpp), on the graphics card or on the CPU."""
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

WINDOWS = sys.platform == "win32"
FOLDER = Path(__file__).resolve().parent
MODEL_FILES = ("mesh-encoder.gguf", "tokenrig.gguf", "skin-vae.gguf")
BEAM_GB = 0.6
BASE_GB = 2.5  # weights and working memory
NO_WINDOW = {"creationflags": 0x08000000} if WINDOWS else {}
MEMORY_ERROR = re.compile(r"alloc|memory|vulkan|vk::|device|backend|ggml", re.I)


def executable() -> Path:
    """SKINTOKENS_CLI points to another build of the engine, on Linux for instance."""
    return Path(os.environ.get("SKINTOKENS_CLI") or FOLDER / "engine" / ("skintokens-cli.exe" if WINDOWS else "skintokens-cli"))


def models_dir() -> Path:
    """Next to Modly's shared pip cache, so that updating the extension does not download the weights again."""
    if os.environ.get("SKINTOKENS_MODELS"):
        return Path(os.environ["SKINTOKENS_MODELS"])
    stamp = FOLDER / "engine" / "models.txt"
    return Path(stamp.read_text(encoding="utf-8").strip()) if stamp.is_file() else FOLDER / "models"


def free_vram() -> float | None:
    """GB free on the first NVIDIA card, None when unknown."""
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10, check=True, **NO_WINDOW).stdout
        return float(text.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def plan(device: str, beams: int, free: float | None) -> list:
    """(device, beams) to try in turn. The CPU, which works in RAM, always has the last word in automatic mode."""
    if device == "cpu":
        return [("cpu", beams)]
    fit = beams if free is None else min(beams, int((free - BASE_GB) / BEAM_GB))
    steps = []
    if fit >= 3 or device == "vulkan":
        fit = max(fit, 1)
        steps = [("vulkan", fit)]
        if fit > 3:
            steps.append(("vulkan", max(2, fit // 2)))
    return steps + ([("cpu", beams)] if device == "auto" else [])


def run_once(command: list, folder: Path, tick) -> tuple:
    """(exit code, last lines). Runs in folder, with short file names: the engine does not like accents in paths."""
    process = subprocess.Popen([str(part) for part in command], cwd=folder, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **NO_WINDOW)
    lines = deque(maxlen=30)

    def read():
        for line in process.stdout:
            text = line.decode("utf-8", "replace").strip()
            if text:
                lines.append(text)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    started = time.monotonic()
    try:
        while process.poll() is None:
            tick(time.monotonic() - started)
            time.sleep(0.5)
    finally:
        if process.poll() is None:
            process.kill()
    reader.join(5)
    return process.returncode, list(lines)


def rig(folder: Path, seed: int, device: str, beams: int, clean: bool, log, tick) -> Path:
    """Rigs folder/in.glb into folder/out.glb."""
    cli, models = executable(), models_dir()
    if not cli.is_file():
        raise FileNotFoundError("The rigging engine is missing: use Repair on the Auto Rig extension.")
    if not all((models / name).is_file() for name in MODEL_FILES):
        raise FileNotFoundError("The SkinTokens model is missing: use Repair on the Auto Rig extension.")
    free = None if device == "cpu" else free_vram()
    if free is not None:
        log(f"{free:.1f} GB free on the graphics card")
    steps = plan(device, beams, free)
    if steps[0][0] == "cpu" and device == "auto":
        log("Not enough room on the graphics card: using the CPU and RAM. Click Free memory in Modly to use the card.")
    output, message = folder / "out.glb", ""
    for number, (target, width) in enumerate(steps):
        log(f"Rigging on the {'graphics card' if target == 'vulkan' else 'CPU, in RAM'}, search width {width}")
        command = [cli, "rig", models, "in.glb", "out.glb", "--device", target, "--beams", width, "--seed", seed]
        code, lines = run_once(command + (["--postprocess"] if clean else []), folder, tick)
        if code == 0 and output.is_file():
            return output
        message = lines[-1] if lines else f"code {code}"
        # A clean refusal of the mesh would fail the same way everywhere.
        if code == 1 and not MEMORY_ERROR.search(message):
            break
        if number + 1 < len(steps):
            log(f"That did not work ({message}): trying again with less graphics memory")
    raise RuntimeError(f"The rigging engine failed: {message}")
