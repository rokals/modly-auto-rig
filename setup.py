"""Auto Rig setup, run by Modly at install time and by Repair:

    python setup.py '{"python_exe": "...", "ext_dir": "..."}'

Creates venv/, then downloads the engine (built by .github/workflows/engine.yml) and the SkinTokens model (1.25 GB).
Safe to run again: what is already there is kept, and a cut download goes on where it stopped.
"""
import json
import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ENGINE_TAG = "engine-1"
ENGINE_URL = f"https://github.com/rokals/modly-auto-rig/releases/download/{ENGINE_TAG}/skintokens-windows-x64.zip"
MODEL_URL = "https://huggingface.co/LocalAI-io/SkinTokens-GGUF/resolve/main/F16/{}"
MODEL_FILES = ("mesh-encoder.gguf", "tokenrig.gguf", "skin-vae.gguf")
WINDOWS = platform.system() == "Windows"


def step(text):
    print(f"[auto-rig setup] {text}", flush=True)


def fetch(url: str, target: Path):
    """Downloads url to target, through target.part."""
    part, tries = target.with_name(target.name + ".part"), 0
    while True:
        done = part.stat().st_size if part.is_file() else 0
        request = urllib.request.Request(url, headers={"User-Agent": "modly-auto-rig",
                                                       **({"Range": f"bytes={done}-"} if done else {})})
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                if done and reply.status != 206:
                    done = 0
                total, shown = done + int(reply.headers.get("Content-Length") or 0), time.monotonic()
                with open(part, "ab" if done else "wb") as handle:
                    while block := reply.read(1 << 20):
                        handle.write(block)
                        done += len(block)
                        if time.monotonic() - shown > 5:
                            shown = time.monotonic()
                            step(f"{target.name}: {done / 1e6:.0f} of {total / 1e6:.0f} MB")
            if total and done < total:
                raise ConnectionError("the download was cut")
            part.replace(target)
            return
        except urllib.error.HTTPError as error:
            if error.code == 416:  # the part is already complete, or belongs to another version
                part.unlink()
            elif error.code in (401, 403, 404):
                raise SystemExit(f"Cannot download {url}: error {error.code}")
            reason = error
        except OSError as error:
            reason = error
        tries += 1
        if tries > 5:
            raise SystemExit(f"Cannot download {url}: {reason}")
        step(f"{reason}, trying again")
        time.sleep(2 * tries)


def install_env(ext_dir: Path, info: dict):
    python = ext_dir / "venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")
    if not python.is_file():
        subprocess.run([info.get("python_exe") or sys.executable, "-m", "venv", str(ext_dir / "venv")], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "numpy", "scipy", "trimesh", "pillow>=10.1", "embreex"], check=True)
    subprocess.run([str(python), "-c", "import embreex.mesh_construction, trimesh, scipy, PIL"], check=True)


def install_engine(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    if not WINDOWS:
        step("no ready-made engine for this system: build skin-tokens.cpp and set SKINTOKENS_CLI to its skintokens-cli")
        return
    stamp = folder / "version.txt"
    if stamp.is_file() and stamp.read_text(encoding="utf-8") == ENGINE_TAG and (folder / "skintokens-cli.exe").is_file():
        step("the engine is already there")
        return
    step("downloading the engine")
    archive = folder / "engine.zip"
    try:
        fetch(ENGINE_URL, archive)
    except SystemExit as error:
        if "404" in str(error):
            raise SystemExit("The rigging engine is not published yet: GitHub is still building it. Try again in half an hour.")
        raise
    with zipfile.ZipFile(archive) as content:
        content.extractall(folder)
    archive.unlink()
    subprocess.run([str(folder / "skintokens-cli.exe")], cwd=folder, capture_output=True)
    if not (folder / "skintokens-cli.exe").is_file():
        raise SystemExit("The engine was removed right after the download: check the quarantine of your antivirus.")
    stamp.write_text(ENGINE_TAG, encoding="utf-8")


def install_model(ext_dir: Path):
    """Next to Modly's shared pip cache, so that updating the extension does not download the weights again."""
    cache = os.environ.get("PIP_CACHE_DIR")
    folder = Path(cache).parent / "skintokens-models" if cache else ext_dir / "models"
    folder.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        target = folder / name
        if target.is_file():
            step(f"{name} is already there")
            continue
        step(f"downloading {name}")
        fetch(MODEL_URL.format(name), target)
        with open(target, "rb") as handle:
            if handle.read(4) != b"GGUF":
                target.unlink()
                raise SystemExit(f"{name} is not a model file: try again later.")
    (ext_dir / "engine" / "models.txt").write_text(str(folder), encoding="utf-8")


def main():
    info = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    ext_dir = Path(info.get("ext_dir") or Path(__file__).resolve().parent).resolve()
    install_env(ext_dir, info)
    install_engine(ext_dir / "engine")
    install_model(ext_dir)
    step("Auto Rig is ready")


if __name__ == "__main__":
    main()
