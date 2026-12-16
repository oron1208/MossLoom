# Adapted for MOSS Loom, 2026-12-16. See NOTICE.
"""MOSS Loom environment setup. Runs on stock Python 3.11, before pip install."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "sd-scripts"
ENV = ROOT / ".venv"
PYTHON = ENV / "Scripts/python.exe"
KOHYA = "https://github.com/kohya-ss/sd-scripts.git"
KOHYA_TAG = "v0.13.1"
KOHYA_SHA = "88ff6b5391e89822d0463df8769591273d0d28b1"


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True,
                                   encoding="utf-8", errors="replace").strip()


def run(*cmd, cwd=ROOT):
    subprocess.run(cmd, cwd=cwd, check=True)


def require_local(path):
    if path.resolve() != path:
        raise RuntimeError(f"Linked setup path. Use a separate trainer folder: {path}")


def prepare_backend():
    require_local(BACKEND)
    if not BACKEND.exists():
        run("git", "clone", "--depth", "1", "--branch", KOHYA_TAG, KOHYA, BACKEND)
    if (not (BACKEND / ".git").is_dir() or
            git("rev-parse", "HEAD", cwd=BACKEND) != KOHYA_SHA or
            git("status", "--porcelain", "--untracked-files=no", cwd=BACKEND)):
        raise RuntimeError("Expected an unmodified sd-scripts v0.13.1 checkout. "
                           "Keep your copy and install in a fresh trainer folder.")


def prepare_python():
    if os.environ.get("LOOM_PYTHON") or os.environ.get("LOOM_SD_SCRIPTS"):
        raise RuntimeError("LOOM_PYTHON or LOOM_SD_SCRIPTS is set. Use start.bat for your "
                           "existing installation, or unset both for dedicated setup.")
    try:
        import tkinter  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Modify Python 3.11 and include Tcl/Tk and IDLE.") from exc
    require_local(ENV)
    if not ENV.exists():
        venv.create(ENV, with_pip=True)
    require_local(PYTHON)
    if not (ENV / "pyvenv.cfg").is_file() or not PYTHON.is_file():
        raise RuntimeError("Incomplete .venv. Keep your files and use a fresh trainer folder.")
    run(PYTHON, "-I", "-c",
        "from pathlib import Path; import sys, tkinter; "
        "sys.exit(0 if sys.prefix != sys.base_prefix and sys.version_info[:2] == (3,11) "
        "and sys.maxsize > 2**32 and Path(sys.prefix).resolve() == Path(sys.argv[1]) "
        "else 'Expected a local Python 3.11 x64 virtual environment.')", ENV)


def ensure_tokenizer():
    # Use the application's lookup order, including custom HF cache locations.
    sys.path.insert(0, str(ROOT))
    from settings import TOKEN_ROOT, tokenizer_path

    folder = tokenizer_path()
    if not folder:
        run(ENV / "Scripts/hf.exe", "download", "OpenMOSS-Team/MOSS-Image-Base",
            "--include", "tokenizer/*", "--cache-dir", TOKEN_ROOT.parents[1])
        folder = tokenizer_path()
    if not folder or not all((Path(folder) / name).is_file()
                             for name in ("tokenizer.json", "tokenizer_config.json")):
        raise RuntimeError("Tokenizer incomplete. See the manual download in README.md.")
    print(f"Tokenizer: {folder}")


def install():
    print("[1/5] Python 3.11 / .venv")
    prepare_python()
    print("[2/5] kohya-ss/sd-scripts", KOHYA_TAG)
    prepare_backend()
    pip = (PYTHON, "-I", "-m", "pip", "--isolated", "--require-virtualenv", "install")
    print("[3/5] PyTorch 2.11.0 / CUDA 12.8")
    run(*pip, "--upgrade", "pip")
    run(*pip, "torch==2.11.0+cu128", "torchvision==0.26.0+cu128",
        "--index-url", "https://download.pytorch.org/whl/cu128")
    print("[4/5] sd-scripts dependencies and Pillow")
    # requirements.txt includes '-e .' and must run in the backend checkout.
    run(*pip, "-r", "requirements.txt", "Pillow", cwd=BACKEND)
    print("[5/5] MOSS tokenizer")
    ensure_tokenizer()
    print("Setup complete. Open start.bat and select the three model files.")

if __name__ == "__main__":
    try:
        install()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"ERROR: {error}")
