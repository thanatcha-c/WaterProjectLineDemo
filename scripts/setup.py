"""
setup.py — One-command setup for the Water Level Monitoring System.

Usage:
    python scripts/setup.py

Steps:
  1. Check Python version (3.10-3.12 required)
  2. Create virtual environment if not exists
  3. Install pip dependencies from requirements.txt
  4. Prompt for PyTorch CUDA version and install
  5. Download LoFTR weights
  6. Copy .env.example -> .env and prompt for credentials
  7. Create required directories
  8. Run final verification (scripts/check_install.py)
"""

import sys
import os
import subprocess
import urllib.request
import shutil
import re

VENV_DIR  = "venv"
CKPT_PATH = os.path.join(
    os.path.expanduser("~"),
    ".cache", "torch", "hub", "checkpoints", "loftr_outdoor.ckpt"
)
LOFTR_URL = "http://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt"


def ok(msg):     print(f"  [OK] {msg}")
def err(msg):    print(f"  [ERROR] {msg}")
def warn(msg):   print(f"  [WARN] {msg}")
def info(msg):   print(f"         {msg}")
def header(msg): print(f"\n{msg}")
def ask(prompt, default=""):
    val = input(f"  {prompt}{f'  [{default}]' if default else ''}: ").strip()
    return val or default


def run(cmd, check=True):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def step_python():
    header("Python Version")
    v = sys.version_info
    if v.major == 3 and 10 <= v.minor <= 12:
        ok(f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        err(f"Python {v.major}.{v.minor} — required: 3.10-3.12")
        sys.exit(1)


def step_venv():
    header("Virtual Environment")
    if os.path.exists(VENV_DIR):
        if sys.prefix != sys.base_prefix:
            ok("Running inside venv")
            return
        else:
            warn("venv/ exists but is not activated")
            info("Run the following then re-run this script:")
            if sys.platform == "win32":
                info("venv\\Scripts\\activate")
            else:
                info("source venv/bin/activate")
            sys.exit(0)

    print("  Creating virtual environment...")
    run(f'"{sys.executable}" -m venv {VENV_DIR}')
    ok("venv/ created")
    warn("Activate the virtual environment then re-run this script:")
    if sys.platform == "win32":
        info("venv\\Scripts\\activate")
    else:
        info("source venv/bin/activate")
    sys.exit(0)


def step_pip():
    header("Install Dependencies")
    if not os.path.exists("requirements.txt"):
        err("requirements.txt not found — are you in the project root?")
        sys.exit(1)
    print("  Installing from requirements.txt...")
    try:
        run(f'"{sys.executable}" -m pip install --upgrade pip -q')
        run(f'"{sys.executable}" -m pip install -r requirements.txt -q')
        ok("All packages installed")
    except RuntimeError as e:
        err(f"pip install failed: {e}")
        sys.exit(1)


def step_torch():
    header("PyTorch Installation")
    try:
        import torch
        ok(f"PyTorch already installed — {torch.__version__}")
        cuda = torch.cuda.is_available()
        ok(f"CUDA: {'available' if cuda else 'not available (CPU mode)'}")
        return
    except ImportError:
        pass

    print("  Select your setup:")
    print("    1) CUDA 12.6  (NVIDIA GPU)")
    print("    2) CUDA 11.8  (NVIDIA GPU — older drivers)")
    print("    3) CPU only")
    choice = ask("Enter 1, 2, or 3", "1")

    urls = {
        "1": "https://download.pytorch.org/whl/cu126",
        "2": "https://download.pytorch.org/whl/cu118",
        "3": "https://download.pytorch.org/whl/cpu",
    }
    url = urls.get(choice, urls["3"])
    print("  Installing PyTorch (this may take a few minutes)...")
    try:
        run(f'"{sys.executable}" -m pip install torch torchvision --index-url {url} -q')
        ok("PyTorch installed")
    except RuntimeError as e:
        err(f"PyTorch install failed: {e}")
        sys.exit(1)


def step_loftr():
    header("LoFTR Model Weights")

    if os.path.exists(CKPT_PATH):
        size = os.path.getsize(CKPT_PATH) / 1024 / 1024
        ok(f"loftr_outdoor.ckpt already exists ({size:.1f} MB)")
        return

    os.makedirs(os.path.dirname(CKPT_PATH), exist_ok=True)
    print(f"  Downloading LoFTR weights (~150 MB)")
    print(f"  URL : {LOFTR_URL}")
    print(f"  Save: {CKPT_PATH}")

    try:
        urllib.request.urlretrieve(LOFTR_URL, CKPT_PATH)
        size = os.path.getsize(CKPT_PATH) / 1024 / 1024
        ok(f"Downloaded ({size:.1f} MB)")
        return
    except Exception as e:
        if os.path.exists(CKPT_PATH):
            os.remove(CKPT_PATH)
        warn(f"Automatic download failed: {e}")

    err("Could not download automatically. Please download manually:")
    info(f"1. Open in browser: {LOFTR_URL}")
    info(f"2. Save to: {CKPT_PATH}")
    info("Setup will continue — system will not work until file is placed above.")


def step_env():
    header("Environment Configuration")

    if os.path.exists(".env"):
        ok(".env already exists — skipping")
        return

    if not os.path.exists(".env.example"):
        err(".env.example not found")
        return

    shutil.copy(".env.example", ".env")
    print("  Enter your LINE credentials:\n")

    values = {
        "LINE_CHANNEL_ACCESS_TOKEN": ask("LINE Channel Access Token"),
        "LINE_CHANNEL_SECRET":       ask("LINE Channel Secret"),
        "ADMIN_USER_ID":             ask("Your LINE User ID (starts with U)"),
        "PUBLIC_BASE_URL":           ask(
            "ngrok URL (update after ngrok starts)",
            "https://your-ngrok-url.ngrok-free.app"
        ),
    }

    with open(".env") as f:
        content = f.read()

    for key, val in values.items():
        if val:
            content = re.sub(
                rf"^{key}=.*$",
                f"{key}={val}",
                content,
                flags=re.MULTILINE,
            )

    with open(".env", "w") as f:
        f.write(content)

    ok(".env created and configured")


def step_dirs():
    header("Create Required Directories")
    for d in ["simulated_stream", "scripts"]:
        os.makedirs(d, exist_ok=True)
        ok(f"{d}/")


def step_verify():
    header("Final Verification")
    check_script = os.path.join("scripts", "check_install.py")
    if os.path.exists(check_script):
        subprocess.run([sys.executable, check_script])
    else:
        warn("check_install.py not found — skipping verification")

    print("\nSetup complete. Next steps:")
    print("  1. Start ngrok:   ngrok http 8000")
    print("  2. Update PUBLIC_BASE_URL in .env with ngrok URL")
    print("  3. Set ngrok URL as LINE Webhook URL")
    print("  4. Run server:    uvicorn main:app --port 8000")
    print()


def main():
    print("\nWater Level Monitoring System — Setup\n")

    step_python()
    step_venv()
    step_pip()
    step_torch()
    step_loftr()
    step_env()
    step_dirs()
    step_verify()


if __name__ == "__main__":
    main()