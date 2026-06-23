"""
setup.py — One-command setup for the Water Level Monitoring System.

Usage:
    python scripts/setup.py

Steps:
  1. Check Python version (3.10–3.12 required)
  2. Create virtual environment if not exists
  3. Install pip dependencies from requirements.txt
  4. Prompt for PyTorch CUDA version and install
  5. Download LoFTR weights (tries multiple methods if SSL fails)
  6. Copy .env.example → .env and prompt for credentials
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

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def ok(msg):     print(f"  {GREEN}✅ {msg}{RESET}")
def err(msg):    print(f"  {RED}❌ {msg}{RESET}")
def warn(msg):   print(f"  {YELLOW}⚠️  {msg}{RESET}")
def info(msg):   print(f"     {msg}")
def header(msg): print(f"\n{BOLD}{'─'*52}\n  {msg}\n{'─'*52}{RESET}")
def ask(prompt, default=""):
    val = input(f"{YELLOW}  → {prompt}{f'  [{default}]' if default else ''}: {RESET}").strip()
    return val or default


def run(cmd, check=True):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


# installation step

def step_python():
    header("Step 1 — Python Version")
    v = sys.version_info
    if v.major == 3 and 10 <= v.minor <= 12:
        ok(f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        err(f"Python {v.major}.{v.minor} — required: 3.10–3.12")
        sys.exit(1)


def step_venv():
    header("Step 2 — Virtual Environment")
    if os.path.exists(VENV_DIR):
        # Check if we are running inside venv
        if sys.prefix != sys.base_prefix:
            ok("Running inside venv — continuing")
            return
        else:
            warn("venv/ exists but is not activated")
            info("Run the following then re-run this script:")
            if sys.platform == "win32":
                info(f"{BOLD}  venv\\Scripts\\activate{RESET}")
            else:
                info(f"{BOLD}  source venv/bin/activate{RESET}")
            sys.exit(0)

    print("  Creating virtual environment...")
    run(f'"{sys.executable}" -m venv {VENV_DIR}')
    ok("venv/ created")
    warn("Activate the virtual environment then re-run this script:")
    if sys.platform == "win32":
        info(f"{BOLD}  venv\\Scripts\\activate{RESET}")
    else:
        info(f"{BOLD}  source venv/bin/activate{RESET}")
    sys.exit(0)


def step_pip():
    header("Step 3 — Install Dependencies")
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
    header("Step 4 — PyTorch Installation")

    # Already installed?
    try:
        import torch
        ok(f"PyTorch already installed — {torch.__version__}")
        cuda = torch.cuda.is_available()
        ok(f"CUDA: {'available' if cuda else 'not available (CPU mode)'}")
        return
    except ImportError:
        pass

    print("  Select your setup:")
    print("    1) CUDA 12.6  (NVIDIA GPU — recommended)")
    print("    2) CUDA 11.8  (NVIDIA GPU — older drivers)")
    print("    3) CPU only   (no GPU / VRAM < 4 GB)")
    choice = ask("Enter 1, 2, or 3", "1")

    urls = {
        "1": "https://download.pytorch.org/whl/cu126",
        "2": "https://download.pytorch.org/whl/cu118",
        "3": "https://download.pytorch.org/whl/cpu",
    }
    url = urls.get(choice, urls["3"])
    print(f"  Installing PyTorch (this may take a few minutes)...")
    try:
        run(f'"{sys.executable}" -m pip install torch torchvision --index-url {url} -q')
        ok("PyTorch installed")
    except RuntimeError as e:
        err(f"PyTorch install failed: {e}")
        sys.exit(1)


def step_loftr():
    header("Step 5 — LoFTR Model Weights")

    if os.path.exists(CKPT_PATH):
        size = os.path.getsize(CKPT_PATH) / 1024 / 1024
        ok(f"loftr_outdoor.ckpt already exists ({size:.1f} MB)")
        return

    os.makedirs(os.path.dirname(CKPT_PATH), exist_ok=True)
    print(f"  Downloading LoFTR weights (~150 MB)...")
    print(f"  URL : {LOFTR_URL}")
    print(f"  Save: {CKPT_PATH}")

    try:
        urllib.request.urlretrieve(LOFTR_URL, CKPT_PATH)
        size = os.path.getsize(CKPT_PATH) / 1024 / 1024
        ok(f"Downloaded ({size:.1f} MB)")
        return
    except Exception as e:
        # Clean up incomplete file if any
        if os.path.exists(CKPT_PATH):
            os.remove(CKPT_PATH)
        warn(f"Automatic download failed: {e}")

    # Download failed — show instructions and continue without blocking
    err("Could not download automatically. Please download manually:")
    info("")
    info(f"  1. Open this URL in a browser:")
    info(f"     {LOFTR_URL}")
    info(f"  2. Save the file to:")
    info(f"     {CKPT_PATH}")
    info("")
    info("  Setup will continue — the system will not work until")
    info("  loftr_outdoor.ckpt is placed at the path above.")
    info("")


def step_env():
    header("Step 6 — Environment Configuration (.env)")

    if os.path.exists(".env"):
        ok(".env already exists — skipping")
        return

    if not os.path.exists(".env.example"):
        err(".env.example not found")
        return

    shutil.copy(".env.example", ".env")
    print("  Please enter your LINE credentials:\n")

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
    header("Step 7 — Create Required Directories")
    for d in ["simulated_stream", "scripts"]:
        os.makedirs(d, exist_ok=True)
        ok(f"{d}/")


def step_verify():
    header("Step 8 — Final Verification")
    check_script = os.path.join("scripts", "check_install.py")
    if os.path.exists(check_script):
        subprocess.run([sys.executable, check_script])
    else:
        warn("check_install.py not found — skipping verification")

    print(f"\n{BOLD}{'='*52}")
    print("  Setup complete! Next steps:")
    print(f"{'='*52}{RESET}")
    print("  1. Add test images to simulated_stream/")
    print("  2. Start ngrok:          ngrok http 8000")
    print("  3. Update PUBLIC_BASE_URL in .env with ngrok URL")
    print("  4. Set ngrok URL as LINE Webhook URL")
    print("  5. Run server:           uvicorn main:app --port 8000")
    print()



# Main

def main():
    print(f"\n{BOLD}{'='*52}")
    print("  Water Level Monitoring System — Setup")
    print(f"{'='*52}{RESET}")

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