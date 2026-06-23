"""
check_install.py — Verify all dependencies and configuration are correctly set up.

Usage:
    python scripts/check_install.py
"""

import sys
import os

PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"

_all_ok = True


def check(label, fn):
    global _all_ok
    try:
        result = fn()
        print(f"  {GREEN}{PASS}{RESET}  {label}" + (f" — {result}" if result else ""))
        return True
    except Exception as e:
        print(f"  {RED}{FAIL}{RESET}  {label} — {e}")
        _all_ok = False
        return False


def section(title):
    print(f"\n{'─'*50}")
    print(f"  {title}")
    print(f"{'─'*50}")


def main():
    global _all_ok

    print("\n" + "="*50)
    print("  Water Level System — Installation Check")
    print("="*50)

    # ── Python version ────────────────────────────────
    section("Python")
    v = sys.version_info
    ok = v.major == 3 and 10 <= v.minor <= 12
    status = f"{GREEN}{PASS}{RESET}" if ok else f"{RED}{FAIL}{RESET}"
    print(f"  {status}  Python {v.major}.{v.minor}.{v.micro}  (required: 3.10–3.12)")
    if not ok:
        _all_ok = False

    # ── Packages ──────────────────────────────────────
    section("Python Packages")
    packages = [
        ("fastapi",           "fastapi"),
        ("uvicorn",           "uvicorn"),
        ("pydantic_settings", "pydantic-settings"),
        ("apscheduler",       "apscheduler"),
        ("cv2",               "opencv-python-headless"),
        ("numpy",             "numpy"),
        ("matplotlib",        "matplotlib"),
        ("linebot",           "line-bot-sdk"),
        ("kornia",            "kornia"),
        ("transformers",      "transformers"),
        ("PIL",               "Pillow"),
    ]
    for mod, pkg in packages:
        check(pkg, lambda m=mod: __import__(m) and None)

    # ── PyTorch ───────────────────────────────────────
    section("PyTorch + CUDA")
    def check_torch():
        import torch
        cuda = torch.cuda.is_available()
        return f"version={torch.__version__}  CUDA={'available' if cuda else 'not available (CPU mode)'}"
    check("torch", check_torch)

    # ── LoFTR weights ─────────────────────────────────
    section("LoFTR Model Weights")
    ckpt = os.path.join(
        os.path.expanduser("~"),
        ".cache", "torch", "hub", "checkpoints", "loftr_outdoor.ckpt"
    )
    if os.path.exists(ckpt):
        size_mb = os.path.getsize(ckpt) / 1024 / 1024
        print(f"  {GREEN}{PASS}{RESET}  loftr_outdoor.ckpt — {size_mb:.1f} MB")
    else:
        print(f"  {RED}{FAIL}{RESET}  loftr_outdoor.ckpt not found")
        print(f"         Expected: {ckpt}")
        print(f"         Run: python scripts/setup.py  (step 5 will download it)")
        _all_ok = False

    # ── .env ──────────────────────────────────────────
    section(".env Configuration")
    if not os.path.exists(".env"):
        print(f"  {RED}{FAIL}{RESET}  .env not found — run: python scripts/setup.py")
        _all_ok = False
    else:
        print(f"  {GREEN}{PASS}{RESET}  .env found")
        required = [
            "LINE_CHANNEL_ACCESS_TOKEN",
            "LINE_CHANNEL_SECRET",
            "ADMIN_USER_ID",
            "PUBLIC_BASE_URL",
        ]
        with open(".env") as f:
            content = f.read()
        for key in required:
            if key not in content:
                print(f"  {RED}{FAIL}{RESET}  {key} — not set")
                _all_ok = False
            elif f"{key}=your" in content or f"{key}=https://your" in content:
                print(f"  {YELLOW}{WARN}{RESET}  {key} — still has placeholder value")
            else:
                print(f"  {GREEN}{PASS}{RESET}  {key}")

    # ── Stream directory ──────────────────────────────
    section("Simulated Stream")
    stream_dir = "./simulated_stream"
    if not os.path.exists(stream_dir):
        print(f"  {RED}{FAIL}{RESET}  simulated_stream/ not found")
        _all_ok = False
    else:
        images = [
            f for f in os.listdir(stream_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if images:
            print(f"  {GREEN}{PASS}{RESET}  simulated_stream/ — {len(images)} image(s)")
        else:
            print(f"  {YELLOW}{WARN}{RESET}  simulated_stream/ is empty — add test images")

    # ── Database ──────────────────────────────────────
    section("Database")
    def check_db():
        import sqlite3
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE test (id INTEGER PRIMARY KEY)")
        conn.close()
        return "SQLite working"
    check("SQLite", check_db)

    # ── Pipeline import ───────────────────────────────
    section("Pipeline Import")
    check("water_pipeline.estimator", lambda: __import__("water_pipeline.estimator") and None)
    check("water_pipeline.image_fetcher", lambda: __import__("water_pipeline.image_fetcher") and None)

    # ── Summary ───────────────────────────────────────
    print("\n" + "="*50)
    if _all_ok:
        print(f"  {GREEN}{PASS}  All checks passed — system is ready{RESET}")
    else:
        print(f"  {YELLOW}{WARN}  Some checks failed — fix items marked ❌ above{RESET}")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()