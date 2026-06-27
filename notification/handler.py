import base64
import numpy as np
import cv2
import requests as req
from config import settings
from auth.auth import check_authorized
from notification.gateway import reply_text
from db.database import add_user, remove_user
from notification.builders.messages import FOLLOW_PROMPT, WELCOME


def handle_follow(event):
    user_id = event.source.user_id
    if user_id == settings.admin_user_id:
        add_user(user_id)
        reply_text(event.reply_token, WELCOME)
    else:
        reply_text(event.reply_token, FOLLOW_PROMPT)


def handle_unfollow(event):
    remove_user(event.source.user_id)


def handle_text_message(event):
    from notification.bot import handle_message
    handle_message(
        user_id=event.source.user_id,
        text=event.message.text,
        reply_token=event.reply_token,
    )


def handle_image_message(event):
    """Download image from LINE, run pipeline directly, reply with water level."""
    print(f"[IMAGE] Received from {event.source.user_id}")
    user_id = event.source.user_id

    if not check_authorized(user_id):
        reply_text(event.reply_token, "Please register with an invite token first.")
        return

    # ── Download image from LINE ──────────────────────────────────────────────
    try:
        from linebot.v3.messaging import ApiClient, Configuration, MessagingApiBlob
        config = Configuration(access_token=settings.line_channel_access_token)
        with ApiClient(config) as api_client:
            blob_api  = MessagingApiBlob(api_client)
            img_bytes = blob_api.get_message_content(event.message.id)
        print("[IMAGE] Download complete")
    except Exception as e:
        reply_text(event.reply_token, f"Could not download image: {e}")
        return

    # ── Decode image ──────────────────────────────────────────────────────────
    try:
        arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("imdecode returned None")

        # Resize to match reference image size used for calibration
        from water_pipeline.config import REF_PATH
        ref = cv2.imread(REF_PATH)
        if ref is not None:
            target_h, target_w = ref.shape[:2]
            if img.shape[:2] != (target_h, target_w):
                print(f"[IMAGE] Resizing {img.shape[:2]} → ({target_h}, {target_w})")
                img = cv2.resize(img, (target_w, target_h))
        else:
            print("[IMAGE] Warning: could not load REF_PATH for size reference")

    except Exception as e:
        reply_text(event.reply_token, f"Invalid image: {e}")
        return

    # ── Run pipeline directly ─────────────────────────────────────────────────
    print("[IMAGE] Running pipeline...")
    try:
        from water_pipeline.pipeline import get_water_level
        from main import app
        level, info = get_water_level(
            img,
            model=app.state.model,
            debug=False,
            raise_on_failure=False,
        )
    except Exception as e:
        reply_text(event.reply_token, f"Pipeline error: {e}")
        return

    print(f"[IMAGE] Done — level={level}  fail_stage={info.get('fail_stage')}")

    # ── Reply with result ─────────────────────────────────────────────────────
    if level is not None:
        flagged = "⚠️ low quality mask" if info.get("seg_flagged") else ""
        reply_text(
            event.reply_token,
            f"💧 Water Level: {level:.3f} m {flagged}".strip()
        )
    else:
        stage  = info.get("fail_stage", "unknown")
        reason = info.get("fail_reason", "")
        reply_text(
            event.reply_token,
            f"❌ Could not compute water level\nFailed at: {stage}\n{reason}"
        )