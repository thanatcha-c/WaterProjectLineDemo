import base64
import numpy as np
import cv2
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, Response
from pydantic import BaseModel
from linebot.v3 import WebhookParser
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.webhooks import (
    FollowEvent, UnfollowEvent, MessageEvent,
    TextMessageContent, ImageMessageContent
)
from db.database import init_db, add_user
from notification.gateway import broadcast
from notification.handler import (
    handle_follow, handle_unfollow,
    handle_text_message, handle_image_message
)
from config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    add_user(settings.admin_user_id)
    try:
        from water_pipeline.segmentation.deep_seg import load_deep_model
        from water_pipeline.config import MODEL_PATH
        app.state.model = load_deep_model(MODEL_PATH)
        print("[STARTUP] SegFormer model loaded.")
    except Exception as e:
        app.state.model = None
        print(f"[STARTUP] Model not loaded: {e}")
    print("App started.")
    yield


app     = FastAPI(lifespan=lifespan)
_parser = WebhookParser(settings.line_channel_secret)


# ── Water level API ───────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    image: str


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    try:
        img_bytes = base64.b64decode(req.image)
        arr       = np.frombuffer(img_bytes, np.uint8)
        img       = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cv2.imdecode returned None")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    print("[ANALYZE] Starting pipeline...")
    from water_pipeline.pipeline import get_water_level
    level, info = get_water_level(
        img,
        model=app.state.model,
        debug=False,
        raise_on_failure=False,
    )
    print(f"[ANALYZE] Done — level={level}  fail_stage={info.get('fail_stage')}")

    return {
        "water_level": round(level, 3) if level is not None else None,
        "seg_flagged": bool(info.get("seg_flagged", False)),
        "fail_stage":  info.get("fail_stage"),
        "fail_reason": info.get("fail_reason"),
    }


# ── LINE webhook ──────────────────────────────────────────────────────────────

@app.post("/callback")
async def callback(request: Request):
    signature = request.headers.get("X-Line-Signature", "")
    body      = await request.body()
    try:
        events = _parser.parse(body.decode("utf-8"), signature)
    except InvalidSignatureError:
        raise HTTPException(status_code=400, detail="Invalid signature")

    for event in events:
        if isinstance(event, FollowEvent):
            handle_follow(event)
        elif isinstance(event, UnfollowEvent):
            handle_unfollow(event)
        elif isinstance(event, MessageEvent) and isinstance(event.message, TextMessageContent):
            handle_text_message(event)
        elif isinstance(event, MessageEvent) and isinstance(event.message, ImageMessageContent):
            handle_image_message(event)

    return {"status": "ok"}


# ── Utility ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/chart/{key}")
def serve_chart(key: str):
    from notification.builders.history import get_chart_bytes
    data = get_chart_bytes(key)
    if data is None:
        raise HTTPException(status_code=404, detail="Chart not found")
    return Response(content=data, media_type="image/png")


@app.get("/test-broadcast")
def test_broadcast():
    broadcast("System test: water level monitoring is active ✅")
    return {"status": "broadcast sent"}