"""
messages.py — All user-facing strings in one place.
Edit text here without touching any logic files.
"""

# follow&auth
WELCOME = (
    "ยินดีต้อนรับ! 👋\n"
    "คุณจะได้รับการแจ้งเตือนระดับน้ำอัตโนมัติ\n"
    "ระบบจะแจ้งทันทีเมื่อพบความผิดปกติ✅"
)

FOLLOW_PROMPT = (
    "สวัสดี! 👋\n"
    "ระบบนี้ต้องใช้โทเคนเพื่อเข้าใช้งาน\n"
    "กรุณาส่งโทเคนที่ผู้ดูแลให้มาเพื่อยืนยันตัวตน"
)

TOKEN_PROMPT = "🔑 กรุณาส่งโทเคนเพื่อยืนยันตัวตน"

# Admin commands
ADMIN_HELP = (
    "📋 Admin Commands\n"
    "────────────\n"
    "💧 level    — Current water level\n"
    "📈 week     — 7-day chart and summary\n"
    "📊 month    — 30-day chart and summary\n"
    "/create_token   — Generate a new invite token"
)

def token_created_msg(token: str) -> str:
    return (
        f"✅ Token created successfully\n"
        f"────────────\n"
        f"Token : {token}\n"
        f"Single-use — share this with the user who needs access."
    )

# User help
HELP = (
    "📋 Available Commands\n"
    "────────────\n"
    "💧 level     — Current water level\n"
    "📈 week     — 7-day chart and summary\n"
    "📊 month    — 30-day chart and summary"
)

# Current level
NO_DATA = "⚠️ No water level data available yet."

TREND_LABEL = {
    "rising":  "📈 Rising",
    "falling": "📉 Falling",
    "stable":  "➡️ Stable",
}

def current_level_msg(level: float, trend: str, capture_at: str) -> str:
    trend_label = TREND_LABEL.get(trend, "➡️ Stable")
    return (
        f"💧 Current Water Level\n"
        f"─────────────\n"
        f"Level    : {level:.2f} m\n"
        f"Trend    : {trend_label}\n"
        f"Updated  : {capture_at}"
    )

# History summaries — shown as alt_text fallback when Flex card cannot render
def summary_7d_msg(max_l: float, min_l: float, trend: str) -> str:
    trend_label = TREND_LABEL.get(trend, "➡️ Stable")
    return (
        f"📈 7-Day Summary\n"
        f"──────────────────\n"
        f"Max      : {max_l:.2f} m\n"
        f"Min      : {min_l:.2f} m\n"
        f"Trend    : {trend_label}"
    )

def summary_30d_msg(avg_l: float, max_l: float, trend: str) -> str:
    trend_label = TREND_LABEL.get(trend, "➡️ Stable")
    return (
        f"📊 30-Day Summary\n"
        f"──────────────────\n"
        f"Average  : {avg_l:.2f} m\n"
        f"Max      : {max_l:.2f} m\n"
        f"Trend    : {trend_label}"
    )

NOT_ENOUGH_DATA = "⚠️ Not enough data for this time range."

# Alert broadcasts 
def alert_rapid_drop_msg(current: float, reference: float, delta: float) -> str:
    return (
        f"⚠️ Alert: Rapid water level drop detected\n"
        f"Current level  : {current:.2f} m\n"
        f"24h peak       : {reference:.2f} m\n"
        f"Drop           : {delta:.2f} m"
    )

def alert_weekly_drop_msg(current: float, reference: float, delta: float) -> str:
    return (
        f"⚠️ Alert: Water level below weekly normal\n"
        f"Current level  : {current:.2f} m\n"
        f"7-day peak     : {reference:.2f} m\n"
        f"Drop           : {delta:.2f} m"
    )

def alert_low_level_msg(current: float, threshold: float) -> str:
    return (
        f"🚨 Alert: Water level critically low\n"
        f"Current level  : {current:.2f} m\n"
        f"Minimum        : {threshold:.2f} m\n"
        f"Drop below min : {threshold - current:.2f} m"
    )