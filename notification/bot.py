"""
bot.py — Central message router with auth gate.

Receives every inbound text message from handler.py and decides what to send back.
No LINE SDK calls here — all sends go through gateway.py.

Decision flow per message:
  1. Admin?       → /create_token + all regular user commands
  2. Authorized?  → level / history queries
  3. Unknown?     → treat message text as an invite token attempt
"""

from auth.auth import check_admin, check_authorized
from auth.invite import create_token, try_redeem
from db.database import get_latest_reading
from notification.gateway import reply_flex, reply_text
from notification.builders.history import build_7d, build_30d
from notification.builders.messages import (
    ADMIN_HELP, HELP, NO_DATA, TOKEN_PROMPT, WELCOME,
    current_level_msg, token_created_msg,
)

# Keyword sets — add synonyms here without touching routing logic
_KW_LEVEL = {"level", "water", "current", "ระดับน้ำ", "น้ำ", "ระดับ"}
_KW_7D    = {"7d", "7day", "history 7", "week", "7 วัน", "ประวัติ 7", "สัปดาห์"}
_KW_30D   = {"30d", "30day", "history 30", "month", "30 วัน", "ประวัติ 30", "เดือน", "ประวัติ 1 เดือน"}


def handle_message(user_id: str, text: str, reply_token: str):
    text_clean = text.strip()

    if check_admin(user_id):
        _handle_admin(user_id, text_clean, reply_token)
    elif check_authorized(user_id):
        _handle_user(text_clean, reply_token)
    else:
        _handle_unknown(user_id, text_clean, reply_token)



# Branch handlers

def _handle_admin(user_id: str, text: str, reply_token: str):
    """Admin gets /create_token plus all regular user commands."""
    tl = text.lower()
    if tl == "/create_token":
        reply_text(reply_token, token_created_msg(create_token()))
    elif tl in {"help", "/help"}:
        reply_text(reply_token, ADMIN_HELP)
    else:
        _handle_user(text, reply_token)   # fall through to regular commands


def _handle_user(text: str, reply_token: str):
    """Regular authorized user — water level and history queries."""
    tl = text.lower()
    if _match(tl, _KW_LEVEL):
        _send_current_level(reply_token)
    elif _match(tl, _KW_30D):   # check 30d before 7d — "month" must not match 7d
        _send_history_30d(reply_token)
    elif _match(tl, _KW_7D):
        _send_history_7d(reply_token)
    else:
        reply_text(reply_token, HELP)


def _handle_unknown(user_id: str, text: str, reply_token: str):
    """
    Unrecognized user — treat the message as a token attempt.
    If valid → register and welcome.
    If invalid → prompt for token.
    """
    if try_redeem(text.strip(), user_id):
        reply_text(reply_token, WELCOME)
    else:
        reply_text(reply_token, TOKEN_PROMPT)



# Response builders

def _send_current_level(reply_token: str):
    row = get_latest_reading()
    if not row:
        reply_text(reply_token, NO_DATA)
        return
    reply_text(reply_token, current_level_msg(
        level=row["water_level"],
        trend=row["trend"],
        capture_at=row["capture_at"],
    ))


def _send_history_7d(reply_token: str):
    flex, summary = build_7d()
    if flex is None:
        reply_text(reply_token, summary)
    else:
        reply_flex(reply_token, alt_text=summary, contents=flex)


def _send_history_30d(reply_token: str):
    flex, summary = build_30d()
    if flex is None:
        reply_text(reply_token, summary)
    else:
        reply_flex(reply_token, alt_text=summary, contents=flex)



# Helpers

def _match(text: str, keywords: set[str]) -> bool:
    return any(kw in text for kw in keywords)