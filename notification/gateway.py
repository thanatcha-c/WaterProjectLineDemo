"""
gateway.py — LINE API client.

All outbound messages go through here.
  reply_*   : respond to a specific inbound message using its reply token (free tier)
  push_*    : proactively send to a user (counts against monthly quota)
  broadcast : push to every active user in the database
"""

from linebot.v3.messaging import (
    ApiClient, Configuration, MessagingApi,
    PushMessageRequest, ReplyMessageRequest,
    TextMessage, FlexMessage, FlexContainer,
)
from config import settings
from db.database import get_all_active_users

_configuration = Configuration(access_token=settings.line_channel_access_token)


def reply_text(reply_token: str, message: str):
    """Reply to an inbound message with plain text."""
    with ApiClient(_configuration) as api_client:
        MessagingApi(api_client).reply_message(
            ReplyMessageRequest(
                reply_token=reply_token,
                messages=[TextMessage(text=message)],
            )
        )


def reply_flex(reply_token: str, alt_text: str, contents: dict):
    """
    Reply with a Flex Message bubble (chart + summary in one card).
    alt_text is shown on the notification banner and on devices that cannot render Flex.
    """
    with ApiClient(_configuration) as api_client:
        MessagingApi(api_client).reply_message(
            ReplyMessageRequest(
                reply_token=reply_token,
                messages=[
                    FlexMessage(
                        alt_text=alt_text,
                        contents=FlexContainer.from_dict(contents),
                    )
                ],
            )
        )


def push_message(user_id: str, message: str):
    """Send a text message proactively to a single LINE user."""
    with ApiClient(_configuration) as api_client:
        MessagingApi(api_client).push_message(
            PushMessageRequest(
                to=user_id,
                messages=[TextMessage(text=message)],
            )
        )


def broadcast(message: str):
    """Push a message to every active user in the database."""
    user_ids = get_all_active_users()
    if not user_ids:
        print("[GATEWAY] Broadcast skipped — no active users")
        return

    success, failed = 0, 0
    for uid in user_ids:
        try:
            push_message(uid, message)
            success += 1
        except Exception as e:
            print(f"[GATEWAY] Failed to send to {uid}: {e}")
            failed += 1

    print(f"[GATEWAY] Broadcast complete — sent: {success}  failed: {failed}")