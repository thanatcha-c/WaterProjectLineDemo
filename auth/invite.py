"""
invite.py — Single-use invite token flow.

Admin calls create_token() and shares the result out-of-band (e.g. direct LINE message).
New user sends the token as a chat message → try_redeem() registers them → they gain access.
Tokens are single-use: once redeemed, the used_at timestamp is set and the token is rejected
for any subsequent attempt.
"""

import secrets
from db.database import insert_token, get_token, redeem_token


def create_token() -> str:
    """Generate a cryptographically random single-use token and store it."""
    token = secrets.token_urlsafe(12)   # 16-char URL-safe string
    insert_token(token)
    print(f"[INVITE] Token created: {token}")
    return token


def try_redeem(token: str, user_id: str) -> bool:
    """
    Attempt to redeem a token for a user.
    Returns True if successful, False if token is unknown or already used.
    """
    row = get_token(token)

    if row is None:
        print(f"[INVITE] Unknown token: {token}")
        return False

    if row["used_at"] is not None:
        print(f"[INVITE] Token already used by {row['used_by']}")
        return False

    redeem_token(token, user_id)
    print(f"[INVITE] Redeemed: {token} → {user_id}")
    return True