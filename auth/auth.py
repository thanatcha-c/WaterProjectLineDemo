"""
auth.py — User role checks.

Thin wrappers over database.py so the rest of the app
never imports db functions directly for auth decisions.
"""

from config import settings
from db.database import is_authorized


def check_authorized(user_id: str) -> bool:
    """Return True if the user is registered and active."""
    return is_authorized(user_id)


def check_admin(user_id: str) -> bool:
    """Return True if the user matches ADMIN_USER_ID in .env."""
    return user_id == settings.admin_user_id