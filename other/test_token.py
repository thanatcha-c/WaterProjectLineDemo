from auth.invite import create_token, try_redeem
from auth.auth import check_authorized, check_admin
from config import settings

# Create a token
token = create_token()
print(token)              # e.g. "aB3xQr9mKpLw7vNz"

# Redeem it for a fake user
result = try_redeem(token, "U_test_user_123")
print(result)             # True

# Confirm they're now authorized
print(check_authorized("U_test_user_123"))   # True

# Confirm trying same token again fails
result2 = try_redeem(token, "U_another_user")
print(result2)            # False — already used

# Confirm admin check
print(check_admin(settings.admin_user_id))   # True
print(check_admin("U_test_user_123"))        # False