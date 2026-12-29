"""Server-owned account permissions for the local recruitment demo."""

import os
import secrets


def company_for_consultant(username):
    # Extend this server-side mapping when adding accounts for other teams.
    if username != "consultant":
        raise PermissionError("An authorised consultant login is required.")
    return "Ferrari"


def authenticate(username, password):
    expected = os.environ.get("CONSULTANT_PASSWORD", "")
    return bool(
        username == "consultant"
        and expected
        and secrets.compare_digest(password.encode(), expected.encode())
    )


def require_login_configuration():
    if not os.environ.get("CONSULTANT_PASSWORD"):
        raise RuntimeError("Set CONSULTANT_PASSWORD in app/.env before starting the app.")
