"""Passwords (scrypt, salted) and short-lived signed tokens (HMAC-SHA256), standard library only.

The signing secret comes from the SIGNBRIDGE_SECRET environment variable (see .env.example);
without it a random per-process secret is used, so tokens die with the server.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time

TOKEN_TTL_S = 30 * 60
_SECRET = os.environ.get("SIGNBRIDGE_SECRET", "").encode() or secrets.token_bytes(32)


def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${h.hex()}"


def check_password(pw: str, stored: str) -> bool:
    try:
        _, salt, h = stored.split("$")
        got = hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1)
        return hmac.compare_digest(got.hex(), h)
    except ValueError:
        return False


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def make_token(username: str, role: str, ttl: int = TOKEN_TTL_S) -> str:
    body = _b64(json.dumps({"u": username, "r": role, "exp": int(time.time()) + ttl}).encode())
    sig = _b64(hmac.new(_SECRET, body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def read_token(token: str) -> dict | None:
    """Returns {"u", "r", "exp"} for a valid, unexpired token, else None."""
    try:
        body, sig = token.split(".")
        want = _b64(hmac.new(_SECRET, body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, want):
            return None
        data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        return data if data["exp"] > time.time() else None
    except (ValueError, KeyError):
        return None
