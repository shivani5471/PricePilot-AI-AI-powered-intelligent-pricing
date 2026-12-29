"""Sign up, sign in, sessions. Passwords are stored as scrypt hashes; session tokens only as SHA-256 hashes."""
import datetime
import hashlib
import hmac
import os
import re
import secrets
import time

from . import db

COOKIE = "pp_session"
SESSION_DAYS = 30
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_fails = {}          # (email, ip) -> [timestamps of recent failures]


def _hash(password, salt):
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)


def _token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def _new_session(uid):
    token = secrets.token_urlsafe(32)
    expires = (datetime.datetime.now() + datetime.timedelta(days=SESSION_DAYS)).isoformat(timespec="seconds")
    db.add_session(_token_hash(token), uid, expires)
    return token


def register(email, password, shop_name):
    email = (email or "").strip().lower()
    shop_name = (shop_name or "").strip()
    if not EMAIL.match(email):
        raise ValueError("Enter a valid email address.")
    if len(password or "") < 8:
        raise ValueError("Use a password of at least 8 characters.")
    if not shop_name or len(shop_name) > 80:
        raise ValueError("Enter your shop name (up to 80 characters).")
    salt = os.urandom(16)
    uid = db.create_user(email, _hash(password, salt), salt, shop_name)
    return uid, _new_session(uid)


def login(email, password, ip="?"):
    email = (email or "").strip().lower()
    key = (email, ip)
    recent = [t for t in _fails.get(key, []) if time.time() - t < 300]
    if len(recent) >= 5:
        raise ValueError("Too many wrong attempts. Wait a few minutes and try again.")
    row = db.user_by_email(email)
    ok = row is not None and hmac.compare_digest(_hash(password or "", row["salt"]), row["pw_hash"])
    if not ok:
        _fails[key] = recent + [time.time()]
        raise ValueError("Email or password is not right.")
    _fails.pop(key, None)
    return row["id"], _new_session(row["id"])


def user_from_token(token):
    if not token:
        return None
    uid = db.session_user(_token_hash(token))
    return db.user_by_id(uid) if uid else None


def logout(token):
    if token:
        db.drop_session(_token_hash(token))
