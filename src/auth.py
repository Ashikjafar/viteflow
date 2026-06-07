"""
Simple Session-Based Authentication
Author: Arun K – SmartRec System
"""
import json, os, hashlib, time, uuid


USERS_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "users.json")


def _hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def _load() -> dict:
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save(users: dict):
    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


def register_user(username: str, password: str, is_admin: bool = False) -> dict:
    if len(username.strip()) < 3:
        return {"ok": False, "error": "Username must be at least 3 characters."}
    if len(password) < 4:
        return {"ok": False, "error": "Password must be at least 4 characters."}
    users = _load()
    if username.lower() in [u.lower() for u in users]:
        return {"ok": False, "error": "Username already taken."}
    user_id = str(uuid.uuid4())[:8]
    users[username] = {
        "user_id": user_id,
        "username": username,
        "password_hash": _hash(password),
        "is_admin": is_admin,
        "created_at": int(time.time()),
    }
    _save(users)
    return {"ok": True, "user": users[username]}


def login_user(username: str, password: str) -> dict:
    users = _load()
    # Case-insensitive lookup
    match = next((v for k, v in users.items() if k.lower() == username.lower()), None)
    if not match:
        return {"ok": False, "error": "User not found."}
    if match["password_hash"] != _hash(password):
        return {"ok": False, "error": "Incorrect password."}
    return {"ok": True, "user": match}


def get_user(username: str) -> dict:
    users = _load()
    return next((v for k, v in users.items() if k.lower() == username.lower()), None)


def ensure_admin_exists():
    """Create a default admin account if none exists."""
    users = _load()
    has_admin = any(u.get("is_admin") for u in users.values())
    if not has_admin:
        register_user("admin", "admin123", is_admin=True)
        print("[INFO] Default admin created: admin / admin123")
