import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import Cookie, Depends, HTTPException, Request

RECORDINGS_ROOT = Path(os.getenv("RECORDINGS_ROOT", "/data/recordings"))
AUTH_DB_PATH = RECORDINGS_ROOT / "auth.db"
SESSION_COOKIE_NAME = "vb_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days

SUPERADMIN_USERNAME = os.getenv("SUPERADMIN_USERNAME", "superadmin").strip().lower()
SUPERADMIN_PASSWORD = os.getenv("SUPERADMIN_PASSWORD", "").strip()
SUPERADMIN_NAME = os.getenv("SUPERADMIN_NAME", "Super Admin").strip()

USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,32}$")

_db_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    RECORDINGS_ROOT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(AUTH_DB_PATH), check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000)
    return f"pbkdf2_sha256$200000${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, iters_str, salt, expected_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), int(iters_str)
        )
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def init_auth_db() -> None:
    with _db_lock:
        con = _conn()
        try:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    full_name TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at REAL NOT NULL,
                    approved_at REAL,
                    approved_by TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            con.commit()

            # Ensure initial superadmin account exists
            row = con.execute(
                "SELECT id FROM users WHERE role = 'superadmin' LIMIT 1"
            ).fetchone()
            if not row:
                pw = SUPERADMIN_PASSWORD or "Admin@2026!"
                now = time.time()
                con.execute(
                    """
                    INSERT OR IGNORE INTO users
                        (username, full_name, password_hash, role, status, created_at, approved_at, approved_by)
                    VALUES (?, ?, ?, 'superadmin', 'approved', ?, ?, 'system')
                    """,
                    (SUPERADMIN_USERNAME, SUPERADMIN_NAME, hash_password(pw), now, now),
                )
                con.commit()
        finally:
            con.close()


def _row_to_user(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "role": row["role"],
        "status": row["status"],
        "created_at": row["created_at"],
        "approved_at": row["approved_at"],
        "approved_by": row["approved_by"] or "",
    }


def register_user(username: str, password: str, full_name: str = "") -> dict[str, Any]:
    uname = (username or "").strip().lower()
    if not USERNAME_RE.match(uname):
        raise HTTPException(
            status_code=400,
            detail="Tên đăng nhập phải từ 3–32 ký tự, chỉ gồm chữ thường, số và dấu ._ -",
        )
    if not password or len(password) < 6:
        raise HTTPException(status_code=400, detail="Mật khẩu phải có ít nhất 6 ký tự.")
    fname = (full_name or "").strip()[:80] or uname

    with _db_lock:
        con = _conn()
        try:
            exists = con.execute("SELECT id FROM users WHERE username = ?", (uname,)).fetchone()
            if exists:
                raise HTTPException(status_code=409, detail="Tên đăng nhập này đã tồn tại.")
            now = time.time()
            cur = con.execute(
                """
                INSERT INTO users (username, full_name, password_hash, role, status, created_at)
                VALUES (?, ?, ?, 'user', 'pending', ?)
                """,
                (uname, fname, hash_password(password), now),
            )
            con.commit()
            row = con.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
            return _row_to_user(row)
        finally:
            con.close()


def authenticate_user(username: str, password: str) -> tuple[dict[str, Any], str]:
    uname = (username or "").strip().lower()
    if not uname or not password:
        raise HTTPException(status_code=400, detail="Vui lòng nhập đầy đủ tên đăng nhập và mật khẩu.")

    with _db_lock:
        con = _conn()
        try:
            row = con.execute("SELECT * FROM users WHERE username = ?", (uname,)).fetchone()
            if not row or not verify_password(password, row["password_hash"]):
                raise HTTPException(status_code=401, detail="Sai tên đăng nhập hoặc mật khẩu.")
            status = row["status"]
            if status == "pending":
                raise HTTPException(
                    status_code=403,
                    detail="Tài khoản của bạn đang chờ Superadmin phê duyệt.",
                )
            if status == "rejected":
                raise HTTPException(
                    status_code=403,
                    detail="Tài khoản của bạn đã bị từ chối.",
                )
            if status != "approved":
                raise HTTPException(
                    status_code=403,
                    detail="Tài khoản của bạn hiện đang bị khóa.",
                )

            now = time.time()
            token = secrets.token_urlsafe(32)
            con.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
            con.execute(
                "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, row["id"], now, now + SESSION_TTL_SECONDS),
            )
            con.commit()
            return _row_to_user(row), token
        finally:
            con.close()


def revoke_session(token: Optional[str]) -> None:
    if not token:
        return
    with _db_lock:
        con = _conn()
        try:
            con.execute("DELETE FROM sessions WHERE token = ?", (token,))
            con.commit()
        finally:
            con.close()


def get_user_by_session(token: Optional[str]) -> Optional[dict[str, Any]]:
    if not token:
        return None
    now = time.time()
    with _db_lock:
        con = _conn()
        try:
            row = con.execute(
                """
                SELECT u.* FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ? AND s.expires_at > ?
                """,
                (token, now),
            ).fetchone()
            if not row or row["status"] != "approved":
                return None
            return _row_to_user(row)
        finally:
            con.close()


def list_users() -> list[dict[str, Any]]:
    with _db_lock:
        con = _conn()
        try:
            rows = con.execute(
                """
                SELECT * FROM users
                ORDER BY
                    CASE status WHEN 'pending' THEN 0 WHEN 'approved' THEN 1 ELSE 2 END,
                    CASE role WHEN 'superadmin' THEN 0 ELSE 1 END,
                    created_at DESC
                """
            ).fetchall()
            return [_row_to_user(r) for r in rows]
        finally:
            con.close()


def update_user_status(user_id: int, new_status: str, actor_username: str) -> dict[str, Any]:
    if new_status not in ("approved", "rejected", "disabled", "pending"):
        raise HTTPException(status_code=400, detail="Trạng thái không hợp lệ.")
    with _db_lock:
        con = _conn()
        try:
            row = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản.")
            if row["role"] == "superadmin":
                raise HTTPException(status_code=400, detail="Không thể thay đổi trạng thái Superadmin.")
            now = time.time()
            approved_at = now if new_status == "approved" else row["approved_at"]
            con.execute(
                "UPDATE users SET status = ?, approved_at = ?, approved_by = ? WHERE id = ?",
                (new_status, approved_at, actor_username, user_id),
            )
            if new_status != "approved":
                con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            con.commit()
            updated = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return _row_to_user(updated)
        finally:
            con.close()


def delete_user_by_id(user_id: int) -> None:
    with _db_lock:
        con = _conn()
        try:
            row = con.execute("SELECT role FROM users WHERE id = ?", (user_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản.")
            if row["role"] == "superadmin":
                raise HTTPException(status_code=400, detail="Không thể xóa tài khoản Superadmin.")
            con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            con.execute("DELETE FROM users WHERE id = ?", (user_id,))
            con.commit()
        finally:
            con.close()


def reset_user_password(user_id: int, new_password: str) -> None:
    if not new_password or len(new_password) < 6:
        raise HTTPException(status_code=400, detail="Mật khẩu mới phải từ 6 ký tự trở lên.")
    with _db_lock:
        con = _conn()
        try:
            row = con.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản.")
            con.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (hash_password(new_password), user_id),
            )
            con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            con.commit()
        finally:
            con.close()


def change_own_password(user_id: int, old_password: str, new_password: str) -> None:
    if not new_password or len(new_password) < 6:
        raise HTTPException(status_code=400, detail="Mật khẩu mới phải từ 6 ký tự trở lên.")
    with _db_lock:
        con = _conn()
        try:
            row = con.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
            if not row or not verify_password(old_password, row["password_hash"]):
                raise HTTPException(status_code=401, detail="Mật khẩu hiện tại không đúng.")
            con.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (hash_password(new_password), user_id),
            )
            con.commit()
        finally:
            con.close()


# ================= FASTAPI DEPENDENCIES =================

async def require_user(
    request: Request,
    vb_session: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE_NAME),
) -> dict[str, Any]:
    token = vb_session or request.headers.get("X-Session-Token")
    user = get_user_by_session(token)
    if not user:
        raise HTTPException(status_code=401, detail="Vui lòng đăng nhập để sử dụng Voice Bridge.")
    return user


async def require_superadmin(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    if user.get("role") != "superadmin":
        raise HTTPException(status_code=403, detail="Chỉ Superadmin mới có quyền thực hiện thao tác này.")
    return user
