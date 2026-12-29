#!/usr/bin/env python3
"""
user_store.py — Persistent SQLite User, Device & IP Registry for Ssense SLM Server

Provides:
  - Dynamic user registration on lab/on-premise servers (no domain required).
  - Cryptographically secure API key and HMAC secret provisioning.
  - At-rest credential protection:
      * API keys are stored strictly as SHA-256 hashes (`api_key_hash`).
      * Per-user HMAC secrets are encrypted at rest (`hmac_secret_enc`) using
        Fernet (AES-128-CBC + HMAC-SHA256) when `cryptography` is installed,
        or an authenticated Encrypt-then-MAC stdlib fallback (HKDF-derived
        enc/mac keys + HMAC-SHA256 keystream + HMAC-SHA256 tag) otherwise.
      * Automatic, transactional migration of legacy plaintext `users` tables
        preserving `user_devices` and `user_ip_history` foreign-key rows.
  - Active client IP tracking across DHCP and WiFi roaming.
  - Fast O(1) in-memory cache keyed strictly by `api_key_hash`.
  - SQLite WAL mode + 5000ms busy timeout for safe concurrent operation.
"""

import asyncio
import base64
import contextlib
import hashlib
import hmac
import os
import secrets
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from cryptography.fernet import Fernet, InvalidToken
    _HAS_FERNET = True
except ImportError:
    Fernet = None  # type: ignore[assignment]
    InvalidToken = Exception  # type: ignore[assignment,misc]
    _HAS_FERNET = False

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_FERNET_PREFIX = "fernet:v1:"
_STDLIB_PREFIX = "enc_hmac_v1:"
_ENV_KEY_VAR = "SSENSE_USER_DB_ENCRYPTION_KEY"
_PUBLIC_USER_COLUMNS = (
    "user_id", "email", "display_name", "google_id", "avatar_url", "role",
    "status", "created_at", "last_seen_at", "last_ip", "audit_count", "chat_count",
)


def hash_api_key(api_key: str) -> str:
    """One-way SHA-256 hex digest of a high-entropy CSPRNG API key."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _sanitize_user_dict(row: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of a user record containing only non-secret profile fields."""
    return {col: row.get(col) for col in _PUBLIC_USER_COLUMNS}


class _SecretCipher:
    """At-rest authenticated encryption helper for per-user HMAC secrets."""

    def __init__(self, db_path: Path):
        self._db_path = db_path
        self._master_key: Optional[bytes] = None
        self._fernet: Optional[Any] = None

    def _ensure_key(self) -> bytes:
        if self._master_key is not None:
            return self._master_key

        env_raw = os.getenv(_ENV_KEY_VAR, "").strip()
        if env_raw:
            master = hashlib.sha256(env_raw.encode("utf-8")).digest()
        else:
            env_mode = os.getenv("SSENSE_ENV", "development").strip().lower()
            keyfile = self._db_path.parent / ".ssense_user_db.key"
            if keyfile.is_file():
                raw = keyfile.read_bytes().strip()
                if not raw:
                    raise RuntimeError(f"Empty credential encryption keyfile at {keyfile}")
                master = hashlib.sha256(raw).digest()
            elif env_mode == "production":
                raise RuntimeError(
                    f"{_ENV_KEY_VAR} must be set in production to encrypt per-user HMAC secrets at rest."
                )
            else:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
                generated = base64.urlsafe_b64encode(secrets.token_bytes(32))
                fd = os.open(str(keyfile), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    os.write(fd, generated)
                finally:
                    os.close(fd)
                master = hashlib.sha256(generated).digest()

        self._master_key = master
        if _HAS_FERNET:
            self._fernet = Fernet(base64.urlsafe_b64encode(master))
        return master

    @staticmethod
    def _is_encrypted(value: str) -> bool:
        return value.startswith(_FERNET_PREFIX) or value.startswith(_STDLIB_PREFIX)

    @staticmethod
    def _derive_subkeys(master: bytes, nonce: bytes) -> Tuple[bytes, bytes]:
        enc_key = hmac.new(master, b"ssense-userdb-enc:" + nonce, hashlib.sha256).digest()
        mac_key = hmac.new(master, b"ssense-userdb-mac:" + nonce, hashlib.sha256).digest()
        return enc_key, mac_key

    @staticmethod
    def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
        out = bytearray()
        counter = 0
        while len(out) < length:
            block = hmac.new(
                enc_key,
                nonce + counter.to_bytes(8, "big"),
                hashlib.sha256,
            ).digest()
            out.extend(block)
            counter += 1
        return bytes(out[:length])

    def encrypt(self, plaintext: str) -> str:
        if not plaintext:
            return ""
        if self._is_encrypted(plaintext):
            return plaintext
        master = self._ensure_key()
        if self._fernet is not None:
            token = self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")
            return f"{_FERNET_PREFIX}{token}"

        nonce = secrets.token_bytes(16)
        enc_key, mac_key = self._derive_subkeys(master, nonce)
        pt_bytes = plaintext.encode("utf-8")
        stream = self._keystream(enc_key, nonce, len(pt_bytes))
        ct = bytes(a ^ b for a, b in zip(pt_bytes, stream))
        tag = hmac.new(mac_key, b"enc_hmac_v1:" + nonce + ct, hashlib.sha256).digest()
        blob = base64.urlsafe_b64encode(nonce + ct + tag).decode("ascii")
        return f"{_STDLIB_PREFIX}{blob}"

    def decrypt(self, ciphertext: str) -> str:
        if not ciphertext:
            return ""
        if not self._is_encrypted(ciphertext):
            return ciphertext
        master = self._ensure_key()

        if ciphertext.startswith(_FERNET_PREFIX):
            if not _HAS_FERNET:
                raise RuntimeError(
                    "Encrypted credential uses Fernet, but the `cryptography` package is not installed."
                )
            token = ciphertext[len(_FERNET_PREFIX):].encode("ascii")
            try:
                return self._fernet.decrypt(token).decode("utf-8")
            except InvalidToken as exc:
                raise ValueError("Failed to decrypt user HMAC secret (wrong key or corrupted record).") from exc

        blob = base64.urlsafe_b64decode(ciphertext[len(_STDLIB_PREFIX):].encode("ascii"))
        if len(blob) < 48:
            raise ValueError("Corrupted encrypted HMAC secret (truncated payload).")
        nonce = blob[:16]
        tag = blob[-32:]
        ct = blob[16:-32]
        enc_key, mac_key = self._derive_subkeys(master, nonce)
        expected_tag = hmac.new(mac_key, b"enc_hmac_v1:" + nonce + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(expected_tag, tag):
            raise ValueError("Failed to decrypt user HMAC secret (authentication tag mismatch).")
        stream = self._keystream(enc_key, nonce, len(ct))
        pt = bytes(a ^ b for a, b in zip(ct, stream))
        return pt.decode("utf-8")


class UserStore:
    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            data_dir = Path(os.getenv("SSENSE_DATA_DIR", str(Path(__file__).resolve().parent / "data")))
            data_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = data_dir / "ssense_users.db"
        else:
            self.db_path = Path(db_path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._cipher = _SecretCipher(self.db_path)
        self._lock = asyncio.Lock()
        # In-memory hot lookup caches keyed strictly by SHA-256 api_key_hash
        self._key_cache: Dict[str, Dict[str, Any]] = {}
        self._hmac_cache: Dict[str, str] = {}
        # In-memory email lookup: email -> user_id
        self._email_to_user_id: Dict[str, str] = {}
        self._initialized = False

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            check_same_thread=False,
            isolation_level=None,  # autocommit mode
        )
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.row_factory = sqlite3.Row
        return conn

    def _create_users_v2_sql(self, table_name: str = "users") -> str:
        return f"""
            CREATE TABLE IF NOT EXISTS {table_name} (
                user_id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                google_id TEXT,
                avatar_url TEXT,
                role TEXT DEFAULT 'user',
                api_key_hash TEXT UNIQUE NOT NULL,
                hmac_secret_enc TEXT NOT NULL,
                status TEXT DEFAULT 'active',
                created_at INTEGER NOT NULL,
                last_seen_at INTEGER NOT NULL,
                last_ip TEXT NOT NULL,
                audit_count INTEGER DEFAULT 0,
                chat_count INTEGER DEFAULT 0,
                credential_version INTEGER DEFAULT 2
            );
        """

    def _migrate_legacy_users_table(self, conn: sqlite3.Connection) -> int:
        """
        Atomically rebuild a legacy plaintext `users` table (with `api_key` /
        `hmac_secret` columns) into the v2 schema (`api_key_hash` /
        `hmac_secret_enc`), preserving all rows and foreign-key relationships.
        """
        cols = {r[1] for r in conn.execute("PRAGMA table_info(users);").fetchall()}
        needs_rebuild = ("api_key" in cols) or ("hmac_secret" in cols) or (
            "api_key_hash" not in cols or "hmac_secret_enc" not in cols
        )
        if not needs_rebuild:
            if "credential_version" not in cols:
                conn.execute("ALTER TABLE users ADD COLUMN credential_version INTEGER DEFAULT 2;")
            return 0

        migrated = 0
        # Temporarily disable FK checks during DROP/RENAME so child rows in
        # user_devices and user_ip_history are NOT cascade-deleted.
        conn.execute("PRAGMA foreign_keys=OFF;")
        conn.execute("BEGIN IMMEDIATE;")
        try:
            old_rows = [dict(r) for r in conn.execute("SELECT * FROM users;").fetchall()]
            conn.execute("DROP TABLE IF EXISTS users_v2;")
            conn.execute(self._create_users_v2_sql("users_v2"))

            for r in old_rows:
                raw_key_hash = r.get("api_key_hash") or ""
                if not raw_key_hash:
                    raw_key = r.get("api_key") or ""
                    if not raw_key:
                        raise ValueError(f"Cannot migrate user {r.get('user_id')}: missing api_key.")
                    raw_key_hash = hash_api_key(raw_key)

                raw_hmac_enc = r.get("hmac_secret_enc") or ""
                if not raw_hmac_enc:
                    raw_hmac = r.get("hmac_secret") or ""
                    if not raw_hmac:
                        raise ValueError(f"Cannot migrate user {r.get('user_id')}: missing hmac_secret.")
                    raw_hmac_enc = self._cipher.encrypt(raw_hmac)

                conn.execute("""
                    INSERT INTO users_v2 (
                        user_id, email, display_name, google_id, avatar_url, role,
                        api_key_hash, hmac_secret_enc, status, created_at, last_seen_at,
                        last_ip, audit_count, chat_count, credential_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 2);
                """, (
                    r["user_id"], r["email"], r["display_name"],
                    r.get("google_id"), r.get("avatar_url"), r.get("role", "user"),
                    raw_key_hash, raw_hmac_enc, r.get("status", "active"),
                    r["created_at"], r["last_seen_at"], r["last_ip"],
                    r.get("audit_count", 0), r.get("chat_count", 0),
                ))
                migrated += 1

            conn.execute("DROP TABLE users;")
            conn.execute("ALTER TABLE users_v2 RENAME TO users;")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_users_api_key_hash ON users(api_key_hash);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_users_google_id ON users(google_id);")
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.execute("PRAGMA foreign_keys=ON;")

        # Compact freed pages and truncate WAL so legacy plaintext strings are purged from disk.
        conn.execute("VACUUM;")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        return migrated

    async def initialize(self) -> None:
        """Create/migrate tables and populate in-memory hashed key cache."""
        async with self._lock:
            if self._initialized:
                return

            def _init_db():
                with contextlib.closing(self._get_connection()) as conn:
                    exists = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='users';"
                    ).fetchone()
                    migrated = 0
                    if not exists:
                        conn.execute(self._create_users_v2_sql("users"))
                        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_api_key_hash ON users(api_key_hash);")
                        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);")
                        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_google_id ON users(google_id);")
                    else:
                        # Safe column additions for very old schemas before rebuild
                        for col_def in ("google_id TEXT", "avatar_url TEXT"):
                            try:
                                conn.execute(f"ALTER TABLE users ADD COLUMN {col_def};")
                            except Exception:
                                pass
                        migrated = self._migrate_legacy_users_table(conn)

                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS user_devices (
                            device_id TEXT PRIMARY KEY,
                            user_id TEXT NOT NULL,
                            device_name TEXT,
                            client_ip TEXT NOT NULL,
                            user_agent TEXT,
                            registered_at INTEGER NOT NULL,
                            last_active_at INTEGER NOT NULL,
                            FOREIGN KEY(user_id) REFERENCES users(user_id) ON DELETE CASCADE
                        );
                    """)
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_devices_user ON user_devices(user_id);")

                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS user_ip_history (
                            history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                            user_id TEXT NOT NULL,
                            ip_address TEXT NOT NULL,
                            timestamp INTEGER NOT NULL,
                            endpoint TEXT,
                            FOREIGN KEY(user_id) REFERENCES users(user_id) ON DELETE CASCADE
                        );
                    """)
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_ip_history_user ON user_ip_history(user_id);")

                    cursor = conn.execute("SELECT * FROM users WHERE status = 'active';")
                    rows = [dict(r) for r in cursor.fetchall()]
                    return rows, migrated

            loop = asyncio.get_running_loop()
            active_users, migrated_count = await loop.run_in_executor(None, _init_db)

            self._key_cache.clear()
            self._hmac_cache.clear()
            self._email_to_user_id.clear()
            for u in active_users:
                key_hash = u["api_key_hash"]
                self._key_cache[key_hash] = _sanitize_user_dict(u)
                self._hmac_cache[key_hash] = self._cipher.decrypt(u["hmac_secret_enc"])
                self._email_to_user_id[u["email"].lower()] = u["user_id"]

            self._initialized = True
            if migrated_count:
                print(f"🔐 [UserStore] Migrated {migrated_count} legacy user row(s) to hashed/encrypted v2 schema.")
            print(f"✅ [UserStore] User database initialized ({len(self._key_cache)} active users) → {self.db_path}")

    async def register_user(
        self,
        email: str,
        display_name: str,
        client_ip: str,
        device_id: Optional[str] = None,
        device_name: Optional[str] = None,
        user_agent: Optional[str] = None,
        role: str = "user",
        google_id: Optional[str] = None,
        avatar_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Register a new user or re-provision credentials for an existing active user.
        Because API keys are stored one-way as SHA-256 hashes, re-registration
        rotates both `api_key` and `hmac_secret` and evicts the prior key hash.
        """
        dev_id = device_id.strip() if device_id else str(uuid.uuid4())
        dev_name = device_name.strip() if device_name else "Unknown Device"
        ua = user_agent.strip() if user_agent else ""

        if not email or not email.strip():
            dev_slug = dev_id[:8]
            norm_email = f"reviewer_{dev_slug}@ssense.local"
            if not display_name or not display_name.strip():
                display_name = f"Guest Reviewer ({dev_slug})"
        else:
            norm_email = email.strip().lower()
            if not display_name or not display_name.strip():
                display_name = norm_email.split("@")[0].title()

        now = int(time.time())
        new_api_key = f"ssk_live_{secrets.token_urlsafe(28)}"
        new_api_key_hash = hash_api_key(new_api_key)
        new_hmac_secret = secrets.token_urlsafe(48)
        new_hmac_enc = self._cipher.encrypt(new_hmac_secret)

        async with self._lock:
            def _sync_register():
                with contextlib.closing(self._get_connection()) as conn:
                    cursor = conn.execute("SELECT * FROM users WHERE email = ?;", (norm_email,))
                    row = cursor.fetchone()
                    old_key_hash: Optional[str] = None

                    if row:
                        user = dict(row)
                        if user.get("status", "active") != "active":
                            raise ValueError(
                                f"Account '{norm_email}' is disabled/inactive (status={user.get('status')})."
                            )
                        user_id = user["user_id"]
                        old_key_hash = user["api_key_hash"]
                        g_id = google_id.strip() if google_id and google_id.strip() else user.get("google_id")
                        av_url = avatar_url.strip() if avatar_url and avatar_url.strip() else user.get("avatar_url")

                        conn.execute("""
                            UPDATE users
                            SET last_seen_at = ?, last_ip = ?, display_name = ?,
                                google_id = COALESCE(?, google_id),
                                avatar_url = COALESCE(?, avatar_url),
                                api_key_hash = ?, hmac_secret_enc = ?, credential_version = 2
                            WHERE user_id = ?;
                        """, (now, client_ip, display_name or user["display_name"], g_id, av_url,
                              new_api_key_hash, new_hmac_enc, user_id))

                        conn.execute("""
                            INSERT INTO user_devices (device_id, user_id, device_name, client_ip, user_agent, registered_at, last_active_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(device_id) DO UPDATE SET
                                client_ip = excluded.client_ip,
                                user_agent = excluded.user_agent,
                                last_active_at = excluded.last_active_at
                            WHERE user_devices.user_id = excluded.user_id;
                        """, (dev_id, user_id, dev_name, client_ip, ua, now, now))

                        if user["last_ip"] != client_ip:
                            conn.execute("""
                                INSERT INTO user_ip_history (user_id, ip_address, timestamp, endpoint)
                                VALUES (?, ?, ?, 'register/re-handshake');
                            """, (user_id, client_ip, now))

                        user["display_name"] = display_name or user["display_name"]
                        user["last_seen_at"] = now
                        user["last_ip"] = client_ip
                        user["google_id"] = g_id
                        user["avatar_url"] = av_url
                        user["api_key_hash"] = new_api_key_hash
                        is_new = False
                    else:
                        user_id = f"usr_{uuid.uuid4().hex[:16]}"
                        g_id = google_id.strip() if google_id and google_id.strip() else None
                        av_url = avatar_url.strip() if avatar_url and avatar_url.strip() else None

                        conn.execute("""
                            INSERT INTO users (
                                user_id, email, display_name, google_id, avatar_url, role,
                                api_key_hash, hmac_secret_enc, status, created_at, last_seen_at,
                                last_ip, audit_count, chat_count, credential_version
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, 0, 0, 2);
                        """, (user_id, norm_email, display_name, g_id, av_url, role,
                              new_api_key_hash, new_hmac_enc, now, now, client_ip))

                        conn.execute("""
                            INSERT INTO user_devices (
                                device_id, user_id, device_name, client_ip, user_agent, registered_at, last_active_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(device_id) DO UPDATE SET
                                device_name = excluded.device_name,
                                client_ip = excluded.client_ip,
                                user_agent = excluded.user_agent,
                                last_active_at = excluded.last_active_at
                            WHERE user_devices.user_id = excluded.user_id;
                        """, (dev_id, user_id, dev_name, client_ip, ua, now, now))

                        conn.execute("""
                            INSERT INTO user_ip_history (user_id, ip_address, timestamp, endpoint)
                            VALUES (?, ?, ?, 'register/new');
                        """, (user_id, client_ip, now))

                        user = {
                            "user_id": user_id,
                            "email": norm_email,
                            "display_name": display_name,
                            "google_id": g_id,
                            "avatar_url": av_url,
                            "role": role,
                            "api_key_hash": new_api_key_hash,
                            "status": "active",
                            "created_at": now,
                            "last_seen_at": now,
                            "last_ip": client_ip,
                            "audit_count": 0,
                            "chat_count": 0,
                        }
                        is_new = True

                    return user, is_new, old_key_hash

            loop = asyncio.get_running_loop()
            user, is_new, old_key_hash = await loop.run_in_executor(None, _sync_register)

            if old_key_hash and old_key_hash != new_api_key_hash:
                self._key_cache.pop(old_key_hash, None)
                self._hmac_cache.pop(old_key_hash, None)

            self._key_cache[new_api_key_hash] = _sanitize_user_dict(user)
            self._hmac_cache[new_api_key_hash] = new_hmac_secret
            self._email_to_user_id[user["email"]] = user["user_id"]

            return {
                "is_new": is_new,
                "user_id": user["user_id"],
                "email": user["email"],
                "display_name": user["display_name"],
                "google_id": user.get("google_id"),
                "avatar_url": user.get("avatar_url"),
                "role": user["role"],
                "api_key": new_api_key,
                "hmac_secret": new_hmac_secret,
                "device_id": dev_id,
                "client_ip": client_ip,
                "created_at": user["created_at"],
            }

    def is_valid_api_key(self, api_key: str) -> bool:
        """Fast O(1) in-memory check if api_key is valid and active."""
        if not api_key:
            return False
        return hash_api_key(api_key) in self._key_cache

    def get_user_by_api_key(self, api_key: str) -> Optional[Dict[str, Any]]:
        """Fast O(1) lookup of sanitized user profile from in-memory cache."""
        if not api_key:
            return None
        user = self._key_cache.get(hash_api_key(api_key))
        return dict(user) if user else None

    def get_hmac_secret_for_key(self, api_key: str) -> Optional[str]:
        """Returns the decrypted per-user HMAC secret in memory, or None if unknown."""
        if not api_key:
            return None
        return self._hmac_cache.get(hash_api_key(api_key))

    async def record_activity(
        self,
        api_key: str,
        client_ip: str,
        endpoint: str = "",
        is_audit: bool = False,
        is_chat: bool = False,
    ) -> None:
        """Record request activity, update last_seen_at and last_ip."""
        if not api_key:
            return
        key_hash = hash_api_key(api_key)
        now = int(time.time())
        async with self._lock:
            user = self._key_cache.get(key_hash)
            if not user:
                return

            old_ip = user.get("last_ip", "")
            ip_changed = bool(old_ip and old_ip != client_ip)

            user["last_seen_at"] = now
            if ip_changed:
                user["last_ip"] = client_ip

            if is_audit or "audit" in endpoint.lower():
                user["audit_count"] = user.get("audit_count", 0) + 1
            elif is_chat or "chat" in endpoint.lower():
                user["chat_count"] = user.get("chat_count", 0) + 1

            audit_count = user.get("audit_count", 0)
            chat_count = user.get("chat_count", 0)
            user_id = user["user_id"]

        def _update_db():
            with contextlib.closing(self._get_connection()) as conn:
                conn.execute("""
                    UPDATE users
                    SET last_seen_at = ?, last_ip = ?, audit_count = ?, chat_count = ?
                    WHERE api_key_hash = ?;
                """, (now, client_ip, audit_count, chat_count, key_hash))

                if ip_changed:
                    conn.execute("""
                        INSERT INTO user_ip_history (user_id, ip_address, timestamp, endpoint)
                        VALUES (?, ?, ?, ?);
                    """, (user_id, client_ip, now, endpoint))

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _update_db)

    async def update_device_ip(
        self,
        api_key: str,
        client_ip: str,
        device_id: Optional[str] = None,
        device_name: Optional[str] = None,
    ) -> bool:
        """Update the current client IP for a registered user and device."""
        if not api_key:
            return False
        key_hash = hash_api_key(api_key)
        now = int(time.time())
        async with self._lock:
            user = self._key_cache.get(key_hash)
            if not user:
                return False
            old_ip = user.get("last_ip", "")
            ip_changed = bool(old_ip and old_ip != client_ip)
            user["last_seen_at"] = now
            user["last_ip"] = client_ip
            user_id = user["user_id"]

        def _update():
            with contextlib.closing(self._get_connection()) as conn:
                conn.execute("""
                    UPDATE users SET last_seen_at = ?, last_ip = ? WHERE user_id = ?;
                """, (now, client_ip, user_id))

                if device_id:
                    conn.execute("""
                        INSERT INTO user_devices (device_id, user_id, device_name, client_ip, user_agent, registered_at, last_active_at)
                        VALUES (?, ?, ?, ?, '', ?, ?)
                        ON CONFLICT(device_id) DO UPDATE SET
                            client_ip = excluded.client_ip,
                            last_active_at = excluded.last_active_at
                        WHERE user_devices.user_id = excluded.user_id;
                    """, (device_id, user_id, device_name or "Active Device", client_ip, now, now))

                if ip_changed:
                    conn.execute("""
                        INSERT INTO user_ip_history (user_id, ip_address, timestamp, endpoint)
                        VALUES (?, ?, ?, 'roaming/ip_update');
                    """, (user_id, client_ip, now))
            return True

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _update)

    async def get_user_profile(
        self,
        user_id: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve sanitized user profile with associated devices and recent IP history."""
        target_user = None
        if api_key:
            key_hash = hash_api_key(api_key)
            if key_hash in self._key_cache:
                target_user = dict(self._key_cache[key_hash])
        elif user_id:
            for u in self._key_cache.values():
                if u["user_id"] == user_id:
                    target_user = dict(u)
                    break

        if not target_user:
            def _find():
                with contextlib.closing(self._get_connection()) as conn:
                    if user_id:
                        cur = conn.execute("SELECT * FROM users WHERE user_id = ?;", (user_id,))
                    elif api_key:
                        cur = conn.execute("SELECT * FROM users WHERE api_key_hash = ?;", (hash_api_key(api_key),))
                    else:
                        return None
                    row = cur.fetchone()
                    return _sanitize_user_dict(dict(row)) if row else None
            loop = asyncio.get_running_loop()
            target_user = await loop.run_in_executor(None, _find)

        if not target_user:
            return None

        uid = target_user["user_id"]
        devices = await self.get_user_devices(uid)

        def _get_history():
            with contextlib.closing(self._get_connection()) as conn:
                cur = conn.execute("""
                    SELECT ip_address, timestamp, endpoint
                    FROM user_ip_history
                    WHERE user_id = ?
                    ORDER BY timestamp DESC
                    LIMIT 20;
                """, (uid,))
                return [dict(r) for r in cur.fetchall()]

        loop = asyncio.get_running_loop()
        history = await loop.run_in_executor(None, _get_history)

        return {
            "user": target_user,
            "devices": devices,
            "recent_ips": history,
        }

    async def list_users(self, limit: int = 100) -> List[Dict[str, Any]]:
        """List registered users and their metadata (for admin inspection)."""
        def _query():
            with contextlib.closing(self._get_connection()) as conn:
                cursor = conn.execute("""
                    SELECT user_id, email, display_name, role, status, created_at, last_seen_at, last_ip, audit_count, chat_count
                    FROM users
                    ORDER BY last_seen_at DESC
                    LIMIT ?;
                """, (limit,))
                return [dict(r) for r in cursor.fetchall()]

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _query)

    async def list_all_users(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Alias for list_users."""
        return await self.list_users(limit=limit)

    async def get_user_devices(self, user_id: str) -> List[Dict[str, Any]]:
        """List devices associated with a specific user."""
        def _query():
            with contextlib.closing(self._get_connection()) as conn:
                cursor = conn.execute("""
                    SELECT device_id, device_name, client_ip, user_agent, registered_at, last_active_at
                    FROM user_devices
                    WHERE user_id = ?
                    ORDER BY last_active_at DESC;
                """, (user_id,))
                return [dict(r) for r in cursor.fetchall()]

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _query)

    async def export_users_data(self, include_secrets: bool = False) -> Dict[str, Any]:
        """
        Export all user records, registered devices, and IP audit trails.
        Redacts `api_key_hash` and `hmac_secret_enc` by default unless `include_secrets=True`.
        Never exports plaintext credentials.
        """
        def _export():
            with contextlib.closing(self._get_connection()) as conn:
                users = [dict(r) for r in conn.execute("SELECT * FROM users ORDER BY created_at ASC;").fetchall()]
                if not include_secrets:
                    for u in users:
                        u["api_key_hash"] = "[REDACTED]"
                        u["hmac_secret_enc"] = "[REDACTED]"
                devices = [dict(r) for r in conn.execute("SELECT * FROM user_devices ORDER BY registered_at ASC;").fetchall()]
                history = [dict(r) for r in conn.execute("SELECT * FROM user_ip_history ORDER BY timestamp ASC;").fetchall()]
                return {
                    "version": "2.0",
                    "exported_at": int(time.time()),
                    "secrets_included": include_secrets,
                    "total_users": len(users),
                    "total_devices": len(devices),
                    "total_ip_logs": len(history),
                    "users": users,
                    "devices": devices,
                    "ip_history": history,
                }

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _export)

    async def import_users_data(self, data: Dict[str, Any]) -> int:
        """
        Import users, devices, and IP history from a v1 (legacy plaintext) or v2
        (hashed/encrypted) backup dictionary atomically.
        """
        users = data.get("users", [])
        devices = data.get("devices", [])
        history = data.get("ip_history", [])

        async with self._lock:
            def _import():
                imported_count = 0
                with contextlib.closing(self._get_connection()) as conn:
                    conn.execute("BEGIN IMMEDIATE;")
                    try:
                        for u in users:
                            key_hash = u.get("api_key_hash") or ""
                            if key_hash == "[REDACTED]":
                                raise ValueError("Cannot import redacted backup without include_secrets=True.")
                            if not key_hash:
                                raw_key = u.get("api_key") or ""
                                if not raw_key or raw_key == "[REDACTED]":
                                    raise ValueError(f"User {u.get('user_id')} missing api_key_hash / api_key.")
                                key_hash = hash_api_key(raw_key)

                            hmac_enc = u.get("hmac_secret_enc") or ""
                            if hmac_enc == "[REDACTED]":
                                raise ValueError("Cannot import redacted backup without include_secrets=True.")
                            if not hmac_enc:
                                raw_hmac = u.get("hmac_secret") or ""
                                if not raw_hmac or raw_hmac == "[REDACTED]":
                                    raise ValueError(f"User {u.get('user_id')} missing hmac_secret_enc / hmac_secret.")
                                hmac_enc = self._cipher.encrypt(raw_hmac)

                            conn.execute("""
                                INSERT INTO users (
                                    user_id, email, display_name, google_id, avatar_url, role,
                                    api_key_hash, hmac_secret_enc, status, created_at, last_seen_at,
                                    last_ip, audit_count, chat_count, credential_version
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 2)
                                ON CONFLICT(user_id) DO UPDATE SET
                                    email = excluded.email,
                                    display_name = excluded.display_name,
                                    google_id = COALESCE(excluded.google_id, users.google_id),
                                    avatar_url = COALESCE(excluded.avatar_url, users.avatar_url),
                                    last_seen_at = MAX(users.last_seen_at, excluded.last_seen_at),
                                    audit_count = MAX(users.audit_count, excluded.audit_count),
                                    chat_count = MAX(users.chat_count, excluded.chat_count);
                            """, (
                                u["user_id"], u["email"], u["display_name"],
                                u.get("google_id"), u.get("avatar_url"), u.get("role", "user"),
                                key_hash, hmac_enc, u.get("status", "active"),
                                u.get("created_at", int(time.time())), u.get("last_seen_at", int(time.time())),
                                u.get("last_ip", "127.0.0.1"), u.get("audit_count", 0), u.get("chat_count", 0),
                            ))
                            imported_count += 1

                        for d in devices:
                            conn.execute("""
                                INSERT INTO user_devices (
                                    device_id, user_id, device_name, client_ip, user_agent, registered_at, last_active_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                                ON CONFLICT(device_id) DO UPDATE SET
                                    last_active_at = MAX(user_devices.last_active_at, excluded.last_active_at)
                                WHERE user_devices.user_id = excluded.user_id;
                            """, (
                                d["device_id"], d["user_id"], d.get("device_name", ""),
                                d.get("client_ip", ""), d.get("user_agent", ""),
                                d.get("registered_at", int(time.time())), d.get("last_active_at", int(time.time())),
                            ))

                        for h in history:
                            conn.execute("""
                                INSERT INTO user_ip_history (user_id, ip_address, timestamp, endpoint)
                                VALUES (?, ?, ?, ?);
                            """, (
                                h["user_id"], h["ip_address"], h.get("timestamp", int(time.time())), h.get("endpoint", "")
                            ))

                        cursor = conn.execute("SELECT * FROM users WHERE status = 'active';")
                        rows = [dict(r) for r in cursor.fetchall()]
                        conn.execute("COMMIT;")
                        return imported_count, rows
                    except Exception:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK;")
                        raise

            loop = asyncio.get_running_loop()
            imported_count, active_users = await loop.run_in_executor(None, _import)

            self._key_cache.clear()
            self._hmac_cache.clear()
            self._email_to_user_id.clear()
            for u in active_users:
                key_hash = u["api_key_hash"]
                self._key_cache[key_hash] = _sanitize_user_dict(u)
                self._hmac_cache[key_hash] = self._cipher.decrypt(u["hmac_secret_enc"])
                self._email_to_user_id[u["email"].lower()] = u["user_id"]

            return imported_count

    async def stats(self) -> Dict[str, Any]:
        """Aggregate statistics for health and monitoring probes."""
        def _query():
            with contextlib.closing(self._get_connection()) as conn:
                cur_users = conn.execute("SELECT COUNT(*) FROM users;").fetchone()[0]
                cur_active = conn.execute("SELECT COUNT(*) FROM users WHERE status = 'active';").fetchone()[0]
                cur_devices = conn.execute("SELECT COUNT(*) FROM user_devices;").fetchone()[0]
                return {
                    "total_users": cur_users,
                    "active_users": cur_active,
                    "registered_devices": cur_devices,
                    "cached_keys_in_memory": len(self._key_cache),
                    "credential_version": 2,
                    "encryption_backend": "fernet" if _HAS_FERNET else "enc_hmac_v1",
                }

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _query)

    async def close(self) -> None:
        """Gracefully release user store resources."""
        self._key_cache.clear()
        self._hmac_cache.clear()
        self._email_to_user_id.clear()
        self._initialized = False


# Global singleton instance
user_store = UserStore()
