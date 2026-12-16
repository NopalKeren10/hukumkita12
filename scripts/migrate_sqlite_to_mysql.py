"""Migrasikan data pengguna dari SQLite lama (data/hukumkita.db) ke MySQL.

Jalankan SEKALI setelah deploy:
    python scripts/migrate_sqlite_to_mysql.py

Catatan:
- Hanya memigrasikan tabel users, sessions, search_history, bookmarks.
- Indeks pasal (articles) TIDAK dimigrasikan; jalankan
  `python scripts/ingest_corpus.py` untuk membangun ulang indeks di MySQL.
- Aman dijalankan berulang: baris yang sudah ada (berdasarkan kunci unik)
  akan dilewati.
"""

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.database import MYSQL_DATABASE, database, initialize_database

ROOT_DIR = Path(__file__).resolve().parents[1]
SQLITE_PATH = ROOT_DIR / "data" / "hukumkita.db"


def migrate() -> None:
    if not SQLITE_PATH.is_file():
        print(f"File SQLite tidak ditemukan: {SQLITE_PATH}")
        return

    initialize_database()

    legacy = sqlite3.connect(SQLITE_PATH)
    legacy.row_factory = sqlite3.Row
    try:
        tables = {
            row["name"]
            for row in legacy.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

        users = (
            legacy.execute(
                "SELECT id, username, email, password_hash, role, created_at FROM users"
            ).fetchall()
            if "users" in tables
            else []
        )
        sessions = (
            legacy.execute(
                "SELECT token_hash, user_id, expires_at FROM sessions"
            ).fetchall()
            if "sessions" in tables
            else []
        )
        history = (
            legacy.execute(
                """
                SELECT user_id, query, filter_uu, snapshot_json,
                       best_distance, article_count, created_at
                FROM search_history
                """
            ).fetchall()
            if "search_history" in tables
            else []
        )
        bookmarks = (
            legacy.execute(
                """
                SELECT user_id, kind, title, data_json, created_at
                FROM bookmarks
                """
            ).fetchall()
            if "bookmarks" in tables
            else []
        )
    finally:
        legacy.close()

    user_id_map = {}
    with database() as connection:
        for user in users:
            existing = connection.execute(
                "SELECT id FROM users WHERE username = ? OR email = ?",
                (user["username"], user["email"]),
            ).fetchone()
            if existing:
                user_id_map[user["id"]] = existing["id"]
                continue
            cursor = connection.execute(
                """
                INSERT INTO users (username, email, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    user["username"],
                    user["email"],
                    user["password_hash"],
                    user["role"],
                    user["created_at"],
                ),
            )
            user_id_map[user["id"]] = cursor.lastrowid

        for session in sessions:
            new_user_id = user_id_map.get(session["user_id"])
            if new_user_id is None:
                continue
            connection.execute(
                """
                INSERT IGNORE INTO sessions (token_hash, user_id, expires_at)
                VALUES (?, ?, ?)
                """,
                (session["token_hash"], new_user_id, session["expires_at"]),
            )

        for row in history:
            new_user_id = user_id_map.get(row["user_id"])
            if new_user_id is None:
                continue
            connection.execute(
                """
                INSERT INTO search_history (
                    user_id, query, filter_uu, snapshot_json,
                    best_distance, article_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_user_id,
                    row["query"],
                    row["filter_uu"],
                    row["snapshot_json"],
                    row["best_distance"],
                    row["article_count"],
                    row["created_at"],
                ),
            )

        for row in bookmarks:
            new_user_id = user_id_map.get(row["user_id"])
            if new_user_id is None:
                continue
            connection.execute(
                """
                INSERT INTO bookmarks (user_id, kind, title, data_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    new_user_id,
                    row["kind"],
                    row["title"],
                    row["data_json"],
                    row["created_at"],
                ),
            )

    print(
        f"Migrasi selesai ke database MySQL '{MYSQL_DATABASE}': "
        f"{len(users)} pengguna, {len(sessions)} sesi, "
        f"{len(history)} riwayat, {len(bookmarks)} bookmark."
    )


if __name__ == "__main__":
    migrate()
