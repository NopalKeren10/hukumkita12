import os
from contextlib import contextmanager
from typing import Generator

import pymysql
from pymysql.cursors import DictCursor

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MYSQL_HOST = os.environ.get("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
MYSQL_USER = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "hukumkita")


def _connection_kwargs(database: str | None = MYSQL_DATABASE) -> dict:
    kwargs = {
        "host": MYSQL_HOST,
        "port": MYSQL_PORT,
        "user": MYSQL_USER,
        "password": MYSQL_PASSWORD,
        "charset": "utf8mb4",
        "cursorclass": DictCursor,
        "autocommit": False,
    }
    if database:
        kwargs["database"] = database
    return kwargs


class _ConnectionAdapter:
    """Menyeragamkan API sqlite3 lama (execute dengan placeholder '?') ke PyMySQL."""

    def __init__(self, connection: pymysql.connections.Connection):
        self._connection = connection

    def execute(self, sql: str, params=None):
        cursor = self._connection.cursor()
        cursor.execute(sql.replace("?", "%s"), params)
        return cursor

    def commit(self) -> None:
        self._connection.commit()

    def rollback(self) -> None:
        self._connection.rollback()

    def close(self) -> None:
        self._connection.close()


@contextmanager
def database() -> Generator[_ConnectionAdapter, None, None]:
    connection = pymysql.connect(**_connection_kwargs())
    adapter = _ConnectionAdapter(connection)
    try:
        yield adapter
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database() -> None:
    bootstrap = pymysql.connect(**_connection_kwargs(database=None))
    try:
        with bootstrap.cursor() as cursor:
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{MYSQL_DATABASE}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        bootstrap.commit()
    finally:
        bootstrap.close()

    with database() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(32) NOT NULL,
                email VARCHAR(254) NOT NULL,
                password_hash VARCHAR(255) NOT NULL,
                role ENUM('user', 'admin') NOT NULL DEFAULT 'user',
                created_at VARCHAR(64) NOT NULL,
                UNIQUE KEY uq_users_username (username),
                UNIQUE KEY uq_users_email (email)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash VARCHAR(64) PRIMARY KEY,
                user_id INT NOT NULL,
                expires_at VARCHAR(64) NOT NULL,
                INDEX idx_sessions_user (user_id),
                CONSTRAINT fk_sessions_user
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS search_history (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                query TEXT NOT NULL,
                filter_uu VARCHAR(200),
                snapshot_json LONGTEXT NOT NULL,
                best_distance DOUBLE,
                article_count INT NOT NULL DEFAULT 0,
                created_at VARCHAR(64) NOT NULL,
                INDEX idx_search_history_user_time (user_id, created_at),
                CONSTRAINT fk_search_history_user
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS bookmarks (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                kind ENUM('case', 'article') NOT NULL,
                title VARCHAR(255) NOT NULL,
                data_json LONGTEXT NOT NULL,
                created_at VARCHAR(64) NOT NULL,
                INDEX idx_bookmarks_user_time (user_id, created_at),
                CONSTRAINT fk_bookmarks_user
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                id VARCHAR(191) NOT NULL PRIMARY KEY,
                sumber VARCHAR(191) NOT NULL,
                bab TEXT,
                pasal VARCHAR(64) NOT NULL,
                teks LONGTEXT,
                embedding LONGTEXT,
                embedding_model VARCHAR(128),
                INDEX idx_articles_sumber (sumber)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )
