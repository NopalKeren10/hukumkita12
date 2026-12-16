import hashlib
import json
import os
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from pypdf.errors import PdfReadError
from pymysql.err import IntegrityError
from starlette.concurrency import run_in_threadpool

from core import retriever
from core.database import database, initialize_database
from core.orchestrator import SIMILARITY_THRESHOLD, analyze_case
from scripts.ingest_corpus import extract_articles_from_pdf

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
CORPUS_JSON_PATH = ROOT_DIR / "data" / "processed" / "korpus_hukum.json"
SESSION_COOKIE = "hukumkita_session"
SESSION_TTL = timedelta(days=7)
PASSWORD_ITERATIONS = 600_000
MAX_LAW_UPLOAD_BYTES = 25 * 1024 * 1024
LAW_FILENAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,118}\.pdf", re.IGNORECASE)
LAW_INDEX_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(_application: FastAPI):
    initialize_database()
    bootstrap_admin_from_env()
    yield


app = FastAPI(
    title="HUKUMKITA Custom Local API",
    description="REST API buatan mandiri berbasis RAG & LLM Lokal untuk penelusuran hukum",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000)
    filter_uu: str | None = Field(default=None, max_length=200)


class CaseBookmarkRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000)
    filter_uu: str | None = Field(default=None, max_length=200)
    snapshot: dict[str, object]


class ArticleBookmarkRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000)
    filter_uu: str | None = Field(default=None, max_length=200)
    article: dict[str, object]

    @field_validator("article")
    @classmethod
    def validate_article(cls, value: dict[str, object]) -> dict[str, object]:
        if not value.get("id") or not value.get("pasal"):
            raise ValueError("Bookmark pasal harus memiliki ID dan nomor pasal.")
        return value


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", value):
            raise ValueError(
                "Username harus berisi 3-32 karakter berupa huruf, angka, titik, garis bawah, atau tanda hubung."
            )
        return value

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        value = value.strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError("Format email tidak valid.")
        return value


class LoginRequest(BaseModel):
    identifier: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class RoleUpdateRequest(BaseModel):
    role: str

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str) -> str:
        if value not in {"user", "admin"}:
            raise ValueError("Peran harus user atau admin.")
        return value


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
    )
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = stored_hash.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
        return secrets.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def public_user(user: dict) -> dict:
    return {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "role": user["role"],
        "created_at": user["created_at"],
    }


def create_session(response: Response, user_id: int) -> None:
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    expires_at = (datetime.now(timezone.utc) + SESSION_TTL).isoformat()
    with database() as connection:
        connection.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (token_hash, user_id, expires_at),
        )
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=int(SESSION_TTL.total_seconds()),
        httponly=True,
        samesite="lax",
        path="/",
    )


def get_current_user(request: Request) -> dict:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Silakan login terlebih dahulu.")

    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = datetime.now(timezone.utc).isoformat()
    with database() as connection:
        user = connection.execute(
            """
            SELECT users.id, users.username, users.email, users.role, users.created_at
            FROM sessions JOIN users ON users.id = sessions.user_id
            WHERE sessions.token_hash = ? AND sessions.expires_at > ?
            """,
            (token_hash, now),
        ).fetchone()
        if user is None:
            connection.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
            raise HTTPException(status_code=401, detail="Sesi tidak valid atau sudah berakhir.")
    return public_user(user)


def require_admin(user: dict = Depends(get_current_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Akses khusus admin.")
    return user


def bootstrap_admin_from_env() -> None:
    configured = [
        os.environ.get("HUKUMKITA_ADMIN_USERNAME"),
        os.environ.get("HUKUMKITA_ADMIN_EMAIL"),
        os.environ.get("HUKUMKITA_ADMIN_PASSWORD"),
    ]
    if not any(configured):
        return
    if not all(configured):
        raise RuntimeError(
            "Isi HUKUMKITA_ADMIN_USERNAME, HUKUMKITA_ADMIN_EMAIL, dan "
            "HUKUMKITA_ADMIN_PASSWORD bersama-sama untuk membuat admin awal."
        )

    username, email, password = configured
    try:
        account = RegisterRequest(
            username=username, email=email, password=password
        )
    except ValueError as exc:
        raise RuntimeError(f"Konfigurasi admin awal tidak valid: {exc}") from exc

    with database() as connection:
        admin_count = connection.execute(
            "SELECT COUNT(*) AS total FROM users WHERE role = 'admin'"
        ).fetchone()["total"]
        if admin_count:
            return
        existing = connection.execute(
            "SELECT id FROM users WHERE username = ? OR email = ?",
            (account.username, account.email),
        ).fetchone()
        if existing:
            connection.execute(
                "UPDATE users SET role = 'admin' WHERE id = ?", (existing["id"],)
            )
        else:
            connection.execute(
                """
                INSERT INTO users (username, email, password_hash, role, created_at)
                VALUES (?, ?, ?, 'admin', ?)
                """,
                (
                    account.username,
                    account.email,
                    hash_password(account.password),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )


def write_zero_pii_log(status: str, latency_ms: float, score: float = None):
    os.makedirs("logs", exist_ok=True)
    with open("logs/app.log", "a", encoding="utf-8") as file:
        file.write(
            f"timestamp={time.strftime('%Y-%m-%d %H:%M:%S')} | "
            f"status={status} | latency_ms={latency_ms:.2f} | distance={score}\n"
        )


def normalize_law_filename(filename: str) -> str:
    normalized = filename.strip()
    if "/" in normalized or "\\" in normalized or not LAW_FILENAME_PATTERN.fullmatch(normalized):
        raise HTTPException(
            status_code=422,
            detail="Nama file harus berupa PDF dan hanya berisi huruf, angka, spasi, titik, garis, atau garis bawah.",
        )
    return normalized


def law_source_name(filename: str) -> str:
    return Path(filename).stem.upper().replace("_", " ")


def read_processed_corpus() -> list[dict]:
    if not CORPUS_JSON_PATH.exists():
        return []
    with CORPUS_JSON_PATH.open("r", encoding="utf-8") as file:
        articles = json.load(file)
    if not isinstance(articles, list):
        raise ValueError("Format korpus_hukum.json harus berupa daftar pasal.")
    return articles


def stage_processed_corpus(articles: list[dict]) -> Path:
    CORPUS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    staged_path = CORPUS_JSON_PATH.with_name(".korpus_hukum.json.tmp")
    with staged_path.open("w", encoding="utf-8") as file:
        json.dump(articles, file, ensure_ascii=False, indent=2)
    return staged_path


def store_and_index_law(filename: str, payload: bytes) -> dict:
    source = law_source_name(filename)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target_path = RAW_DIR / filename

    with LAW_INDEX_LOCK:
        if target_path.exists() or retriever.source_has_articles(source):
            raise HTTPException(status_code=409, detail="UU dengan nama/sumber tersebut sudah ada.")

        upload_path = RAW_DIR / f".hukumkita-upload-{secrets.token_hex(16)}.tmp"
        staged_corpus_path = None
        index_attempted = False
        published_pdf = False
        try:
            with upload_path.open("xb") as file:
                file.write(payload)

            try:
                articles = extract_articles_from_pdf(str(upload_path), source_filename=filename)
            except PdfReadError as exc:
                raise HTTPException(
                    status_code=422, detail="PDF tidak dapat dibaca atau dilindungi kata sandi."
                ) from exc
            if not articles:
                raise HTTPException(
                    status_code=422,
                    detail="Tidak ditemukan pasal yang dapat dibaca. Pastikan PDF memiliki teks dan format Pasal.",
                )

            updated_corpus = read_processed_corpus()
            updated_corpus.extend(articles)
            staged_corpus_path = stage_processed_corpus(updated_corpus)

            index_attempted = True
            article_count = retriever.index_articles(articles)
            os.replace(upload_path, target_path)
            published_pdf = True
            os.replace(staged_corpus_path, CORPUS_JSON_PATH)
            staged_corpus_path = None
        except Exception:
            if index_attempted:
                retriever.remove_source_articles(source)
            if published_pdf and target_path.exists():
                target_path.unlink()
            raise
        finally:
            if upload_path.exists():
                upload_path.unlink()
            if staged_corpus_path is not None and staged_corpus_path.exists():
                staged_corpus_path.unlink()

    return {"filename": filename, "source": source, "articles": article_count}


def remove_law(filename: str) -> dict:
    source = law_source_name(filename)
    source_path = RAW_DIR / filename
    with LAW_INDEX_LOCK:
        if not source_path.is_file():
            raise HTTPException(status_code=404, detail="File UU tidak ditemukan.")

        article_count = retriever.get_source_article_counts().get(source, 0)
        articles = []
        if article_count:
            try:
                articles = extract_articles_from_pdf(str(source_path), source_filename=filename)
            except PdfReadError as exc:
                raise HTTPException(
                    status_code=409,
                    detail="PDF tidak bisa dibaca untuk menghapus indeks dengan aman.",
                ) from exc
            if not articles:
                raise HTTPException(
                    status_code=409,
                    detail="Pasal terindeks tidak cocok dengan isi PDF; file tidak dihapus.",
                )

        updated_corpus = [
            article for article in read_processed_corpus()
            if article.get("sumber") != source
        ]
        staged_corpus_path = stage_processed_corpus(updated_corpus)
        backup_path = RAW_DIR / f".hukumkita-delete-{secrets.token_hex(16)}.tmp"
        moved_pdf = False
        index_removal_attempted = False
        try:
            os.replace(source_path, backup_path)
            moved_pdf = True
            if article_count:
                index_removal_attempted = True
                retriever.remove_source_articles(source)
            os.replace(staged_corpus_path, CORPUS_JSON_PATH)
            staged_corpus_path = None
        except Exception:
            if index_removal_attempted:
                retriever.index_articles(articles)
            if moved_pdf:
                os.replace(backup_path, source_path)
            raise
        finally:
            if staged_corpus_path is not None and staged_corpus_path.exists():
                staged_corpus_path.unlink()

        backup_path.unlink()
    return {"filename": filename, "source": source, "articles_removed": article_count}


@app.post("/api/auth/register", status_code=201)
def api_register(req: RegisterRequest, response: Response):
    created_at = datetime.now(timezone.utc).isoformat()
    try:
        with database() as connection:
            cursor = connection.execute(
                """
                INSERT INTO users (username, email, password_hash, role, created_at)
                VALUES (?, ?, ?, 'user', ?)
                """,
                (req.username, req.email, hash_password(req.password), created_at),
            )
            user_id = cursor.lastrowid
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409, detail="Username atau email sudah terdaftar."
        ) from exc

    create_session(response, user_id)
    with database() as connection:
        user = connection.execute(
            "SELECT id, username, email, role, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return {"user": public_user(user)}


@app.post("/api/auth/login")
def api_login(req: LoginRequest, response: Response):
    identifier = req.identifier.strip()
    with database() as connection:
        user = connection.execute(
            """
            SELECT id, username, email, password_hash, role, created_at
            FROM users WHERE username = ? OR email = ?
            """,
            (identifier, identifier.lower()),
        ).fetchone()
    if user is None or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Email/username atau password salah.")
    create_session(response, user["id"])
    return {"user": public_user(user)}


@app.post("/api/auth/logout")
def api_logout(request: Request, response: Response):
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with database() as connection:
            connection.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
    response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="lax")
    return {"message": "Anda telah logout."}


@app.get("/api/auth/me")
def api_me(user: dict = Depends(get_current_user)):
    return {"user": user}


@app.get("/api/dashboard/user")
def user_dashboard(user: dict = Depends(get_current_user)):
    return {"user": user, "message": "Selamat datang di Dashboard User HUKUMKITA."}


@app.get("/api/dashboard/admin")
def admin_dashboard(user: dict = Depends(require_admin)):
    with database() as connection:
        totals = {
            row["role"]: row["total"]
            for row in connection.execute(
                "SELECT role, COUNT(*) AS total FROM users GROUP BY role"
            ).fetchall()
        }
    return {
        "user": user,
        "total_users": sum(totals.values()),
        "total_admins": totals.get("admin", 0),
        "total_regular_users": totals.get("user", 0),
    }


@app.get("/api/admin/users", dependencies=[Depends(require_admin)])
def admin_list_users():
    with database() as connection:
        users = connection.execute(
            "SELECT id, username, email, role, created_at FROM users ORDER BY id"
        ).fetchall()
    return {"users": [public_user(account) for account in users]}


@app.get("/api/admin/laws", dependencies=[Depends(require_admin)])
def admin_list_laws():
    with LAW_INDEX_LOCK:
        counts = retriever.get_source_article_counts()
        laws = []
        if RAW_DIR.exists():
            for path in sorted(RAW_DIR.glob("*.pdf"), key=lambda item: item.name.lower()):
                source = law_source_name(path.name)
                laws.append({
                    "filename": path.name,
                    "source": source,
                    "articles": counts.get(source, 0),
                    "indexed": source in counts,
                })
    return {"laws": laws}


@app.post("/api/admin/laws", status_code=201, dependencies=[Depends(require_admin)])
async def admin_upload_law(
    request: Request,
    filename: str = Query(min_length=5, max_length=128),
):
    filename = normalize_law_filename(filename)
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Unggahan harus berupa PDF.")

    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_LAW_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Ukuran PDF maksimal 25 MB.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Header ukuran file tidak valid.") from exc

    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > MAX_LAW_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Ukuran PDF maksimal 25 MB.")
    if not payload.startswith(b"%PDF-"):
        raise HTTPException(status_code=422, detail="Isi file bukan PDF yang valid.")

    law = await run_in_threadpool(store_and_index_law, filename, bytes(payload))
    return {"message": "UU berhasil diunggah dan diindeks.", "law": law}


@app.delete("/api/admin/laws", dependencies=[Depends(require_admin)])
def admin_delete_law(filename: str = Query(min_length=5, max_length=128)):
    filename = normalize_law_filename(filename)
    law = remove_law(filename)
    return {"message": "UU dan pasal terindeks berhasil dihapus.", "law": law}


@app.patch("/api/admin/users/{user_id}/role")
def admin_update_role(
    user_id: int,
    req: RoleUpdateRequest,
    current_admin: dict = Depends(require_admin),
):
    with database() as connection:
        target = connection.execute(
            "SELECT id, role FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if target is None:
            raise HTTPException(status_code=404, detail="Pengguna tidak ditemukan.")
        if current_admin["id"] == user_id and req.role != "admin":
            raise HTTPException(
                status_code=409, detail="Anda tidak dapat menurunkan peran akun sendiri."
            )
        if target["role"] == "admin" and req.role == "user":
            admin_count = connection.execute(
                "SELECT COUNT(*) AS total FROM users WHERE role = 'admin'"
            ).fetchone()["total"]
            if admin_count <= 1:
                raise HTTPException(
                    status_code=409, detail="Admin terakhir tidak dapat diturunkan perannya."
                )
        connection.execute("UPDATE users SET role = ? WHERE id = ?", (req.role, user_id))
    return {"message": "Peran pengguna berhasil diperbarui.", "role": req.role}


@app.delete("/api/admin/users/{user_id}")
def admin_delete_user(
    user_id: int,
    current_admin: dict = Depends(require_admin),
):
    with database() as connection:
        target = connection.execute(
            "SELECT id, role FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if target is None:
            raise HTTPException(status_code=404, detail="Pengguna tidak ditemukan.")
        if current_admin["id"] == user_id:
            raise HTTPException(
                status_code=409, detail="Anda tidak dapat menghapus akun sendiri."
            )
        if target["role"] == "admin":
            admin_count = connection.execute(
                "SELECT COUNT(*) AS total FROM users WHERE role = 'admin'"
            ).fetchone()["total"]
            if admin_count <= 1:
                raise HTTPException(
                    status_code=409,
                    detail="Admin terakhir tidak dapat dihapus.",
                )
        connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
    return {"message": "Akun pengguna berhasil dihapus."}


@app.get("/api/bookmarks")
def api_list_bookmarks(user: dict = Depends(get_current_user)):
    with database() as connection:
        rows = connection.execute(
            """
            SELECT id, kind, title, data_json, created_at
            FROM bookmarks WHERE user_id = ? ORDER BY created_at DESC, id DESC
            """,
            (user["id"],),
        ).fetchall()
    return {
        "bookmarks": [
            {
                "id": row["id"],
                "kind": row["kind"],
                "title": row["title"],
                "data": json.loads(row["data_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]
    }


@app.post("/api/bookmarks/case", status_code=201)
def api_bookmark_case(
    req: CaseBookmarkRequest,
    user: dict = Depends(get_current_user),
):
    data = {
        "query": req.query,
        "filter_uu": req.filter_uu,
        "result": req.snapshot,
    }
    created_at = datetime.now(timezone.utc).isoformat()
    with database() as connection:
        cursor = connection.execute(
            """
            INSERT INTO bookmarks (user_id, kind, title, data_json, created_at)
            VALUES (?, 'case', ?, ?, ?)
            """,
            (
                user["id"],
                req.query.strip()[:120] or "Kasus tanpa judul",
                json.dumps(data, ensure_ascii=False),
                created_at,
            ),
        )
    return {"id": cursor.lastrowid, "kind": "case", "created_at": created_at}


@app.post("/api/bookmarks/article", status_code=201)
def api_bookmark_article(
    req: ArticleBookmarkRequest,
    user: dict = Depends(get_current_user),
):
    article = req.article
    data = {
        "query": req.query,
        "filter_uu": req.filter_uu,
        "article": article,
    }
    created_at = datetime.now(timezone.utc).isoformat()
    title = f"{article.get('sumber', 'Peraturan')} · {article['pasal']}"
    with database() as connection:
        cursor = connection.execute(
            """
            INSERT INTO bookmarks (user_id, kind, title, data_json, created_at)
            VALUES (?, 'article', ?, ?, ?)
            """,
            (user["id"], title, json.dumps(data, ensure_ascii=False), created_at),
        )
    return {"id": cursor.lastrowid, "kind": "article", "created_at": created_at}


@app.delete("/api/bookmarks/{bookmark_id}")
def api_delete_bookmark(
    bookmark_id: int,
    user: dict = Depends(get_current_user),
):
    with database() as connection:
        result = connection.execute(
            "DELETE FROM bookmarks WHERE id = ? AND user_id = ?",
            (bookmark_id, user["id"]),
        )
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="Bookmark tidak ditemukan.")
    return {"message": "Bookmark berhasil dihapus."}


@app.get("/api/history")
def api_list_history(
    limit: int = Query(default=100, ge=1, le=500),
    user: dict = Depends(get_current_user),
):
    with database() as connection:
        rows = connection.execute(
            """
            SELECT id, query, filter_uu, best_distance, article_count, created_at
            FROM search_history
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (user["id"], limit),
        ).fetchall()
    return {
        "history": [
            {
                "id": row["id"],
                "query": row["query"],
                "filter_uu": row["filter_uu"],
                "best_distance": row["best_distance"],
                "article_count": row["article_count"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]
    }


@app.get("/api/history/{history_id}")
def api_get_history(
    history_id: int,
    user: dict = Depends(get_current_user),
):
    with database() as connection:
        row = connection.execute(
            """
            SELECT id, query, filter_uu, snapshot_json, best_distance,
                   article_count, created_at
            FROM search_history WHERE id = ? AND user_id = ?
            """,
            (history_id, user["id"]),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Riwayat pencarian tidak ditemukan.")
    return {
        "id": row["id"],
        "query": row["query"],
        "filter_uu": row["filter_uu"],
        "snapshot": json.loads(row["snapshot_json"]),
        "best_distance": row["best_distance"],
        "article_count": row["article_count"],
        "created_at": row["created_at"],
    }


@app.delete("/api/history/{history_id}")
def api_delete_history(
    history_id: int,
    user: dict = Depends(get_current_user),
):
    with database() as connection:
        result = connection.execute(
            "DELETE FROM search_history WHERE id = ? AND user_id = ?",
            (history_id, user["id"]),
        )
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="Riwayat pencarian tidak ditemukan.")
    return {"message": "Riwayat pencarian berhasil dihapus."}


@app.delete("/api/history")
def api_clear_history(user: dict = Depends(get_current_user)):
    with database() as connection:
        result = connection.execute(
            "DELETE FROM search_history WHERE user_id = ?", (user["id"],)
        )
    return {"deleted": result.rowcount, "message": "Riwayat pencarian berhasil dibersihkan."}


@app.post("/api/v1/analyze")
def api_analyze(req: QueryRequest, user: dict = Depends(get_current_user)):
    start = time.time()
    result = analyze_case(req.query, req.filter_uu)
    latency = (time.time() - start) * 1000
    write_zero_pii_log(result["status"], latency, result.get("similarity_score"))
    result["latency_ms"] = round(latency, 2)
    result["query"] = req.query
    result["filter_uu"] = req.filter_uu

    articles = result["pasal_terkait"]
    distances = [
        article["distance"]
        for article in articles
        if isinstance(article.get("distance"), (int, float))
    ]
    best_distance = min(distances) if distances else result.get("similarity_score")
    with database() as connection:
        connection.execute(
            """
            INSERT INTO search_history (
                user_id, query, filter_uu, snapshot_json,
                best_distance, article_count, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                req.query,
                req.filter_uu,
                json.dumps(result, ensure_ascii=False),
                best_distance,
                len(articles),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    return result


@app.get("/api/v1/articles/sources")
def api_article_sources():
    return {"sources": sorted(retriever.get_source_article_counts())}


@app.get("/api/v1/articles")
def api_articles():
    with open(ROOT_DIR / "data" / "processed" / "korpus_hukum.json", "r", encoding="utf-8") as file:
        return json.load(file)


@app.get("/api/v1/articles/{article_id}")
def api_article_detail(article_id: str):
    if CORPUS_JSON_PATH.is_file():
        with CORPUS_JSON_PATH.open("r", encoding="utf-8") as file:
            for article in json.load(file):
                if article.get("id") == article_id:
                    full_text = article.get("teks_verbatim", article.get("teks", ""))
                    return {
                        "id": article["id"],
                        "sumber": article["sumber"],
                        "bab": article["bab"],
                        "pasal": article["pasal"],
                        "teks": retriever.clean_page_continuation(full_text or ""),
                    }

    article = retriever.get_article_by_id(article_id)
    if article is None:
        raise HTTPException(status_code=404, detail="Teks pasal tidak ditemukan.")
    return article


@app.get("/api/v1/health")
def api_health():
    return {"status": "ONLINE_LOCAL", "threshold": SIMILARITY_THRESHOLD}


app.mount("/", StaticFiles(directory=str(ROOT_DIR / "apps" / "web"), html=True), name="web")
