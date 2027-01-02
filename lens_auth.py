"""Opt-in accounts for the loopback-only, single-worker app."""
from contextlib import closing
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import re
from secrets import token_urlsafe
import sqlite3
from threading import Lock
from time import time

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

import document_store
import lens_trace

COOKIE = "lens_workspace"
TTL = 8 * 3600
session = ContextVar("lens_session", default=None)


def digest(token):
    return sha256(token.encode()).hexdigest()


class Accounts:
    def __init__(self, directory, vectors=False):
        from argon2 import PasswordHasher
        self.root = Path(directory).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.vectors = vectors
        self.hasher = PasswordHasher()
        self.dummy = self.hasher.hash(token_urlsafe())
        self.lock = Lock()
        self.workspaces = {}
        self.attempts = []
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    uid TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions (
                    hashed TEXT PRIMARY KEY, uid TEXT NOT NULL REFERENCES accounts(uid),
                    nonce TEXT NOT NULL, expires INTEGER NOT NULL);
            """)

    def connect(self):
        db = sqlite3.connect(self.root / "accounts.sqlite3")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def authenticate(self, username, password, register, previous):
        from argon2.exceptions import VerifyMismatchError
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{3,32}", username) or not 12 <= len(password) <= 256 or not password.strip():
            raise HTTPException(422, "Use a valid username and a password of 12–256 characters.")
        username = username.lower()
        with self.lock, closing(self.connect()) as db, db:
            now = int(time())
            self.attempts = [t for t in self.attempts if t > now - 60]
            if len(self.attempts) >= 12:
                raise HTTPException(429, "Too many attempts. Try again in one minute.")
            self.attempts.append(now)
            if register:
                uid = token_urlsafe(24)
                try:
                    db.execute("INSERT INTO accounts VALUES (?,?,?)", (uid, username, self.hasher.hash(password)))
                except sqlite3.IntegrityError:
                    raise HTTPException(409, "Choose another username.") from None
            else:
                row = db.execute("SELECT uid,password_hash FROM accounts WHERE username=?", (username,)).fetchone()
                try:
                    self.hasher.verify(row[1] if row else self.dummy, password)
                except VerifyMismatchError:
                    raise HTTPException(401, "Incorrect username or password.") from None
                if not row:
                    raise HTTPException(401, "Incorrect username or password.")
                uid = row[0]
            token = token_urlsafe(32)
            db.execute("DELETE FROM sessions WHERE hashed=? OR expires<=?", (digest(previous), now))
            db.execute("INSERT INTO sessions VALUES (?,?,?,?)",
                       (digest(token), uid, token_urlsafe(24), now + TTL))
            return token

    def lookup(self, token):
        if not token:
            return None
        with closing(self.connect()) as db:
            return db.execute("""SELECT uid,username,nonce,expires FROM sessions JOIN accounts USING(uid)
                                 WHERE hashed=? AND expires>?""", (digest(token), int(time()))).fetchone()

    def logout(self, token):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM sessions WHERE hashed=?", (digest(token),))

    def library(self, uid):
        with self.lock:
            if uid not in self.workspaces:
                folder = self.root / "users" / uid
                vectors = str(folder / "chroma") if self.vectors else None
                self.workspaces[uid] = document_store.Library(folder / "library", vectors)
            return self.workspaces[uid]


@lru_cache(maxsize=1)
def accounts(directory):
    return Accounts(directory, bool(os.getenv("CHROMA_DIR")))


def configured():
    directory = os.getenv("LENS_AUTH_DIR")
    if directory is None:
        return None
    if not directory.strip():
        raise RuntimeError("Set LENS_AUTH_DIR to a private directory.")
    return accounts(directory)


def install(app, root):
    @app.middleware("http")
    async def protect(request: Request, call_next):
        store = configured()
        if store is None:
            return await call_next(request)
        host = request.headers.get("host", "")
        if not re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?", host):
            return JSONResponse({"detail": "Use localhost."}, 403)
        origin = request.headers.get("origin")
        if origin and origin != request.url.scheme + "://" + host:
            return JSONResponse({"detail": "Invalid origin."}, 403)
        token = request.cookies.get(COOKIE, "")
        path = request.url.path
        row = await run_in_threadpool(store.lookup, token)
        if path == "/" and request.method == "GET":
            if row:
                html = (root / "index.html").read_text(encoding="utf-8")
                response = HTMLResponse(html.replace('data-account="" data-session="" data-expiry=""',
                    f'data-account="{row[1]}" data-session="{row[2]}" data-expiry="{row[3]}"'))
            else:
                response = FileResponse(root / "login.html")
        elif path in ("/auth/login", "/auth/register") and request.method == "POST":
            if request.headers.get("x-lens-auth") != "1":
                return JSONResponse({"detail": "Invalid sign-in request."}, 403)
            response = await call_next(request)
        elif not row:
            response = JSONResponse({"detail": "Sign in first."}, 401)
        elif request.headers.get("x-lens-session") != row[2]:
            response = JSONResponse({"detail": "Session changed. Reload the page."}, 403)
        else:
            scope = session.set((store, row[0]))
            cache = lens_trace.workspace.set(str(store.root / "users" / row[0]))
            try:
                response = await call_next(request)
            finally:
                session.reset(scope)
                lens_trace.workspace.reset(cache)
        response.headers.update({"Cache-Control": "no-store", "X-Frame-Options": "DENY",
                                 "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"})
        return response

    @app.post("/auth/register")
    @app.post("/auth/login")
    async def sign_in(request: Request):
        store = configured()
        if not store:
            raise HTTPException(404)
        try:
            data = await request.json()
            username, password = data["username"], data["password"]
            if not isinstance(username, str) or not isinstance(password, str):
                raise ValueError
            password.encode()
        except (KeyError, TypeError, ValueError):
            raise HTTPException(422, "Check username and password.") from None
        token = await run_in_threadpool(store.authenticate, username, password,
                                        request.url.path == "/auth/register", request.cookies.get(COOKIE, ""))
        response = JSONResponse({"ok": True})
        response.set_cookie(COOKIE, token, max_age=TTL, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https")
        return response

    @app.post("/auth/logout")
    def sign_out(request: Request):
        if not session.get():
            raise HTTPException(404)
        session.get()[0].logout(request.cookies[COOKIE])
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE)
        return response
