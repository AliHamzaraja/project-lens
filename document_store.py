"""Single-user PDF library. One SQLite row holds the original and its metadata."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from secrets import token_urlsafe
import sqlite3
from threading import RLock

from fastapi import HTTPException

import pdf_search
import vector_store


class Library:
    def __init__(self, directory, vectors=None):
        self.directory = Path(directory)
        self.vectors = vectors
        self.lock = RLock()

    @contextmanager
    def database(self):
        try:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.directory / "documents.sqlite3")) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA secure_delete=ON")
                db.execute("""CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL, uploaded_at TEXT NOT NULL, pages INTEGER,
                    chunks INTEGER, skipped TEXT, original BLOB NOT NULL)""")
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("""CREATE TABLE IF NOT EXISTS document_types (
                    document_id TEXT PRIMARY KEY REFERENCES documents(document_id) ON DELETE CASCADE,
                    label TEXT NOT NULL)""")
                db.execute("""CREATE TABLE IF NOT EXISTS ocr_metadata (
                    document_id TEXT PRIMARY KEY REFERENCES documents(document_id) ON DELETE CASCADE,
                    pages TEXT NOT NULL)""")
                db.execute("""CREATE TABLE IF NOT EXISTS comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    payload TEXT NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS by_document ON comparisons(document_id,id)")
                db.execute("""CREATE TABLE IF NOT EXISTS group_comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT NOT NULL,
                    payload TEXT NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS by_group ON group_comparisons(document_id,id)")
                db.execute("""CREATE TABLE IF NOT EXISTS chats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, selection TEXT NOT NULL,
                    title TEXT NOT NULL, updated TEXT NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS chat_selection ON chats(selection,updated)")
                db.execute("""CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    payload TEXT NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS turns_by_chat ON chat_turns(chat_id,id)")
                db.execute("""CREATE TABLE IF NOT EXISTS collections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, name_key TEXT UNIQUE NOT NULL)""")
                db.execute("""CREATE TABLE IF NOT EXISTS collection_items (
                    collection_id INTEGER REFERENCES collections(id) ON DELETE CASCADE,
                    document_id TEXT REFERENCES documents(document_id) ON DELETE CASCADE,
                    PRIMARY KEY(collection_id,document_id))""")
                yield db
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(503, "Check the document library folder and its permissions.") from exc

    @staticmethod
    def info(row, ocr_pages, label):
        return dict(document_id=row["document_id"], name=row["name"], pages=row["pages"],
                    document_type=label, ocr_pages=ocr_pages, chunks=row["chunks"], skipped=json.loads(row["skipped"]),
                    uploaded_at=row["uploaded_at"], saved=True)

    def collections(self):
        groups = {}
        with self.database() as db:
            for row in db.execute("""SELECT id,name,document_id FROM collections
                    LEFT JOIN collection_items ON id=collection_id ORDER BY name_key,document_id"""):
                group = groups.setdefault(row["id"], dict(id=row["id"], name=row["name"], document_ids=[]))
                if row["document_id"]:
                    group["document_ids"].append(row["document_id"])
        return list(groups.values())

    def save_collection(self, name, keys, ident=None):
        name = " ".join(name.split())
        keys = sorted(set(keys))
        if not name or not keys:
            raise HTTPException(422, "Enter a name and select at least one file.")
        with self.lock, self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            for key in keys:
                if not db.execute("SELECT 1 FROM documents WHERE document_id=?", (key,)).fetchone():
                    raise HTTPException(404, "A file is missing. Refresh your library.")
            fields = (name, name.casefold())
            try:
                if ident is None:
                    ident = db.execute("INSERT INTO collections(name,name_key) VALUES(?,?)", fields).lastrowid
                else:
                    if not db.execute("UPDATE collections SET name=?,name_key=? WHERE id=?",
                                      (*fields, ident)).rowcount:
                        raise HTTPException(404, "Collection no longer exists.")
                    db.execute("DELETE FROM collection_items WHERE collection_id=?", (ident,))
            except sqlite3.IntegrityError as exc:
                raise HTTPException(409, "That collection name is already in use.") from exc
            db.executemany("INSERT INTO collection_items VALUES(?,?)", [(ident, key) for key in keys])
        return dict(id=ident, name=name, document_ids=keys)

    def delete_collection(self, ident):
        with self.lock, self.database() as db:
            if not db.execute("DELETE FROM collections WHERE id=?", (ident,)).rowcount:
                raise HTTPException(404, "Collection no longer exists.")

    def listing(self):
        with self.database() as db:
            pages = {r["document_id"]: json.loads(r["pages"]) for r in db.execute("SELECT * FROM ocr_metadata")}
            return [self.info(r, pages.get(r["document_id"], []), r["label"]) for r in db.execute(
                """SELECT document_id,name,pages,chunks,skipped,uploaded_at,label FROM documents
                   LEFT JOIN document_types USING(document_id) ORDER BY uploaded_at DESC""")]

    def row(self, db, key):
        row = db.execute("SELECT * FROM documents WHERE document_id=?", (key,)).fetchone()
        if row is None:
            raise HTTPException(404, "This PDF is no longer in the library.")
        return row

    def original(self, key, with_name=False):
        with self.database() as db:
            row = self.row(db, key)
            return (row["original"], row["name"]) if with_name else row["original"]

    @staticmethod
    def refresh_metadata(db, key, doc):
        db.execute("UPDATE documents SET chunks=?, skipped=? WHERE document_id=?",
                   (len(doc.chunks), json.dumps(doc.skipped), key))
        db.execute("INSERT OR REPLACE INTO document_types VALUES(?,?)", (key, doc.document_type))
        db.execute("INSERT OR REPLACE INTO ocr_metadata VALUES(?,?)", (key, json.dumps(doc.ocr_pages)))

    def add(self, raw, name, build):
        if len(raw) > pdf_search.MAX_BYTES:
            raise HTTPException(413, "Choose a PDF under 10 MB.")
        digest = sha256(raw).hexdigest()
        with self.lock, self.database() as db:
            row = db.execute("SELECT * FROM documents WHERE digest=?", (digest,)).fetchone()
            doc = build(raw, row["name"] if row else name)
            if row:
                key = row["document_id"]
            else:
                key = "lib_" + token_urlsafe(24)
                db.execute("INSERT INTO documents VALUES(?,?,?,?,?,?,?,?)",
                           (key, digest, name, datetime.now(timezone.utc).isoformat(),
                            doc.pages, len(doc.chunks), json.dumps(doc.skipped), raw))
            self.refresh_metadata(db, key, doc)
            db.commit()
            result = self.info(self.row(db, key), doc.ocr_pages, doc.document_type)
            pdf_search.save(doc, result["document_id"])
            return dict(result, duplicate=row is not None, vector_cache=doc.vector_cache)

    def open(self, key, build):
        with self.lock:
            try:
                return pdf_search.get(key)
            except HTTPException as exc:
                if exc.status_code != 404:
                    raise
            with self.database() as db:
                row = self.row(db, key)
            doc = build(row["original"], row["name"])
            with self.database() as db:
                self.refresh_metadata(db, key, doc)
            pdf_search.save(doc, key)
            return doc

    def delete(self, key):
        with self.lock, self.database() as db:
            row = self.row(db, key)
            if self.vectors:
                vector_store.remove_document(self.vectors, row["digest"])
            db.execute("DELETE FROM group_comparisons WHERE instr('~'||document_id||'~', ?) > 0",
                       ("~" + key + "~",))
            db.execute("DELETE FROM chats WHERE instr('~'||selection||'~', ?) > 0",
                       ("~" + key + "~",))
            db.execute("DELETE FROM documents WHERE document_id=?", (key,))
            db.commit()
            pdf_search.forget(key)

    @staticmethod
    def check_document(db, key):
        if any(not db.execute("SELECT 1 FROM documents WHERE document_id=?", (part,)).fetchone()
               for part in key.split("~")):
            raise HTTPException(404, "This PDF is no longer in the library.")

    @staticmethod
    def history_table(key):
        return "group_comparisons" if "~" in key else "comparisons"

    def record(self, key, result):
        key = "~".join(sorted(key.split("~")))
        table = self.history_table(key)
        with self.lock, self.database() as db:
            self.check_document(db, key)
            result["at"] = datetime.now(timezone.utc).isoformat()
            result["history_id"] = db.execute(
                f"INSERT INTO {table}(document_id,payload) VALUES (?,?)",
                (key, json.dumps(result, allow_nan=False))).lastrowid

    def history(self, key):
        key = "~".join(sorted(key.split("~")))
        table = self.history_table(key)
        with self.database() as db:
            self.check_document(db, key)
            rows = db.execute(f"SELECT id,payload FROM {table} WHERE document_id=? ORDER BY id", (key,))
            return [dict(json.loads(row["payload"]), history_id=row["id"]) for row in rows]

    def rate(self, key, entry, model, rating):
        key = "~".join(sorted(key.split("~")))
        table = self.history_table(key)
        with self.lock, self.database() as db:
            row = db.execute(f"SELECT payload FROM {table} WHERE document_id=? AND id=?",
                             (key, entry)).fetchone()
            if not row:
                raise HTTPException(404, "Comparison no longer available.")
            result = json.loads(row["payload"])
            for item in result["results"]:
                if item["model"] == model:
                    item["rating"] = rating
                    db.execute(f"UPDATE {table} SET payload=? WHERE document_id=? AND id=?",
                               (json.dumps(result), key, entry))
                    return
            raise HTTPException(404, "Model result not found.")

    def clear_history(self, key):
        key = "~".join(sorted(key.split("~")))
        table = self.history_table(key)
        with self.lock, self.database() as db:
            self.check_document(db, key)
            db.execute(f"DELETE FROM {table} WHERE document_id=?", (key,))

    @staticmethod
    def chat_key(key):
        return "~".join(sorted(set(key.split("~"))))

    def save_turn(self, key, chat_id, turn):
        key = self.chat_key(key)
        with self.lock, self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            self.check_document(db, key)
            now = datetime.now(timezone.utc).isoformat()
            if chat_id is None:
                chat_id = db.execute(
                    "INSERT INTO chats(selection,title,updated) VALUES(?,?,?)",
                    (key, turn["original"][:90], now)).lastrowid
            elif not db.execute("UPDATE chats SET updated=? WHERE selection=? AND id=?",
                                (now, key, chat_id)).rowcount:
                raise HTTPException(404, "Chat unavailable. Reopen the PDF selection.")
            turn["at"] = now
            db.execute("INSERT INTO chat_turns(chat_id,payload) VALUES(?,?)",
                       (chat_id, json.dumps(turn, allow_nan=False)))
            return dict(db.execute("SELECT id,title,updated FROM chats WHERE id=?",
                                   (chat_id,)).fetchone())

    def chats(self, key, chat_id=None, *, delete=False):
        key = self.chat_key(key)
        with self.lock, self.database() as db:
            db.execute("BEGIN IMMEDIATE" if delete else "BEGIN")
            self.check_document(db, key)
            if delete:
                if not db.execute("DELETE FROM chats WHERE selection=? AND id=?",
                                  (key, chat_id)).rowcount:
                    raise HTTPException(404, "Chat unavailable.")
                chat_id = None
            items = [dict(r) for r in db.execute(
                "SELECT id,title,updated FROM chats WHERE selection=? ORDER BY updated DESC,id DESC",
                (key,))]
            if chat_id is None:
                chat_id = items[0]["id"] if items else None
            elif not any(r["id"] == chat_id for r in items):
                raise HTTPException(404, "Chat unavailable.")
            turns = [json.loads(r[0]) for r in db.execute(
                "SELECT payload FROM chat_turns WHERE chat_id=? ORDER BY id", (chat_id,))]
            return dict(chats=items, active=chat_id, turns=turns)

    def rename_chat(self, key, chat_id, title):
        with self.lock, self.database() as db:
            if not db.execute("UPDATE chats SET title=? WHERE selection=? AND id=?",
                              (title, self.chat_key(key), chat_id)).rowcount:
                raise HTTPException(404, "Chat unavailable.")
            return dict(title=title)

    def search_chats(self, key, query):
        """Match visible conversation fields, excluding retrieved passage text."""
        key = self.chat_key(key)
        needle = query.strip().casefold()
        with self.database() as db:
            db.execute("BEGIN")
            self.check_document(db, key)
            db.create_function("matches_text", 1, lambda s: needle in (s or "").casefold())
            rows = db.execute("""
                SELECT id, title, updated FROM chats AS c
                WHERE selection=? AND (matches_text(title) OR EXISTS (
                    SELECT 1 FROM chat_turns AS t WHERE t.chat_id=c.id AND (
                        matches_text(json_extract(payload,'$.original')) OR
                        matches_text(json_extract(payload,'$.search')) OR
                        matches_text(json_extract(payload,'$.data.answer'))
                    )
                )) ORDER BY updated DESC, id DESC
            """, (key,))
            return [dict(row) for row in rows]
