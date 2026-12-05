"""Project Nexus web chat (Knot theme).

Run:  python server.py   then open http://127.0.0.1:8000
Binds to 127.0.0.1 only. Chats and memory are stored in one SQLite file:
%LOCALAPPDATA%\\Nexus\\nexus.db on Windows (override with NEXUS_DB_PATH).
"""
import os
import json
import time
import uuid
import sqlite3
import asyncio
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import nexus_core as core
from nexus_memory import MemoryStore, default_memory_path

HERE = Path(__file__).resolve().parent
WEB_DIR = HERE / "web"
HOST = "127.0.0.1"
DEFAULT_TITLE = "New chat"


def default_db_path() -> Path:
    """NEXUS_DB_PATH, else %LOCALAPPDATA%\\Nexus\\nexus.db (kept out of OneDrive, which locks sqlite files)."""
    if os.getenv("NEXUS_DB_PATH"):
        return Path(os.environ["NEXUS_DB_PATH"])
    if os.getenv("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "Nexus" / "nexus.db"
    return Path.home() / ".local" / "share" / "nexus" / "nexus.db"


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


class ChatStore:
    """Chat titles (the conversation itself lives in the LangGraph checkpointer)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.lock = threading.Lock()
        with self.lock, self.conn:
            self.conn.execute("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT NOT NULL, "
                              "created_at REAL NOT NULL, updated_at REAL NOT NULL)")
            columns = {r[1] for r in self.conn.execute("PRAGMA table_info(chats)")}
            if "private" not in columns:  # added with memory; older databases get it here
                self.conn.execute("ALTER TABLE chats ADD COLUMN private INTEGER NOT NULL DEFAULT 0")

    _COLS = "id, title, created_at, updated_at, private"

    @staticmethod
    def _row(r) -> dict:
        return {"id": r[0], "title": r[1], "created_at": r[2], "updated_at": r[3], "private": bool(r[4])}

    def list(self) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(f"SELECT {self._COLS} FROM chats ORDER BY updated_at DESC").fetchall()
        return [self._row(r) for r in rows]

    def get(self, chat_id: str) -> Optional[dict]:
        with self.lock:
            r = self.conn.execute(f"SELECT {self._COLS} FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return self._row(r) if r else None

    def create(self, private: bool = False) -> dict:
        chat = {"id": uuid.uuid4().hex, "title": DEFAULT_TITLE, "created_at": time.time(), "updated_at": time.time(),
                "private": bool(private)}
        with self.lock, self.conn:
            self.conn.execute(f"INSERT INTO chats ({self._COLS}) VALUES (?, ?, ?, ?, ?)",
                              (chat["id"], chat["title"], chat["created_at"], chat["updated_at"], int(chat["private"])))
        return chat

    def set_private(self, chat_id: str, private: bool) -> None:
        with self.lock, self.conn:
            self.conn.execute("UPDATE chats SET private = ? WHERE id = ?", (int(private), chat_id))

    def set_title(self, chat_id: str, title: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("UPDATE chats SET title = ?, updated_at = ? WHERE id = ?", (title, time.time(), chat_id))

    def touch(self, chat_id: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (time.time(), chat_id))

    def delete(self, chat_id: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))


def make_title(text: str, limit: int = 60) -> str:
    title = " ".join(text.split())
    return title if len(title) <= limit else title[:limit - 1].rstrip() + "…"


class Run:
    def __init__(self):
        self.stop = threading.Event()
        self.done = threading.Event()


class SendBody(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class ResumeBody(BaseModel):
    approved: bool


class CreateChatBody(BaseModel):
    private: bool = False


class ChatSettingsBody(BaseModel):
    private: bool


class MemorySettingsBody(BaseModel):
    enabled: bool


def create_app(db_path: Optional[Path] = None, memory_path: Optional[Path] = None) -> FastAPI:
    core.load_env()  # before reading NEXUS_DB_PATH / NEXUS_MEMORY_PATH / GEMINI_MODEL
    db_path = Path(db_path) if db_path else default_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    saver = SqliteSaver(_connect(db_path))
    saver.setup()
    store = ChatStore(_connect(db_path))
    memory = MemoryStore(Path(memory_path) if memory_path else default_memory_path())
    graph = core.build_app(saver, memory=memory)
    runs: dict[str, Run] = {}
    runs_lock = threading.Lock()

    api = FastAPI(title="Project Nexus", docs_url=None, redoc_url=None, openapi_url=None)
    # Only answer requests addressed to this machine (blocks DNS-rebinding from web pages)
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    api.state.db_path = db_path
    api.state.memory_path = memory.path

    def config_for(chat_id: str) -> dict:
        chat = store.get(chat_id) or {}
        return {"configurable": {"thread_id": chat_id, "chat_id": chat_id,
                                 "chat_title": chat.get("title", ""), "private": bool(chat.get("private"))}}

    def require_chat(chat_id: str) -> dict:
        chat = store.get(chat_id)
        if chat is None:
            raise HTTPException(404, "Chat not found.")
        return chat

    async def claim_run(chat_id: str) -> Run:
        """One run per chat. A new request stops a run that is still winding down (e.g. after Stop)."""
        with runs_lock:
            old = runs.get(chat_id)
        if old is not None and not old.done.is_set():
            old.stop.set()
            await asyncio.to_thread(old.done.wait, 20)
        with runs_lock:
            old = runs.get(chat_id)
            if old is not None and not old.done.is_set():
                raise HTTPException(409, "This chat is still generating. Try again in a moment.")
            run = Run()
            runs[chat_id] = run
        return run

    def sse(chat_id: str, run: Run, graph_input) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        config = config_for(chat_id)

        def push(event):
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def worker():
            status = "complete"
            events = core.stream_events(graph, config, graph_input)
            try:
                for event in events:
                    if run.stop.is_set():
                        status = "stopped"
                        break
                    push(event)
            except Exception as e:
                status = "error"
                print(f"[SERVER] Run failed: {type(e).__name__}")
                push({"type": "error", "message": core.format_error(e)})
            finally:
                events.close()
                try:
                    if status == "complete" and core.pending_approval(graph, config):
                        status = "awaiting_approval"
                    if status == "complete":
                        core.record_turn(graph, memory, config)  # searchable history (skips private chats)
                    store.touch(chat_id)
                except Exception:
                    pass
                run.done.set()
                push({"type": "done", "status": status})
                push(None)

        threading.Thread(target=worker, daemon=True).start()

        async def body():
            try:
                while True:
                    event = await queue.get()
                    if event is None:
                        break
                    yield f"data: {json.dumps(event, default=str)}\n\n"
            finally:
                run.stop.set()  # client went away (Stop button or closed tab)

        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ---------------- API ----------------
    @api.get("/api/config")
    def get_config():
        return {"model": core.model_label(), "fake": core.fake_mode(), "memory_enabled": memory.memory_enabled()}

    @api.get("/api/chats")
    def list_chats():
        return store.list()

    @api.post("/api/chats")
    def create_chat(body: Optional[CreateChatBody] = None):
        return store.create(private=bool(body and body.private))

    @api.patch("/api/chats/{chat_id}")
    def update_chat(chat_id: str, body: ChatSettingsBody):
        require_chat(chat_id)
        store.set_private(chat_id, body.private)
        if body.private:  # a private chat leaves nothing in the searchable history
            memory.delete_chat_history(chat_id)
        return store.get(chat_id)

    @api.get("/api/chats/{chat_id}")
    def get_chat(chat_id: str):
        chat = require_chat(chat_id)
        config = config_for(chat_id)
        pending = core.pending_approval(graph, config)
        messages = graph.get_state(config).values.get("messages", [])
        with runs_lock:
            run = runs.get(chat_id)
        return {**chat, "turns": core.history_turns(messages, pending), "pending_approval": pending,
                "generating": bool(run and not run.done.is_set())}

    @api.delete("/api/chats/{chat_id}")
    async def delete_chat(chat_id: str):
        require_chat(chat_id)
        with runs_lock:
            run = runs.pop(chat_id, None)
        if run is not None:
            run.stop.set()
            await asyncio.to_thread(run.done.wait, 20)
        store.delete(chat_id)
        saver.delete_thread(chat_id)
        memory.delete_chat_history(chat_id)
        return {"ok": True}

    @api.post("/api/chats/{chat_id}/messages")
    async def send_message(chat_id: str, body: SendBody):
        chat = require_chat(chat_id)
        text = body.text.strip()
        if not text:
            raise HTTPException(400, "Message is empty.")
        run = await claim_run(chat_id)
        try:
            config = config_for(chat_id)
            if core.pending_approval(graph, config):
                raise HTTPException(409, "An action is waiting for your approval. Approve or cancel it first.")
            if chat["title"] == DEFAULT_TITLE:
                store.set_title(chat_id, make_title(text))
            graph_input = core.new_turn_input(graph, config, text)
        except BaseException:
            run.done.set()
            raise
        return sse(chat_id, run, graph_input)

    @api.post("/api/chats/{chat_id}/resume")
    async def resume(chat_id: str, body: ResumeBody):
        require_chat(chat_id)
        run = await claim_run(chat_id)
        if not core.pending_approval(graph, config_for(chat_id)):
            run.done.set()
            raise HTTPException(409, "Nothing is waiting for approval in this chat.")
        return sse(chat_id, run, Command(resume={"approved": body.approved}))

    @api.post("/api/chats/{chat_id}/stop")
    def stop(chat_id: str):
        with runs_lock:
            run = runs.get(chat_id)
        if run is not None:
            run.stop.set()
        return {"ok": True}

    # ---------------- Memory ----------------
    @api.get("/api/memory")
    def get_memory():
        return {"enabled": memory.memory_enabled(), "notes": [n.to_dict() for n in memory.list_notes()],
                "stats": memory.stats()}

    @api.put("/api/memory/settings")
    def set_memory_settings(body: MemorySettingsBody):
        memory.set_memory_enabled(body.enabled)
        return {"enabled": memory.memory_enabled()}

    @api.delete("/api/memory/notes/{note_id}")
    def delete_note(note_id: int):
        if not memory.delete_note(note_id):
            raise HTTPException(404, "Note not found.")
        return {"ok": True}

    @api.delete("/api/memory/notes")
    def clear_notes():
        return {"deleted": memory.clear_notes()}

    @api.get("/api/memory/export")
    def export_notes():
        data = {"exported_at": time.time(), "notes": [n.to_dict() for n in memory.list_notes()]}
        return JSONResponse(data, headers={"Content-Disposition": 'attachment; filename="nexus-notes.json"'})

    @api.delete("/api/memory/cache")
    def clear_cache():
        return {"deleted": memory.clear_cache()}

    api.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return api


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("NEXUS_PORT", "8000"))
    application = create_app()
    print(f"Project Nexus web UI: http://{HOST}:{port}")
    print(f"  chats:  {application.state.db_path}")
    print(f"  memory: {application.state.memory_path}")
    uvicorn.run(application, host=HOST, port=port)
