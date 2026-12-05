"""nexus_memory: local persistent memory for an AI agent, in one SQLite file.

Three independent parts, all measurable through stats():

  Notes    - short things the user told the agent (fact / preference / project),
             full-text searchable (SQLite FTS5), with a secret filter and a
             "did the user actually say this?" check against prompt injection.
  Cache    - tool-result cache keyed by tool name + normalized arguments, with
             per-tool TTLs, LRU eviction (entry and byte caps) and counters.
  History  - full-text index of past turns (user message, final answer, tools used).

No dependencies beyond the standard library. Thread-safe (one connection + lock).
Nothing here talks to the network.

Single-user by design. If a multi-user ("public") mode is ever added, every table
needs a user/visitor id and memory must be off by default for visitors.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

NOTE_KINDS = ("fact", "preference", "project")
MAX_NOTE_CHARS = 500

# Default TTLs (seconds) for cacheable tools. Override with NEXUS_CACHE_TTL_<TOOL_NAME_UPPER>.
DEFAULT_TTLS = {
    "news_headlines": 15 * 60,
    "duckduckgo_search": 6 * 60 * 60,
    "pypi_package_info": 60 * 60,
}
DEFAULT_MAX_ENTRIES = 5000
DEFAULT_MAX_BYTES = 200 * 1024 * 1024

# Results that must never be cached (errors, blocks, empty results).
UNCACHEABLE_PREFIXES = (
    "error", "could not", "no results", "no news headlines", "search provider blocked",
    "no package named", "failed", "sandbox network failure",
)

_STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have how i i'm im in is it
its it's me my of on or our please remember forget note that the their them then there these this to
was we were what when where which who why will with would you your user user's users prefers prefer
likes like wants want is am called named name s t about also just so
""".split())


def default_memory_path() -> Path:
    """NEXUS_MEMORY_PATH, else %LOCALAPPDATA%\\Nexus\\memory.db (outside OneDrive)."""
    if os.getenv("NEXUS_MEMORY_PATH"):
        return Path(os.environ["NEXUS_MEMORY_PATH"])
    if os.getenv("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "Nexus" / "memory.db"
    return Path.home() / ".local" / "share" / "nexus" / "memory.db"


# ---------------------------------------------------------------- secrets
_SECRET_PATTERNS = [
    ("an API key", re.compile(r"AIza[0-9A-Za-z_\-]{20,}")),
    ("an API key", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}")),
    ("an API key", re.compile(r"\be2b_[A-Za-z0-9]{16,}")),
    ("an access token", re.compile(r"\b(ghp|gho|github_pat|xox[abpr]|glpat)[-_][A-Za-z0-9_\-]{10,}")),
    ("a private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("a password", re.compile(r"\b(password|passwd|passcode|pwd|pin|otp)\b\s*(is|was|=|:)?\s*\S+", re.I)),
]
_ID_PATTERNS = [  # checked after card numbers, so a card is not reported as an ID
    ("an ID number", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),                  # US SSN
    ("an ID number", re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")),      # Aadhaar
    ("an ID number", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),                  # PAN
    ("an ID number", re.compile(r"\bpassport\b.*\b[A-Z]\d{7}\b", re.I)),
]
_LONG_TOKEN = re.compile(r"[A-Za-z0-9_\-+/=]{32,}")
_CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def find_secret(text: str) -> Optional[str]:
    """Return what kind of secret `text` seems to contain, or None."""
    for kind, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return kind
    for token in _LONG_TOKEN.findall(text):
        if re.search(r"[A-Za-z]", token) and re.search(r"\d", token):
            return "a long random token"
    for cand in _CARD_CANDIDATE.findall(text):
        digits = re.sub(r"\D", "", cand)
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            return "a card number"
    for kind, pattern in _ID_PATTERNS:
        if pattern.search(text):
            return kind
    return None


# ---------------------------------------------------------------- text helpers
def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w]


def content_words(text: str) -> set[str]:
    return {w for w in _words(text) if w not in _STOPWORDS and len(w) > 1}


def fts_query(text: str, max_terms: int = 12) -> str:
    """Turn free text into a safe FTS5 OR-query of quoted terms ('' if nothing usable)."""
    terms, seen = [], set()
    for w in _words(text):
        if w in _STOPWORDS or len(w) < 2 or w in seen:
            continue
        seen.add(w)
        terms.append(f'"{w}"')
        if len(terms) >= max_terms:
            break
    return " OR ".join(terms)


def normalize_args(args: dict) -> str:
    """Stable cache key part: strings lowercased, trimmed, whitespace collapsed; 'fresh' ignored."""
    clean = {}
    for k, v in sorted((args or {}).items()):
        if k == "fresh":
            continue
        if isinstance(v, str):
            v = " ".join(v.lower().split())
        clean[k] = v
    return json.dumps(clean, sort_keys=True, ensure_ascii=False)


def format_age(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return "less than a minute ago"
    if seconds < 3600:
        m = seconds // 60
        return f"{m} minute{'s' if m != 1 else ''} ago"
    if seconds < 86400:
        h = seconds // 3600
        return f"{h} hour{'s' if h != 1 else ''} ago"
    d = seconds // 86400
    return f"{d} day{'s' if d != 1 else ''} ago"


# ---------------------------------------------------------------- data classes
@dataclass
class Note:
    id: int
    text: str
    kind: str
    created_at: float
    source_chat_id: Optional[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CacheHit:
    result: str
    fetched_at: float
    age_seconds: float
    hits: int


class NoteRejected(ValueError):
    """A note was refused (secret, not said by the user, empty...). str(e) is user-facing."""


# ---------------------------------------------------------------- store
class MemoryStore:
    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.time,
                 max_cache_entries: int = DEFAULT_MAX_ENTRIES, max_cache_bytes: int = DEFAULT_MAX_BYTES):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.max_cache_entries = max_cache_entries
        self.max_cache_bytes = max_cache_bytes
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        if str(path) != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._create()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _create(self) -> None:
        with self._lock, self._db:
            self._db.executescript("""
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                kind TEXT NOT NULL,
                created_at REAL NOT NULL,
                source_chat_id TEXT);
            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                text, content='notes', content_rowid='id', tokenize='porter unicode61');
            CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
                INSERT INTO notes_fts(rowid, text) VALUES (new.id, new.text); END;
            CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
                INSERT INTO notes_fts(notes_fts, rowid, text) VALUES ('delete', old.id, old.text); END;

            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                tool TEXT NOT NULL,
                args TEXT NOT NULL,
                result TEXT NOT NULL,
                fetched_at REAL NOT NULL,
                last_used REAL NOT NULL,
                hits INTEGER NOT NULL DEFAULT 0,
                bytes INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS cache_lru ON cache(last_used);

            CREATE VIRTUAL TABLE IF NOT EXISTS history USING fts5(
                chat_id UNINDEXED, chat_title, user_text, answer, tools, ts UNINDEXED,
                tokenize='porter unicode61');

            CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)

    # ------------------------------------------------------------ settings
    def memory_enabled(self) -> bool:
        with self._lock:
            row = self._db.execute("SELECT value FROM settings WHERE name='memory_enabled'").fetchone()
        return row is None or row["value"] == "1"

    def set_memory_enabled(self, enabled: bool) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT INTO settings VALUES ('memory_enabled', ?) "
                             "ON CONFLICT(name) DO UPDATE SET value=excluded.value", ("1" if enabled else "0",))

    def _bump(self, name: str, by: int = 1) -> None:
        self._db.execute("INSERT INTO counters VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET value=value+?",
                         (name, by, by))

    def _counter(self, name: str) -> int:
        row = self._db.execute("SELECT value FROM counters WHERE name=?", (name,)).fetchone()
        return row["value"] if row else 0

    # ------------------------------------------------------------ notes
    def add_note(self, text: str, kind: str = "fact", *, source_chat_id: Optional[str] = None,
                 user_messages: Optional[Iterable[str]] = None) -> Note:
        """Save a note. Raises NoteRejected with a user-facing reason.

        If user_messages is given, most of the note's content words must appear in what
        the user actually wrote (blocks saving web/tool text or the model's own guesses)."""
        text = " ".join((text or "").split())
        if not text:
            raise NoteRejected("Nothing to remember.")
        if len(text) > MAX_NOTE_CHARS:
            raise NoteRejected(f"That note is too long (over {MAX_NOTE_CHARS} characters). Please shorten it.")
        secret = find_secret(text)
        if secret:
            with self._lock, self._db:
                self._bump("notes_refused_secret")
            raise NoteRejected(f"Not saved: it looks like {secret}, and Nexus never stores secrets.")
        if user_messages is not None and not self.said_by_user(text, user_messages):
            with self._lock, self._db:
                self._bump("notes_refused_not_user")
            raise NoteRejected("Not saved: notes may only contain what the user said in their own messages.")
        kind = kind if kind in NOTE_KINDS else "fact"
        with self._lock, self._db:
            dup = self._db.execute("SELECT * FROM notes WHERE lower(text)=lower(?)", (text,)).fetchone()
            if dup:
                return self._note(dup)
            cur = self._db.execute("INSERT INTO notes(text, kind, created_at, source_chat_id) VALUES (?,?,?,?)",
                                   (text, kind, self.clock(), source_chat_id))
            row = self._db.execute("SELECT * FROM notes WHERE id=?", (cur.lastrowid,)).fetchone()
        return self._note(row)

    @staticmethod
    def said_by_user(note: str, user_messages: Iterable[str], min_overlap: float = 0.6) -> bool:
        wanted = content_words(note)
        if not wanted:
            return False
        said = set()
        for m in user_messages:
            said |= set(_words(m))
        return len(wanted & said) / len(wanted) >= min_overlap

    def list_notes(self) -> list[Note]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM notes ORDER BY created_at DESC, id DESC").fetchall()
        return [self._note(r) for r in rows]

    def delete_note(self, note_id: int) -> bool:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM notes WHERE id=?", (note_id,)).rowcount > 0

    def clear_notes(self) -> int:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM notes").rowcount

    def search_notes(self, query: str, limit: int = 20) -> list[Note]:
        q = fts_query(query)
        if not q:
            return []
        with self._lock:
            rows = self._db.execute(
                "SELECT notes.* FROM notes_fts JOIN notes ON notes.id = notes_fts.rowid "
                "WHERE notes_fts MATCH ? ORDER BY bm25(notes_fts) LIMIT ?", (q, limit)).fetchall()
        return [self._note(r) for r in rows]

    def forget(self, query: str) -> list[Note]:
        """Delete notes matching `query` (all its content words must match). Returns what was deleted."""
        words = content_words(query)
        if not words:
            return []
        matched = [n for n in self.search_notes(query, limit=50) if words <= content_words(n.text)]
        if not matched:  # fall back to the best single match when no note has every word
            best = self.search_notes(query, limit=1)
            matched = best if best and len(words & content_words(best[0].text)) / len(words) >= 0.5 else []
        with self._lock, self._db:
            for n in matched:
                self._db.execute("DELETE FROM notes WHERE id=?", (n.id,))
        return matched

    def relevant_notes(self, query: str, *, recent: int = 5, limit: int = 20, max_chars: int = 1500) -> list[Note]:
        """Notes for a prompt: FTS matches for `query` plus the `recent` newest notes,
        capped at `limit` notes and `max_chars` characters.

        Priority when the caps bite: the best match, then the newest notes, then the other matches.
        Returned order: matches by relevance first, then the remaining newest notes."""
        with self._lock:
            newest = [self._note(r) for r in self._db.execute(
                "SELECT * FROM notes ORDER BY created_at DESC, id DESC LIMIT ?", (recent,)).fetchall()]
        matches = self.search_notes(query, limit=limit)
        picked: dict[int, Note] = {}
        used = 0
        for note in matches[:1] + newest + matches[1:]:
            if note.id in picked or len(picked) >= limit or used + len(note.text) > max_chars:
                continue
            picked[note.id] = note
            used += len(note.text)
        rank = {n.id: i for i, n in enumerate(matches)}
        return sorted(picked.values(), key=lambda n: (rank.get(n.id, len(rank)), -n.created_at))

    @staticmethod
    def _note(row) -> Note:
        return Note(id=row["id"], text=row["text"], kind=row["kind"], created_at=row["created_at"],
                    source_chat_id=row["source_chat_id"])

    # ------------------------------------------------------------ cache
    @staticmethod
    def ttl_for(tool: str) -> Optional[int]:
        """TTL in seconds for a cacheable tool, or None if the tool is never cached."""
        if tool not in DEFAULT_TTLS:
            return None
        env = os.getenv(f"NEXUS_CACHE_TTL_{tool.upper()}")
        if env:
            try:
                return max(0, int(env))
            except ValueError:
                pass
        return DEFAULT_TTLS[tool]

    @staticmethod
    def cache_key(tool: str, args: dict) -> str:
        return hashlib.sha256(f"{tool}\n{normalize_args(args)}".encode()).hexdigest()

    @staticmethod
    def is_cacheable_result(result: str) -> bool:
        head = (result or "").strip().lower()
        return bool(head) and not head.startswith(UNCACHEABLE_PREFIXES)

    def cache_get(self, tool: str, args: dict) -> Optional[CacheHit]:
        ttl = self.ttl_for(tool)
        if ttl is None:
            return None
        key, now = self.cache_key(tool, args), self.clock()
        with self._lock, self._db:
            row = self._db.execute("SELECT * FROM cache WHERE key=?", (key,)).fetchone()
            if row is None:
                self._bump("cache_misses")
                return None
            if now - row["fetched_at"] > ttl:
                self._db.execute("DELETE FROM cache WHERE key=?", (key,))
                self._bump("cache_misses")
                self._bump("cache_expired")
                return None
            self._db.execute("UPDATE cache SET hits=hits+1, last_used=? WHERE key=?", (now, key))
            self._bump("cache_hits")
            self._bump("cache_chars_saved", len(row["result"]))
            return CacheHit(result=row["result"], fetched_at=row["fetched_at"],
                            age_seconds=now - row["fetched_at"], hits=row["hits"] + 1)

    def cache_put(self, tool: str, args: dict, result: str) -> bool:
        """Store a result. Returns False (and stores nothing) for never-cache tools and error/empty results."""
        if self.ttl_for(tool) is None or not self.is_cacheable_result(result):
            return False
        key, now, size = self.cache_key(tool, args), self.clock(), len(result.encode("utf-8"))
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO cache(key, tool, args, result, fetched_at, last_used, hits, bytes) "
                "VALUES (?,?,?,?,?,?,0,?) ON CONFLICT(key) DO UPDATE SET result=excluded.result, "
                "fetched_at=excluded.fetched_at, last_used=excluded.last_used, bytes=excluded.bytes",
                (key, tool, normalize_args(args), result, now, now, size))
            self._evict()
        return True

    def _evict(self) -> None:
        count, total = self._db.execute("SELECT count(*), coalesce(sum(bytes),0) FROM cache").fetchone()
        while count > self.max_cache_entries or total > self.max_cache_bytes:
            row = self._db.execute("SELECT key, bytes FROM cache ORDER BY last_used ASC LIMIT 1").fetchone()
            if row is None:
                break
            self._db.execute("DELETE FROM cache WHERE key=?", (row["key"],))
            self._bump("cache_evictions")
            count, total = count - 1, total - row["bytes"]

    def clear_cache(self) -> int:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM cache").rowcount

    # ------------------------------------------------------------ history
    def index_turn(self, chat_id: str, chat_title: str, user_text: str, answer: str,
                   tools: Iterable[str] = (), ts: Optional[float] = None) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT INTO history(chat_id, chat_title, user_text, answer, tools, ts) "
                             "VALUES (?,?,?,?,?,?)",
                             (chat_id, chat_title or "", user_text or "", answer or "",
                              " ".join(dict.fromkeys(tools)), ts if ts is not None else self.clock()))

    def search_history(self, query: str, limit: int = 5) -> list[dict]:
        q = fts_query(query)
        if not q:
            return []
        with self._lock:
            rows = self._db.execute(
                "SELECT chat_id, chat_title, user_text, answer, tools, ts FROM history "
                "WHERE history MATCH ? ORDER BY bm25(history) LIMIT ?", (q, limit)).fetchall()
        return [dict(r) for r in rows]

    def delete_chat_history(self, chat_id: str) -> int:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM history WHERE chat_id=?", (chat_id,)).rowcount

    # ------------------------------------------------------------ stats
    def stats(self) -> dict:
        with self._lock:
            entries, size = self._db.execute("SELECT count(*), coalesce(sum(bytes),0) FROM cache").fetchone()
            notes = self._db.execute("SELECT count(*) FROM notes").fetchone()[0]
            turns = self._db.execute("SELECT count(*) FROM history").fetchone()[0]
            hits, misses = self._counter("cache_hits"), self._counter("cache_misses")
            return {
                "notes": notes,
                "history_turns": turns,
                "cache": {
                    "entries": entries, "bytes": size, "hits": hits, "misses": misses,
                    "hit_rate": round(hits / (hits + misses), 4) if hits + misses else 0.0,
                    "chars_saved": self._counter("cache_chars_saved"),
                    "evictions": self._counter("cache_evictions"),
                    "expired": self._counter("cache_expired"),
                    "max_entries": self.max_cache_entries, "max_bytes": self.max_cache_bytes,
                },
                "refused": {"secret": self._counter("notes_refused_secret"),
                            "not_said_by_user": self._counter("notes_refused_not_user")},
            }
