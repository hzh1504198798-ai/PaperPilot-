from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Settings


class Store:
    def __init__(self, db_path: str | Path | None = None):
        self.path = Path(db_path or Settings.db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with closing(self.connect()) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    question TEXT NOT NULL,
                    doc_ids_json TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    output_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'started',
                    created_at TEXT NOT NULL,
                    finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_runs_conversation ON runs(conversation_id, created_at);
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)

    @staticmethod
    def now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def start_run(self, run_id: str, conversation_id: str, mode: str, question: str,
                  doc_ids: list[str], inputs: dict[str, Any]) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO runs(run_id,conversation_id,mode,question,doc_ids_json,input_json,output_json,status,created_at) "
                "VALUES(?,?,?,?,?,?,?,'started',?)",
                (run_id, conversation_id, mode, question, json.dumps(doc_ids),
                 json.dumps(inputs, ensure_ascii=False), "{}", self.now()),
            )

    def finish_run(self, run_id: str, output: dict[str, Any], status: str = "complete") -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "UPDATE runs SET output_json=?,status=?,finished_at=? WHERE run_id=?",
                (json.dumps(output, ensure_ascii=False, default=str), status, self.now(), run_id),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with closing(self.connect()) as connection, connection:
            row = connection.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return self._decode(row) if row else None

    def list_runs(self, conversation_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with closing(self.connect()) as connection, connection:
            rows = connection.execute(
                "SELECT * FROM runs WHERE conversation_id=? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        return [self._decode(row) for row in rows]

    def history(self, conversation_id: str, limit: int = 12) -> list[dict[str, str]]:
        runs = self.list_runs(conversation_id, limit=limit)
        history: list[dict[str, str]] = []
        for run in reversed(runs):
            if run["mode"] != "qa" or run["status"] != "complete":
                continue
            history.append({"role": "user", "content": run["question"]})
            answer = run["output"].get("answer", "")
            if answer:
                history.append({"role": "assistant", "content": answer})
        return history[-limit:]

    def list_conversations(self) -> list[dict[str, Any]]:
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM runs ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
        conversations: dict[str, dict[str, Any]] = {}
        for row in rows:
            run = self._decode(row)
            item = conversations.setdefault(run["conversation_id"], {
                "conversation_id": run["conversation_id"], "title": run["question"],
                "updated_at": run["created_at"], "doc_ids": [], "run_count": 0,
            })
            item["title"] = run["question"] or "新对话"
            item["mode"] = run["mode"]
            item["run_count"] += 1
            item["doc_ids"] = list(dict.fromkeys(item["doc_ids"] + run["doc_ids"]))
        return list(conversations.values())

    def get_cache(self, key: str) -> dict[str, Any] | None:
        with closing(self.connect()) as connection, connection:
            row = connection.execute("SELECT response_json FROM response_cache WHERE cache_key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_cache(self, key: str, response: dict[str, Any]) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO response_cache(cache_key,response_json,created_at) VALUES(?,?,?)",
                (key, json.dumps(response, ensure_ascii=False, default=str), self.now()),
            )

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": row["run_id"], "conversation_id": row["conversation_id"],
            "mode": row["mode"], "question": row["question"],
            "doc_ids": json.loads(row["doc_ids_json"]),
            "inputs": json.loads(row["input_json"]), "output": json.loads(row["output_json"]),
            "status": row["status"], "created_at": row["created_at"],
            "finished_at": row["finished_at"],
        }
