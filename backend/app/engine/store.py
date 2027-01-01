import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from safetensors.torch import load_file, save_file

SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_name(name: str, label: str = "name") -> str:
    if not SAFE_NAME_RE.match(name):
        raise ValueError(
            f"Invalid {label} '{name}'. Use letters, digits, '-' or '_' (max 64 chars)."
        )
    return name


class WorkspaceStore:
    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.branches_dir = root_dir / "branches"
        self.baselines_dir = root_dir / "cache" / "baselines"
        self.db_path = root_dir / "workspace.sqlite"

        self.branches_dir.mkdir(parents=True, exist_ok=True)
        self.baselines_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Opens a SQLite connection, commits/rolls back, and always closes handle (Windows safe)."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS branches (
                    model_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    parent TEXT,
                    message TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (model_id, name)
                );
                CREATE TABLE IF NOT EXISTS presets (
                    id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    branch_name TEXT NOT NULL,
                    prompt TEXT,
                    summary TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS graphs (
                    graph_id TEXT PRIMARY KEY,
                    definition_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS graph_snapshots (
                    graph_id TEXT NOT NULL,
                    snapshot_name TEXT NOT NULL,
                    message TEXT,
                    definition_json TEXT NOT NULL,
                    pinned_branches_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (graph_id, snapshot_name)
                );
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    client TEXT NOT NULL,
                    method TEXT NOT NULL,
                    path TEXT NOT NULL,
                    model_id TEXT,
                    status INTEGER NOT NULL,
                    seconds REAL NOT NULL,
                    request_json TEXT,
                    response_text TEXT
                );
                CREATE TABLE IF NOT EXISTS trace_runs (
                    id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    branch_name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    # -------------------- Single-Model Branches --------------------

    def _branch_path(self, model_id: str, branch_name: str) -> Path:
        validate_name(model_id, "model_id")
        validate_name(branch_name, "branch_name")
        path = self.branches_dir / model_id / branch_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _save_or_unlink(tensors: Dict[str, torch.Tensor], path: Path) -> None:
        if tensors:
            clean = {
                k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()
            }
            save_file(clean, str(path))
        elif path.exists():
            path.unlink()

    def save_branch(
        self,
        model_id: str,
        branch_name: str,
        parent: Optional[str],
        message: str,
        meta: Dict[str, Any],
        deltas: Dict[str, torch.Tensor],
        masks: Dict[str, torch.Tensor],
        extra_conn_weights: Dict[str, torch.Tensor],
        script_lines: List[str],
        precision_backups: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        bdir = self._branch_path(model_id, branch_name)
        created_at = _now_iso()

        self._save_or_unlink(deltas, bdir / "deltas.safetensors")
        self._save_or_unlink(
            {k: v.to(torch.float32) for k, v in masks.items()},
            bdir / "masks.safetensors",
        )
        self._save_or_unlink(extra_conn_weights, bdir / "extra_connections.safetensors")

        self._save_or_unlink(precision_backups or {}, bdir / "fp32_backups.safetensors")

        script_path = bdir / "session_surgery.py"
        script_path.write_text(
            "\n".join(script_lines) + ("\n" if script_lines else ""),
            encoding="utf-8",
        )

        meta_out = {
            **meta,
            "branch": branch_name,
            "parent": parent,
            "message": message,
            "created_at": created_at,
            "delta_tensor_keys": sorted(deltas.keys()),
            "mask_tensor_keys": sorted(masks.keys()),
            "extra_conn_weight_keys": sorted(extra_conn_weights.keys()),
        }
        (bdir / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

        with self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO branches (model_id, name, parent, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (model_id, branch_name, parent, message, created_at),
            )
        return meta_out

    def load_branch(
        self, model_id: str, branch_name: str
    ) -> Tuple[
        Dict[str, Any],
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor],
        List[str],
    ]:
        validate_name(model_id, "model_id")
        validate_name(branch_name, "branch_name")
        bdir = self.branches_dir / model_id / branch_name
        meta_path = bdir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Branch '{branch_name}' not found for model '{model_id}'."
            )

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        deltas_path = bdir / "deltas.safetensors"
        masks_path = bdir / "masks.safetensors"
        extra_path = bdir / "extra_connections.safetensors"
        script_path = bdir / "session_surgery.py"

        deltas = load_file(str(deltas_path)) if deltas_path.exists() else {}
        masks = load_file(str(masks_path)) if masks_path.exists() else {}
        extra_weights = load_file(str(extra_path)) if extra_path.exists() else {}
        script_lines = (
            script_path.read_text(encoding="utf-8").splitlines()
            if script_path.exists()
            else []
        )
        backups_path = bdir / "fp32_backups.safetensors"
        backups = load_file(str(backups_path)) if backups_path.exists() else {}
        return meta, deltas, masks, extra_weights, backups, script_lines

    def list_branches(self, model_id: str) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT name, parent, message, created_at
                FROM branches WHERE model_id = ? ORDER BY created_at ASC
                """,
                (model_id,),
            ).fetchall()
        out = []
        for r in rows:
            bdir = self.branches_dir / model_id / r["name"]
            meta_file = bdir / "meta.json"
            delta_bytes = (
                (bdir / "deltas.safetensors").stat().st_size
                if (bdir / "deltas.safetensors").exists()
                else 0
            )
            slices_count, extra_conns = 0, 0
            if meta_file.exists():
                m = json.loads(meta_file.read_text(encoding="utf-8"))
                slices_count = len(m.get("slices", []))
                extra_conns = len(m.get("extra_connections", []))
            out.append(
                {
                    "name": r["name"],
                    "parent": r["parent"],
                    "message": r["message"],
                    "created_at": r["created_at"],
                    "delta_bytes": delta_bytes,
                    "slices_count": slices_count,
                    "extra_connections_count": extra_conns,
                }
            )
        return out

    # -------------------- Presets & Evals --------------------

    def save_preset(
        self, model_id: str, name: str, description: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        preset_id = str(uuid.uuid4())[:8]
        created_at = _now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO presets (id, model_id, name, description, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (preset_id, model_id, name, description, json.dumps(payload), created_at),
            )
        return {
            "id": preset_id,
            "model_id": model_id,
            "name": name,
            "description": description,
            "created_at": created_at,
            "payload": payload,
        }

    def list_presets(self, model_id: str) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, name, description, payload_json, created_at
                FROM presets WHERE model_id = ? ORDER BY created_at DESC
                """,
                (model_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "name": r["name"],
                "description": r["description"],
                "payload": json.loads(r["payload_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_preset(self, preset_id: str) -> Dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id, model_id, name, description, payload_json, created_at FROM presets WHERE id = ?",
                (preset_id,),
            ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Preset '{preset_id}' not found.")
        return {
            "id": row["id"],
            "model_id": row["model_id"],
            "name": row["name"],
            "description": row["description"],
            "payload": json.loads(row["payload_json"]),
            "created_at": row["created_at"],
        }

    def delete_preset(self, preset_id: str) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM presets WHERE id = ?", (preset_id,))

    def log_eval(
        self,
        model_id: str,
        branch_name: str,
        prompt: Optional[str],
        summary: str,
        metrics: Dict[str, Any],
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (id, model_id, branch_name, prompt, summary, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4())[:10],
                    model_id,
                    branch_name,
                    prompt,
                    summary,
                    json.dumps(metrics),
                    _now_iso(),
                ),
            )

    # -------------------- Phase 2: Trace Run History --------------------

    def log_experiment(self, client: str, method: str, path: str, model_id: Optional[str], status: int,
                       seconds: float, request_text: str, response_text: str) -> None:
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO experiments (created_at, client, method, path, model_id, status, seconds, request_json,"
                " response_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (_now_iso(), client, method, path, model_id, status, round(seconds, 3), request_text, response_text),
            )

    def list_experiments(self, model_id: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT id, created_at, client, method, path, model_id, status, seconds, request_json, response_text"
                " FROM experiments WHERE (? IS NULL OR model_id = ?) ORDER BY id DESC LIMIT ?",
                (model_id, model_id, int(limit)),
            ).fetchall()
        keys = ("id", "created_at", "client", "method", "path", "model_id", "status", "seconds", "request", "response")
        return [dict(zip(keys, r)) for r in rows][::-1]

    def save_trace_run(
        self,
        model_id: str,
        branch_name: str,
        kind: str,
        title: str,
        summary: str,
        metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        run_id = str(uuid.uuid4())[:10]
        created_at = _now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO trace_runs (id, model_id, branch_name, kind, title, summary, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    model_id,
                    branch_name,
                    kind,
                    title,
                    summary,
                    json.dumps(metrics),
                    created_at,
                ),
            )
        return {
            "id": run_id,
            "model_id": model_id,
            "branch_name": branch_name,
            "kind": kind,
            "title": title,
            "summary": summary,
            "metrics": metrics,
            "created_at": created_at,
        }

    def list_trace_runs(self, model_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, model_id, branch_name, kind, title, summary, metrics_json, created_at
                FROM trace_runs WHERE model_id = ? ORDER BY created_at DESC LIMIT ?
                """,
                (model_id, limit),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "model_id": r["model_id"],
                "branch_name": r["branch_name"],
                "kind": r["kind"],
                "title": r["title"],
                "summary": r["summary"],
                "metrics": json.loads(r["metrics_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_trace_run(self, run_id: str) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM trace_runs WHERE id = ?", (run_id,))

    # -------------------- Multi-Model Graphs & Snapshots --------------------

    def save_graph_definition(self, graph_id: str, definition: Dict[str, Any]) -> None:
        validate_name(graph_id, "graph_id")
        with self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO graphs (graph_id, definition_json, updated_at)
                VALUES (?, ?, ?)
                """,
                (graph_id, json.dumps(definition), _now_iso()),
            )

    def load_all_graphs(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT definition_json FROM graphs").fetchall()
        return [json.loads(r["definition_json"]) for r in rows]

    def delete_graph(self, graph_id: str) -> None:
        validate_name(graph_id, "graph_id")
        with self._connection() as conn:
            conn.execute("DELETE FROM graph_snapshots WHERE graph_id = ?", (graph_id,))
            conn.execute("DELETE FROM graphs WHERE graph_id = ?", (graph_id,))

    def save_graph_snapshot(
        self,
        graph_id: str,
        snapshot_name: str,
        message: str,
        definition: Dict[str, Any],
        pinned_branches: Dict[str, str],
    ) -> Dict[str, Any]:
        validate_name(graph_id, "graph_id")
        validate_name(snapshot_name, "snapshot_name")
        created_at = _now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO graph_snapshots
                    (graph_id, snapshot_name, message, definition_json, pinned_branches_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    graph_id,
                    snapshot_name,
                    message,
                    json.dumps(definition),
                    json.dumps(pinned_branches),
                    created_at,
                ),
            )
        return {
            "graph_id": graph_id,
            "snapshot_name": snapshot_name,
            "message": message,
            "pinned_branches": pinned_branches,
            "created_at": created_at,
        }

    def list_graph_snapshots(self, graph_id: str) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT snapshot_name, message, pinned_branches_json, created_at
                FROM graph_snapshots WHERE graph_id = ? ORDER BY created_at ASC
                """,
                (graph_id,),
            ).fetchall()
        return [
            {
                "snapshot_name": r["snapshot_name"],
                "message": r["message"],
                "pinned_branches": json.loads(r["pinned_branches_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def load_graph_snapshot(self, graph_id: str, snapshot_name: str) -> Dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT definition_json, pinned_branches_json, message, created_at
                FROM graph_snapshots WHERE graph_id = ? AND snapshot_name = ?
                """,
                (graph_id, snapshot_name),
            ).fetchone()
        if row is None:
            raise FileNotFoundError(
                f"Snapshot '{snapshot_name}' not found for graph '{graph_id}'."
            )
        return {
            "graph_id": graph_id,
            "snapshot_name": snapshot_name,
            "message": row["message"],
            "created_at": row["created_at"],
            "definition": json.loads(row["definition_json"]),
            "pinned_branches": json.loads(row["pinned_branches_json"]),
        }
