from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Literal
from uuid import uuid4


ROOT_DIR = Path(__file__).resolve().parents[2]
JOBS_DIR = ROOT_DIR / "data" / "jobs"
JOB_LOCK = Lock()
ACTIVE_JOB_IDS: set[str] = set()

JobKind = Literal["generate", "confirm_assets", "generate_asset_image", "continue_images"]
JobStatus = Literal["running", "succeeded", "failed"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_job_id(job_id: str) -> str:
    safe_id = "".join(character for character in job_id if character.isalnum() or character in {"-", "_"})[:80]
    return safe_id or "unknown"


def job_path(job_id: str) -> Path:
    return JOBS_DIR / f"{safe_job_id(job_id)}.json"


def new_job_id() -> str:
    return f"job_{uuid4().hex}"


def read_job(job_id: str) -> dict[str, Any] | None:
    path = job_path(job_id)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def write_job(record: dict[str, Any]) -> dict[str, Any]:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    path = job_path(str(record.get("job_id") or "unknown"))
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)
    return record


def start_job(
    *,
    result_id: str,
    kind: JobKind,
    target_asset_key: str = "",
    message: str = "",
) -> dict[str, Any]:
    now = utc_now_iso()
    record = {
        "job_id": new_job_id(),
        "result_id": result_id,
        "kind": kind,
        "target_asset_key": target_asset_key,
        "status": "running",
        "message": message,
        "created_at": now,
        "updated_at": now,
        "finished_at": "",
        "result_revision": 0,
        "error": "",
    }
    with JOB_LOCK:
        ACTIVE_JOB_IDS.add(record["job_id"])
        return write_job(record)


def update_job(
    job_id: str,
    *,
    status: JobStatus | None = None,
    message: str | None = None,
    result_revision: int | None = None,
    error: str | None = None,
) -> dict[str, Any] | None:
    now = utc_now_iso()
    with JOB_LOCK:
        record = read_job(job_id)
        if not record:
            return None
        if status:
            record["status"] = status
            if status in {"succeeded", "failed"}:
                record["finished_at"] = now
                ACTIVE_JOB_IDS.discard(job_id)
        if message is not None:
            record["message"] = message
        if result_revision is not None:
            record["result_revision"] = result_revision
        if error is not None:
            record["error"] = error
        record["updated_at"] = now
        return write_job(record)


def complete_job(job_id: str, *, message: str = "", result_revision: int = 0) -> None:
    update_job(job_id, status="succeeded", message=message, result_revision=result_revision)


def fail_job(job_id: str, *, message: str, result_revision: int = 0) -> None:
    update_job(job_id, status="failed", message=message, result_revision=result_revision, error=message)


def get_job(job_id: str) -> dict[str, Any] | None:
    with JOB_LOCK:
        record = read_job(job_id)
        if not record:
            return None
        if record.get("status") == "running" and job_id not in ACTIVE_JOB_IDS:
            # A persisted running job without an in-process worker can only happen after reload/restart.
            # Mark it failed so clients do not wait forever.
            record["status"] = "failed"
            record["message"] = f"后端服务重启或任务线程丢失，任务已停止：{record.get('message') or record.get('kind')}"
            record["error"] = record["message"]
            record["updated_at"] = utc_now_iso()
            record["finished_at"] = record["updated_at"]
            write_job(record)
        return record


def get_job_live(job_id: str) -> dict[str, Any] | None:
    with JOB_LOCK:
        return read_job(job_id)
