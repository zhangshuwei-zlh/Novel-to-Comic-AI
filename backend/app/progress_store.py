from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from .schemas import JobProgress


ROOT_DIR = Path(__file__).resolve().parents[2]
PROGRESS_DIR = ROOT_DIR / "data" / "progress"
MAX_PROGRESS_RECORDS = 30

PROGRESS_LOCK = Lock()
PROGRESS_BY_ID: dict[str, dict[str, Any]] = {}
LATEST_REQUEST_ID: str | None = None

STAGE_NAMES = {
    "received": "收到请求",
    "clean_text": "文本清洗",
    "resolve_mentions": "模糊指代处理",
    "llm_pipeline": "LLM结构化解析",
    "llm_resolve": "LLM指代消解",
    "llm_assets": "LLM基础资产识别",
    "conversation_asset_registry": "对话资产库合并",
    "llm_story_plan": "LLM漫画主线规划",
    "llm_panels": "LLM分镜拆解",
    "parse_llm_payload": "结构化结果解析",
    "asset_reference_images": "基础资产参考图",
    "character_reference_images": "角色全身定妆图",
    "image_generation": "分镜图片生成",
    "awaiting_image_confirmation": "等待图片生成确认",
    "paginate": "漫画分页",
    "completed": "生成完成",
    "failed": "生成失败",
    "conversation_memory_load": "对话记忆读取",
    "conversation_memory_update": "对话记忆更新",
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def safe_request_id(request_id: str) -> str:
    safe_id = "".join(character for character in request_id if character.isalnum() or character in {"-", "_"})[:80]
    return safe_id or "unknown"


def progress_path(request_id: str) -> Path:
    return PROGRESS_DIR / f"{safe_request_id(request_id)}.json"


def record_payload(record: dict[str, Any]) -> dict[str, Any]:
    return {
        **record,
        "started_at": record["started_at"].isoformat(),
        "updated_at": record["updated_at"].isoformat(),
        "finished_at": record["finished_at"].isoformat() if record.get("finished_at") else None,
    }


def record_from_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        started_at = datetime.fromisoformat(str(payload["started_at"]))
        updated_at = datetime.fromisoformat(str(payload["updated_at"]))
        finished_raw = payload.get("finished_at")
        finished_at = datetime.fromisoformat(str(finished_raw)) if finished_raw else None
        return {
            "request_id": str(payload["request_id"]),
            "status": payload["status"],
            "stage_key": str(payload["stage_key"]),
            "stage_name": str(payload.get("stage_name") or STAGE_NAMES.get(str(payload["stage_key"]), str(payload["stage_key"]))),
            "detail": str(payload.get("detail") or ""),
            "started_at": started_at,
            "updated_at": updated_at,
            "finished_at": finished_at,
        }
    except Exception:
        return None


def write_progress_record(record: dict[str, Any]) -> None:
    try:
        PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
        path = progress_path(record["request_id"])
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(record_payload(record), ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(path)
    except OSError:
        pass


def load_progress_record_from_disk(request_id: str) -> dict[str, Any] | None:
    path = progress_path(request_id)
    if not path.exists():
        return None
    try:
        record = record_from_payload(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return None
    if not record:
        return None
    if record["status"] == "running":
        now = utc_now()
        record = {
            **record,
            "status": "failed",
            "detail": f"后端服务重启或任务线程丢失，已停止恢复中的运行状态：{record['detail']}",
            "updated_at": now,
            "finished_at": now,
        }
        write_progress_record(record)
    return record


def progress_response(record: dict[str, Any]) -> JobProgress:
    started_at: datetime = record["started_at"]
    updated_at: datetime = record["updated_at"]
    finished_at: datetime | None = record.get("finished_at")
    elapsed_to = finished_at or updated_at
    return JobProgress(
        request_id=record["request_id"],
        status=record["status"],
        stage_key=record["stage_key"],
        stage_name=record["stage_name"],
        detail=record["detail"],
        started_at=started_at.isoformat(),
        updated_at=updated_at.isoformat(),
        finished_at=finished_at.isoformat() if finished_at else None,
        elapsed_seconds=round((elapsed_to - started_at).total_seconds(), 1),
    )


def prune_progress_locked() -> None:
    if len(PROGRESS_BY_ID) <= MAX_PROGRESS_RECORDS:
        return
    sorted_ids = sorted(PROGRESS_BY_ID, key=lambda key: PROGRESS_BY_ID[key]["started_at"])
    for request_id in sorted_ids[: len(PROGRESS_BY_ID) - MAX_PROGRESS_RECORDS]:
        PROGRESS_BY_ID.pop(request_id, None)


def set_progress(
    request_id: str,
    stage_key: str,
    detail: str,
    status: Literal["running", "done", "failed"] = "running",
) -> JobProgress:
    global LATEST_REQUEST_ID

    now = utc_now()
    stage_name = STAGE_NAMES.get(stage_key, stage_key)
    with PROGRESS_LOCK:
        existing = PROGRESS_BY_ID.get(request_id)
        started_at = existing["started_at"] if existing else now
        record = {
            "request_id": request_id,
            "status": status,
            "stage_key": stage_key,
            "stage_name": stage_name,
            "detail": detail,
            "started_at": started_at,
            "updated_at": now,
            "finished_at": now if status in {"done", "failed"} else None,
        }
        PROGRESS_BY_ID[request_id] = record
        LATEST_REQUEST_ID = request_id
        prune_progress_locked()

    write_progress_record(record)
    progress = progress_response(record)
    print(f"[progress] {request_id} {status} {stage_key} - {detail}", flush=True)
    return progress


def get_progress(request_id: str) -> JobProgress | None:
    with PROGRESS_LOCK:
        record = PROGRESS_BY_ID.get(request_id)
        if record:
            return progress_response(record)
    record = load_progress_record_from_disk(request_id)
    if not record:
        return None
    with PROGRESS_LOCK:
        PROGRESS_BY_ID[request_id] = record
        prune_progress_locked()
        return progress_response(record)


def get_latest_progress() -> JobProgress | None:
    with PROGRESS_LOCK:
        if not LATEST_REQUEST_ID:
            return None
        record = PROGRESS_BY_ID.get(LATEST_REQUEST_ID)
        if not record:
            return None
        return progress_response(record)
