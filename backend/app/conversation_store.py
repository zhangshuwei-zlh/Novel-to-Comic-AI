from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

from .result_store import load_result_from_disk
from .schemas import ConversationMemory


ROOT_DIR = Path(__file__).resolve().parents[2]
CONVERSATIONS_DIR = ROOT_DIR / "data" / "conversations"
CONVERSATION_LOCK = Lock()
MAX_STORY_SUMMARY_CHARS = 1400
MAX_SEGMENT_BRIEF_CHARS = 80


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_conversation_id(conversation_id: str) -> str:
    return "".join(character for character in conversation_id if character.isalnum() or character in {"-", "_"})[:80]


def new_conversation_id() -> str:
    return f"conv_{uuid4().hex}"


def conversation_path(conversation_id: str) -> Path:
    safe_id = safe_conversation_id(conversation_id)
    if not safe_id:
        safe_id = new_conversation_id()
    return CONVERSATIONS_DIR / f"{safe_id}.json"


def _load_conversation_memory_unlocked(conversation_id: str) -> ConversationMemory | None:
    path = conversation_path(conversation_id)
    if not path.exists():
        return None
    try:
        return ConversationMemory.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return None


def load_conversation_memory(conversation_id: str) -> ConversationMemory | None:
    with CONVERSATION_LOCK:
        return _load_conversation_memory_unlocked(conversation_id)


def _write_conversation_memory_unlocked(memory: ConversationMemory) -> ConversationMemory:
    CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = conversation_path(memory.conversation_id)
    path.write_text(memory.model_dump_json(indent=2), encoding="utf-8")
    return memory


def begin_conversation_segment(
    conversation_id: str | None,
    request_id: str,
    title: str,
) -> tuple[ConversationMemory, int]:
    now = utc_now_iso()
    safe_id = safe_conversation_id(conversation_id or "")
    with CONVERSATION_LOCK:
        memory = _load_conversation_memory_unlocked(safe_id) if safe_id else None
        if memory is None:
            safe_id = safe_id or new_conversation_id()
            memory = ConversationMemory(
                conversation_id=safe_id,
                title=title or "新漫画对话",
                created_at=now,
                updated_at=now,
                next_segment_index=1,
            )
        else:
            remaining_results = _remaining_results_for_memory(memory, safe_id)
            if [getattr(result, "request_id", "") for result in remaining_results] != memory.result_ids:
                _rebuild_memory_from_results_unlocked(memory, remaining_results, now)

        if request_id in memory.result_ids:
            segment_index = memory.result_ids.index(request_id) + 1
        else:
            segment_index = max(1, memory.next_segment_index)
            memory.result_ids.append(request_id)
            memory.next_segment_index = max(segment_index + 1, len(memory.result_ids) + 1)

        if title and (not memory.title or memory.title == "新漫画对话"):
            memory.title = title
        memory.updated_at = now
        _write_conversation_memory_unlocked(memory)
        return memory, segment_index


def trim_story_summary(summary: str) -> str:
    compact = re.sub(r"\n{3,}", "\n\n", summary.strip())
    if len(compact) <= MAX_STORY_SUMMARY_CHARS:
        return compact
    return compact[-MAX_STORY_SUMMARY_CHARS:].lstrip()


def result_summary_for_memory(result) -> str:
    if getattr(result, "story_plan", None) and getattr(result.story_plan, "comic_logline", ""):
        return trim_story_summary(str(result.story_plan.comic_logline))
    beats = getattr(result, "beats", None) or []
    if beats:
        summary_bits = [getattr(beat, "summary", "") for beat in beats if getattr(beat, "summary", "")]
        if summary_bits:
            return trim_story_summary("；".join(summary_bits))
    title = getattr(result, "title", "") or getattr(result, "cleaned_text", "")
    return trim_story_summary(str(title))


def result_segment_brief_for_memory(result) -> str:
    if getattr(result, "story_plan", None) and getattr(result.story_plan, "comic_logline", ""):
        return trim_story_summary(str(result.story_plan.comic_logline))[:MAX_SEGMENT_BRIEF_CHARS].strip()
    return result_summary_for_memory(result)[:MAX_SEGMENT_BRIEF_CHARS].strip()


def _remaining_results_for_memory(memory: ConversationMemory, safe_id: str) -> list:
    remaining_results = []
    for request_id in memory.result_ids:
        result = load_result_from_disk(request_id)
        if not result:
            continue
        if safe_conversation_id(result.conversation_id or "") != safe_id:
            continue
        remaining_results.append(result)
    remaining_results.sort(
        key=lambda result: (
            getattr(result, "segment_index", 0) or 0,
            getattr(result, "generated_at", ""),
            getattr(result, "request_id", ""),
        )
    )
    return remaining_results


def last_beat_state_for_memory(result) -> str:
    segment_index = getattr(result, "segment_index", None) or 1
    title = getattr(result, "title", "") or "未命名"
    lines: list[str] = [f"最近生成：第{segment_index}段《{title}》"]
    beats = getattr(result, "beats", None) or []
    if beats:
        last_beat = beats[-1]
        beat_title = getattr(last_beat, "beat_title", "") or getattr(last_beat, "summary", "")
        if beat_title:
            lines.append(f"最后节拍：{beat_title}")
        location_name = getattr(last_beat, "location_name", "")
        if location_name:
            lines.append(f"地点提示：{location_name}")
    snapshots = getattr(result, "beat_asset_snapshots", None) or []
    if snapshots:
        snapshot = snapshots[-1]
        location_state = getattr(snapshot, "location_state", None)
        if location_state:
            location_parts = [
                f"地点={getattr(location_state, 'name', '')}",
                f"时间={getattr(location_state, 'time', '')}",
                f"光线={getattr(location_state, 'lighting', '')}",
                f"天气={getattr(location_state, 'weather', '')}",
            ]
            state_note = getattr(location_state, "state_note", "")
            if state_note:
                location_parts.append(f"状态={state_note}")
            lines.append("结尾地点状态：" + "；".join(part for part in location_parts if part))
        character_lines: list[str] = []
        for state in snapshots[-1].character_states[:8]:
            parts = [
                getattr(state, "name", ""),
                f"形态={getattr(state, 'form_id', '') or '未明确'}/{getattr(state, 'form_name', '') or '未明确'}",
                f"视觉版本={getattr(state, 'variant_id', '') or '未明确'}",
                f"服装={getattr(state, 'clothing', '') or '未明确'}",
            ]
            emotion = getattr(state, "emotion", "")
            if emotion:
                parts.append(f"情绪={emotion}")
            state_note = getattr(state, "state_note", "")
            if state_note:
                parts.append(f"状态={state_note}")
            character_lines.append("；".join(part for part in parts if part))
        if character_lines:
            lines.append("结尾角色状态：" + " | ".join(character_lines))
    elif getattr(result, "panels", None):
        last_panel = result.panels[-1]
        lines.append(f"最后分镜：{getattr(last_panel, 'plot_content', '') or getattr(last_panel, 'original_text', '')}")
    return trim_story_summary("\n".join(lines))


def _rebuild_memory_from_results_unlocked(
    memory: ConversationMemory,
    remaining_results: list,
    now: str,
) -> ConversationMemory:
    memory.result_ids = [getattr(result, "request_id", "") for result in remaining_results if getattr(result, "request_id", "")]
    if remaining_results:
        first_result = remaining_results[0]
        if getattr(first_result, "conversation_title", "") and (not memory.title or memory.title == "新漫画对话"):
            memory.title = first_result.conversation_title
        memory.story_so_far_summary = trim_story_summary(
            "\n".join(
                f"第{getattr(result, 'segment_index', 1)}段：{result_summary_for_memory(result)}"
                for result in remaining_results
                if result_summary_for_memory(result)
            )
        )
        memory.last_segment_brief = result_segment_brief_for_memory(remaining_results[-1])
        memory.last_beat_state = last_beat_state_for_memory(remaining_results[-1])
        memory.next_segment_index = max(
            [2]
            + [
                (getattr(result, "segment_index", 0) or 0) + 1
                for result in remaining_results
            ]
            + [len(memory.result_ids) + 1]
        )
    else:
        memory.story_so_far_summary = ""
        memory.last_segment_brief = ""
        memory.last_beat_state = ""
        memory.next_segment_index = 1
    memory.updated_at = now
    return memory


def rebuild_conversation_memory(conversation_id: str) -> ConversationMemory | None:
    safe_id = safe_conversation_id(conversation_id)
    if not safe_id:
        return None

    now = utc_now_iso()
    with CONVERSATION_LOCK:
        memory = _load_conversation_memory_unlocked(safe_id)
        if memory is None:
            return None

        remaining_results = _remaining_results_for_memory(memory, safe_id)
        _rebuild_memory_from_results_unlocked(memory, remaining_results, now)
        return _write_conversation_memory_unlocked(memory)


def upsert_conversation_result(
    conversation_id: str,
    request_id: str,
    segment_index: int,
    title: str,
    segment_summary: str,
    last_segment_brief: str,
    last_beat_state: str,
) -> ConversationMemory | None:
    safe_id = safe_conversation_id(conversation_id)
    if not safe_id:
        return None

    now = utc_now_iso()
    with CONVERSATION_LOCK:
        memory = _load_conversation_memory_unlocked(safe_id)
        if memory is None:
            memory = ConversationMemory(
                conversation_id=safe_id,
                title=title or "新漫画对话",
                created_at=now,
                updated_at=now,
                next_segment_index=max(2, segment_index + 1),
            )

        if request_id not in memory.result_ids:
            memory.result_ids.append(request_id)
        memory.next_segment_index = max(memory.next_segment_index, segment_index + 1, len(memory.result_ids) + 1)
        if title and (not memory.title or memory.title == "新漫画对话"):
            memory.title = title
        if segment_summary:
            prefix = f"第{segment_index}段："
            existing_lines = [
                line for line in memory.story_so_far_summary.splitlines() if not line.startswith(prefix)
            ]
            existing_lines.append(f"{prefix}{segment_summary}")
            memory.story_so_far_summary = trim_story_summary("\n".join(line for line in existing_lines if line.strip()))
        if last_segment_brief:
            memory.last_segment_brief = last_segment_brief[:MAX_SEGMENT_BRIEF_CHARS].strip()
        if last_beat_state:
            memory.last_beat_state = last_beat_state
        memory.updated_at = now
        return _write_conversation_memory_unlocked(memory)


def remove_result_from_conversations(request_id: str) -> None:
    if not CONVERSATIONS_DIR.exists():
        return
    affected_conversations: list[str] = []
    with CONVERSATION_LOCK:
        for path in CONVERSATIONS_DIR.glob("*.json"):
            try:
                memory = ConversationMemory.model_validate(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
            if request_id not in memory.result_ids:
                continue
            memory.result_ids = [item for item in memory.result_ids if item != request_id]
            memory.updated_at = utc_now_iso()
            _write_conversation_memory_unlocked(memory)
            affected_conversations.append(memory.conversation_id)
    for conversation_id in affected_conversations:
        rebuild_conversation_memory(conversation_id)
