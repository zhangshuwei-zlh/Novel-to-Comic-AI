from __future__ import annotations

import html
import zipfile
import json
import re
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Literal, Optional
from uuid import uuid4
from urllib.parse import quote, unquote

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from .asset_registry import apply_asset_refs_to_panels, build_beat_asset_snapshots
from .config import (
    OPENAI_DEFAULT_HEADERS,
    ROOT_DIR,
    TEXT_ENV_PATH,
    OpenAIProvider,
    OpenAISettings,
    get_openai_settings,
    parse_bool,
    scoped_env_value,
)
from .conversation_store import (
    begin_conversation_segment,
    conversation_path,
    load_conversation_memory,
    remove_result_from_conversations,
    upsert_conversation_result,
)
from .conversation_asset_store import (
    CONVERSATION_ASSET_IMAGES_DIR,
    compact_visual_text,
    delete_conversation_asset_registry,
    ensure_form_visual_variants,
    externalize_assets_to_conversation_images,
    load_conversation_asset_registry,
    merge_assets_into_conversation_registry_with_trace,
    rebuild_conversation_asset_registry,
    update_conversation_asset_registry_from_result,
)
from .image_service import (
    build_panel_image_prompt,
    ensure_panel_reference_images,
    generate_image_from_text,
    generate_panel_image,
    generate_reference_image,
)
from .json_repair import parse_json_object, repair_json_decode_errors, repair_json_text
from .job_store import complete_job, fail_job, get_job, start_job
from .preprocessing import preprocess_text
from .progress_store import get_latest_progress, get_progress, set_progress
from .prompts import (
    assets_user_prompt,
    character_reference_prompt,
    default_panel_image_prompt,
    location_reference_prompt,
    llm_node_system_prompt,
    panels_for_beat_user_prompt,
    resolve_text_user_prompt,
    story_plan_user_prompt,
)
from .result_store import (
    RESULT_ASSETS_DIR,
    asset_route,
    delete_saved_result,
    list_saved_results,
    load_result_from_disk,
    result_assets_path,
    save_result_to_disk,
    semantic_asset_stem,
)
from .schemas import (
    AssetImageRequest,
    CharacterAsset,
    CharacterForm,
    CharacterRef,
    CharacterVisualVariant,
    ComicCompressedInfo,
    ComicPage,
    ComicSkipPlan,
    ComicStoryBeat,
    ComicStoryPlan,
    ConversationMemory,
    StoryCharacterState,
    StoryLocationState,
    AssetReviewRequest,
    ContinueImagesRequest,
    DisplayText,
    GenerateRequest,
    GenerateResponse,
    ImageJobCounts,
    ImageJobSnapshot,
    JobError,
    JobProgress,
    JobSnapshot,
    LocationAsset,
    LocationRef,
    NodeTrace,
    PanelUnit,
    PipelineStep,
    ResultSummary,
    BeatAssetSnapshot,
    BeatCharacterState,
    BeatLocationState,
    BeatUnit,
)


MAX_STORY_BEATS = 24

RESULT_LOCK = Lock()
RESULT_BY_ID: dict[str, GenerateResponse] = {}
CANCEL_LOCK = Lock()
CANCELLED_REQUEST_IDS: set[str] = set()
DELETED_REQUEST_IDS: set[str] = set()
ASSET_SAVE_LOCKS_LOCK = Lock()
ASSET_SAVE_LOCKS: dict[str, Lock] = {}
ASSET_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".svg")
DEFAULT_FORM_ID = "F001"
DEFAULT_FORM_NAME = "基础形态"
TEXT_KEY_LOCK = Lock()
TEXT_KEY_CURSOR = 0

app = FastAPI(title="Lingman AI Pipeline", version="0.1.0")
app.mount("/api/result-assets", StaticFiles(directory=RESULT_ASSETS_DIR, check_dir=False), name="result-assets")
app.mount(
    "/api/conversation-asset-images",
    StaticFiles(directory=CONVERSATION_ASSET_IMAGES_DIR, check_dir=False),
    name="conversation-asset-images",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "http://127.0.0.1:3001",
        "http://localhost:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def set_result(request_id: str, result: GenerateResponse) -> GenerateResponse:
    ensure_request_can_write(request_id)
    apply_result_revision(request_id, result)
    restore_asset_images_from_disk(request_id, result.characters, result.locations)
    restore_panel_images_from_disk(request_id, result.panels)
    externalize_assets_to_conversation_images(result.conversation_id or request_id, result.characters, result.locations)
    sync_panel_reference_images_from_assets(result.panels, result.characters, result.locations, result.beat_asset_snapshots)
    ensure_request_can_write(request_id)
    stored = save_result_to_disk(result)
    with RESULT_LOCK:
        RESULT_BY_ID[request_id] = stored
    return stored


def get_result(request_id: str) -> GenerateResponse | None:
    with RESULT_LOCK:
        result = RESULT_BY_ID.get(request_id)
    if result:
        return refresh_result_assets(result)
    result = load_result_from_disk(request_id)
    if result:
        result = refresh_result_assets(result)
        with RESULT_LOCK:
            RESULT_BY_ID[request_id] = result
    return result


def get_result_or_404(request_id: str) -> GenerateResponse:
    result = get_result(request_id)
    if not result:
        raise HTTPException(status_code=404, detail="result not found")
    return result


def api_error_detail(code: str, message: str, stage: str = "", retryable: bool = False) -> dict[str, Any]:
    return {
        "code": code,
        "message": message,
        "stage": stage,
        "retryable": retryable,
    }


ASSET_IMAGE_STAGE_KEYS = {"asset_reference_images", "character_reference_images"}
PANEL_IMAGE_STAGE_KEYS = {"image_generation"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def asset_target_key(asset_request: AssetImageRequest) -> str:
    if asset_request.asset_type == "character":
        form_id = asset_request.form_id or DEFAULT_FORM_ID
        variant_id = asset_request.variant_id or "V001"
        return f"character:{asset_request.asset_id}:{form_id}:{variant_id}"
    return f"location:{asset_request.asset_id}"


def apply_result_revision(request_id: str, result: GenerateResponse, existing: GenerateResponse | None = None) -> None:
    if existing is None:
        with RESULT_LOCK:
            existing = RESULT_BY_ID.get(request_id)
        if existing is None:
            existing = load_result_from_disk(request_id)
    previous_revision = existing.revision if existing else 0
    result.revision = max(previous_revision + 1, result.revision or 1)
    result.updated_at = utc_now_iso()


def panel_image_counts(result: GenerateResponse | None) -> ImageJobCounts:
    panels = result.panels if result else []
    generated = sum(1 for panel in panels if panel.image_status == "generated" and bool(panel.image_url))
    failed = sum(1 for panel in panels if panel.image_status == "failed")
    skipped = sum(1 for panel in panels if panel.image_status == "skipped")
    total = len(panels)
    return ImageJobCounts(
        total=total,
        generated=generated,
        failed=failed,
        skipped=skipped,
        pending=max(0, total - generated - failed - skipped),
    )


def asset_image_counts(result: GenerateResponse | None) -> ImageJobCounts:
    if not result:
        return ImageJobCounts()

    total = 0
    generated = 0
    failed = 0
    skipped = 0

    def include_status(status: str, image: str) -> None:
        nonlocal total, generated, failed, skipped
        total += 1
        if status == "generated" and image:
            generated += 1
        elif status == "failed":
            failed += 1
        elif status == "skipped":
            skipped += 1

    for character in result.characters:
        forms = ensure_character_forms(character)
        for form in forms:
            variants = ensure_form_visual_variants(form)
            for variant in variants:
                include_status(variant.reference_status, variant.reference_image)

    for location in result.locations:
        include_status(location.reference_status, location.reference_image)

    return ImageJobCounts(
        total=total,
        generated=generated,
        failed=failed,
        skipped=skipped,
        pending=max(0, total - generated - failed - skipped),
    )


def job_error_from_progress(progress: JobProgress | None, *, retryable: bool = False) -> JobError | None:
    if not progress or progress.status != "failed":
        return None
    return JobError(
        code="JOB_FAILED",
        message=progress.detail or "任务失败",
        stage=progress.stage_key,
        retryable=retryable,
    )


def is_stale_recovered_progress(progress: JobProgress | None) -> bool:
    return bool(
        progress
        and progress.status == "failed"
        and progress.detail.startswith("后端服务重启或任务线程丢失")
    )


def build_panel_image_job(result: GenerateResponse | None, progress: JobProgress | None) -> ImageJobSnapshot:
    counts = panel_image_counts(result)
    if progress and progress.stage_key in PANEL_IMAGE_STAGE_KEYS:
        if progress.status == "running":
            return ImageJobSnapshot(
                status="running",
                stage=progress.stage_key,
                message=progress.detail,
                retryable=False,
                counts=counts,
            )
        if progress.status == "failed":
            return ImageJobSnapshot(
                status="failed",
                stage=progress.stage_key,
                message=progress.detail,
                retryable=True,
                counts=counts,
                error=job_error_from_progress(progress, retryable=True),
            )

    if not result or counts.total == 0:
        return ImageJobSnapshot(status="idle", message="暂无分镜图片任务", counts=counts)
    if result.awaiting_image_confirmation:
        return ImageJobSnapshot(
            status="awaiting_confirmation",
            stage="awaiting_image_confirmation",
            message=result.image_confirmation_detail or f"等待确认是否继续生成分镜图片，已生成 {counts.generated}/{counts.total} 张",
            retryable=True,
            counts=counts,
        )
    if counts.pending:
        return ImageJobSnapshot(
            status="awaiting_confirmation",
            stage="image_generation",
            message=f"分镜图片未完成：已生成 {counts.generated}/{counts.total} 张，剩余 {counts.pending} 张待继续生成",
            retryable=True,
            counts=counts,
        )
    if counts.failed:
        return ImageJobSnapshot(
            status="failed",
            stage="image_generation",
            message=f"分镜图片生成完成但有失败：成功 {counts.generated}/{counts.total} 张，失败 {counts.failed} 张",
            retryable=False,
            counts=counts,
            error=JobError(
                code="PANEL_IMAGE_FAILED",
                message=f"分镜图片失败 {counts.failed} 张",
                stage="image_generation",
                retryable=False,
            ),
        )
    if counts.generated:
        return ImageJobSnapshot(
            status="done",
            stage="image_generation",
            message=f"分镜图片完成：成功 {counts.generated}/{counts.total} 张",
            counts=counts,
        )
    return ImageJobSnapshot(
        status="skipped",
        stage="image_generation",
        message=f"分镜图片已跳过：{counts.skipped}/{counts.total} 张",
        counts=counts,
    )


def build_asset_image_job(result: GenerateResponse | None, progress: JobProgress | None) -> ImageJobSnapshot:
    counts = asset_image_counts(result)
    if progress and progress.stage_key in ASSET_IMAGE_STAGE_KEYS:
        if progress.status == "running":
            return ImageJobSnapshot(
                status="running",
                stage=progress.stage_key,
                message=progress.detail,
                retryable=False,
                counts=counts,
            )
        if progress.status == "failed":
            return ImageJobSnapshot(
                status="failed",
                stage=progress.stage_key,
                message=progress.detail,
                retryable=True,
                counts=counts,
                error=job_error_from_progress(progress, retryable=True),
            )
        if counts.failed:
            return ImageJobSnapshot(
                status="failed",
                stage=progress.stage_key,
                message=f"{progress.detail}；资产参考图有失败：已生成 {counts.generated}/{counts.total} 个，失败 {counts.failed} 个",
                retryable=True,
                counts=counts,
                error=JobError(
                    code="ASSET_IMAGE_FAILED",
                    message=f"资产参考图失败 {counts.failed} 个",
                    stage=progress.stage_key,
                    retryable=True,
                ),
            )
        if counts.pending:
            return ImageJobSnapshot(
                status="idle",
                stage=progress.stage_key,
                message=f"{progress.detail}；仍有 {counts.pending} 个资产参考图待按需生成",
                retryable=False,
                counts=counts,
            )
        return ImageJobSnapshot(
            status="done",
            stage=progress.stage_key,
            message=progress.detail,
            retryable=False,
            counts=counts,
        )

    if counts.total == 0:
        return ImageJobSnapshot(status="idle", message="暂无资产参考图任务", counts=counts)
    if counts.failed:
        return ImageJobSnapshot(
            status="failed",
            stage="asset_reference_images",
            message=f"资产参考图有失败：已生成 {counts.generated}/{counts.total} 个，失败 {counts.failed} 个",
            retryable=True,
            counts=counts,
            error=JobError(
                code="ASSET_IMAGE_FAILED",
                message=f"资产参考图失败 {counts.failed} 个",
                stage="asset_reference_images",
                retryable=True,
            ),
        )
    if counts.pending:
        return ImageJobSnapshot(
            status="idle",
            stage="asset_reference_images",
            message=f"资产参考图可按需生成：已生成 {counts.generated}/{counts.total} 个，待生成 {counts.pending} 个",
            retryable=False,
            counts=counts,
        )
    if counts.generated:
        return ImageJobSnapshot(
            status="done",
            stage="asset_reference_images",
            message=f"资产参考图完成：已生成 {counts.generated}/{counts.total} 个",
            counts=counts,
        )
    return ImageJobSnapshot(
        status="skipped",
        stage="asset_reference_images",
        message=f"资产参考图已跳过：{counts.skipped}/{counts.total} 个",
        counts=counts,
    )


def build_job_snapshot(
    request_id: str,
    result: GenerateResponse | None,
    progress: JobProgress | None,
    job_record: dict[str, Any] | None = None,
) -> JobSnapshot:
    effective_progress = None if result and is_stale_recovered_progress(progress) else progress
    panel_job = build_panel_image_job(result, effective_progress)
    asset_job = build_asset_image_job(result, effective_progress)
    error = job_error_from_progress(effective_progress, retryable=panel_job.retryable or asset_job.retryable)
    job_id = str(job_record.get("job_id") or "") if job_record else ""
    result_id = str(job_record.get("result_id") or request_id) if job_record else request_id
    kind = str(job_record.get("kind") or "legacy") if job_record else "legacy"
    target_asset_key = str(job_record.get("target_asset_key") or "") if job_record else ""
    result_revision = int(job_record.get("result_revision") or (result.revision if result else 0)) if job_record else (result.revision if result else 0)
    meta = {
        "job_id": job_id,
        "result_id": result_id,
        "kind": kind,
        "target_asset_key": target_asset_key,
        "result_revision": result_revision,
    }

    if job_record and job_record.get("status") == "failed":
        message = str(job_record.get("error") or job_record.get("message") or "任务失败")
        return JobSnapshot(
            **meta,
            request_id=request_id,
            lifecycle="failed",
            running=False,
            message=message,
            progress=effective_progress,
            panel_image_job=panel_job,
            asset_image_job=asset_job,
            error=JobError(code="JOB_FAILED", message=message, stage=target_asset_key or kind, retryable=True),
        )

    if job_record and job_record.get("status") == "succeeded":
        lifecycle: Literal[
            "idle",
            "awaiting_asset_review",
            "planning",
            "awaiting_image_confirmation",
            "generating_asset_image",
            "generating_panels",
            "done",
            "failed",
        ] = "done"
        if result and result.awaiting_asset_confirmation:
            lifecycle = "awaiting_asset_review"
        elif result and result.awaiting_image_confirmation:
            lifecycle = "awaiting_image_confirmation"
        return JobSnapshot(
            **meta,
            request_id=request_id,
            lifecycle=lifecycle,
            running=False,
            message=str(job_record.get("message") or "任务完成"),
            progress=effective_progress,
            panel_image_job=panel_job,
            asset_image_job=asset_job,
        )

    if (job_record and job_record.get("status") == "running") or (effective_progress and effective_progress.status == "running"):
        stage_key = effective_progress.stage_key if effective_progress else ""
        detail = effective_progress.detail if effective_progress else str(job_record.get("message") or "任务运行中")
        if stage_key in ASSET_IMAGE_STAGE_KEYS or kind == "generate_asset_image":
            lifecycle: Literal[
                "idle",
                "awaiting_asset_review",
                "planning",
                "awaiting_image_confirmation",
                "generating_asset_image",
                "generating_panels",
                "done",
                "failed",
            ] = "generating_asset_image"
        elif stage_key in PANEL_IMAGE_STAGE_KEYS or kind == "continue_images":
            lifecycle = "generating_panels"
        else:
            lifecycle = "planning"
        return JobSnapshot(
            **meta,
            request_id=request_id,
            lifecycle=lifecycle,
            running=True,
            message=detail,
            progress=effective_progress,
            panel_image_job=panel_job,
            asset_image_job=asset_job,
        )

    if effective_progress and effective_progress.status == "failed":
        return JobSnapshot(
            **meta,
            request_id=request_id,
            lifecycle="failed",
            running=False,
            message=effective_progress.detail or "任务失败",
            progress=effective_progress,
            panel_image_job=panel_job,
            asset_image_job=asset_job,
            error=error,
        )

    if result and result.awaiting_asset_confirmation:
        return JobSnapshot(
            **meta,
            request_id=request_id,
            lifecycle="awaiting_asset_review",
            message="等待人工资产核验",
            progress=effective_progress,
            panel_image_job=panel_job,
            asset_image_job=asset_job,
        )
    if result and result.awaiting_image_confirmation:
        return JobSnapshot(
            **meta,
            request_id=request_id,
            lifecycle="awaiting_image_confirmation",
            message=panel_job.message or "等待确认是否继续生成分镜图片",
            progress=effective_progress,
            panel_image_job=panel_job,
            asset_image_job=asset_job,
        )
    if result:
        return JobSnapshot(
            **meta,
            request_id=request_id,
            lifecycle="done",
            message=panel_job.message or "结果已完成",
            progress=effective_progress,
            panel_image_job=panel_job,
            asset_image_job=asset_job,
        )
    return JobSnapshot(
        **meta,
        request_id=request_id,
        lifecycle="idle",
        message="任务不存在或尚未开始",
        progress=effective_progress,
        panel_image_job=panel_job,
        asset_image_job=asset_job,
    )


def cleanup_empty_conversation_storage(conversation_id: str) -> None:
    if not conversation_id:
        return
    memory = load_conversation_memory(conversation_id)
    if not memory or memory.result_ids:
        return
    path = conversation_path(conversation_id)
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass
    delete_conversation_asset_registry(conversation_id)


def delete_result(request_id: str) -> bool:
    with RESULT_LOCK:
        memory_result = RESULT_BY_ID.pop(request_id, None)
        memory_deleted = memory_result is not None
    result = memory_result or load_result_from_disk(request_id)
    if not result:
        return False
    mark_request_deleted(request_id)
    conversation_id = result.conversation_id if result else ""
    disk_deleted = delete_saved_result(request_id)
    if memory_deleted or disk_deleted:
        remove_result_from_conversations(request_id)
        if conversation_id:
            rebuild_conversation_asset_registry(conversation_id)
            cleanup_empty_conversation_storage(conversation_id)
    return memory_deleted or disk_deleted


def existing_asset_image_route(request_id: str, stem: str, fallback_prefix: str = "", fallback_suffix: str = "") -> str:
    assets_dir = result_assets_path(request_id)
    if not assets_dir.exists():
        return ""

    for suffix in ASSET_IMAGE_SUFFIXES:
        path = assets_dir / f"{stem}{suffix}"
        if path.is_file():
            return asset_route(request_id, path.name)

    candidates: list[Path] = []
    if fallback_prefix and fallback_suffix:
        candidates = [
            path
            for path in assets_dir.glob(f"{fallback_prefix}*{fallback_suffix}.*")
            if path.is_file() and path.suffix.lower() in ASSET_IMAGE_SUFFIXES
        ]
    if not candidates:
        candidates = [
            path
            for path in assets_dir.glob(f"{stem}.*")
            if path.is_file() and path.suffix.lower() in ASSET_IMAGE_SUFFIXES
        ]
    if not candidates:
        return ""
    return asset_route(request_id, sorted(candidates, key=lambda path: path.name)[0].name)


def character_form_stem(character: CharacterAsset, form: CharacterForm, variant: str) -> str:
    form_label = form.form_name or DEFAULT_FORM_NAME
    return semantic_asset_stem("character", f"{character.character_id}-{form.form_id}", f"{character.name}-{form_label}", variant)


def make_default_character_form(character: CharacterAsset) -> CharacterForm:
    return CharacterForm(
        form_id=DEFAULT_FORM_ID,
        form_name=DEFAULT_FORM_NAME,
        gender=character.gender,
        hair=character.hair,
        facial_features=character.facial_features,
        body_type=character.body_type,
        height=character.height,
        clothing=character.clothing,
        source_text="旧版单形态角色资产" if character.reference_image or character.reference_prompt else "",
        reference_image=character.reference_image,
        reference_prompt=character.reference_prompt,
        reference_status=character.reference_status,
        reference_error=character.reference_error,
    )


def ensure_character_forms(character: CharacterAsset) -> list[CharacterForm]:
    if not character.forms:
        character.forms = [make_default_character_form(character)]
    for index, form in enumerate(character.forms, start=1):
        if not form.form_id:
            form.form_id = f"F{index:03d}"
        if not form.form_name:
            form.form_name = DEFAULT_FORM_NAME if index == 1 else f"形态{index}"
        if not character.needs_reference_image:
            form.reference_status = "skipped"
            form.reference_error = form.reference_error or character.reference_reason or "非主要角色无需生成定妆参考图"
    sync_character_primary_form(character)
    return character.forms


def sync_character_primary_form(character: CharacterAsset) -> None:
    if not character.forms:
        return
    primary = character.forms[0]
    character.reference_image = primary.reference_image
    character.reference_prompt = primary.reference_prompt
    character.reference_status = primary.reference_status
    character.reference_error = primary.reference_error


def find_character_form(character: CharacterAsset, form_id: str = "", form_name: str = "") -> CharacterForm:
    forms = ensure_character_forms(character)
    if form_id:
        for form in forms:
            if form.form_id == form_id:
                return form
    if form_name:
        for form in forms:
            if form.form_name == form_name:
                return form
    return forms[0]


def find_character_visual_variant(form: CharacterForm, variant_id: str = "") -> CharacterVisualVariant:
    variants = ensure_form_visual_variants(form)
    if variant_id:
        for variant in variants:
            if variant.variant_id == variant_id:
                return variant
    return variants[0]


VISUAL_VARIANT_MATCH_TERMS = (
    "树叶",
    "叶片",
    "翠色",
    "青绿色",
    "软藤",
    "藤蔓",
    "野花",
    "花灵",
    "长裙",
    "浅色",
    "破损",
    "衣料",
    "湿漉",
    "黑衣",
    "制服",
    "实验服",
    "铠甲",
    "斗篷",
    "披风",
    "鳞片",
    "短裙",
    "武器",
    "树枝",
)


def visual_variant_match_score(variant: CharacterVisualVariant, context: str) -> int:
    if not variant.reference_image or variant.reference_status != "generated":
        return -1
    context_compact = compact_visual_text(context)
    if not context_compact:
        return 0
    variant_text = "；".join(
        part
        for part in (
            variant.outfit,
            variant.hairstyle,
            variant.source_text,
        )
        if part
    )
    variant_compact = compact_visual_text(variant_text)
    if not variant_compact:
        return 0

    score = 0
    outfit_compact = compact_visual_text(variant.outfit)
    hairstyle_compact = compact_visual_text(variant.hairstyle)
    if outfit_compact and outfit_compact in context_compact:
        score += 80
    if hairstyle_compact and hairstyle_compact in context_compact:
        score += 20

    for term in VISUAL_VARIANT_MATCH_TERMS:
        if term in variant_text and term in context:
            score += 8 if term not in {"短裙", "武器"} else 4

    for phrase in re.split(r"[，,。；;、：:\s]+", variant.outfit):
        phrase_compact = compact_visual_text(phrase)
        if len(phrase_compact) >= 4 and phrase_compact in context_compact:
            score += min(24, len(phrase_compact))

    return score


def select_character_visual_variant_for_panel(
    form: CharacterForm,
    ref: CharacterRef,
    panel: PanelUnit,
    state: BeatCharacterState | None = None,
) -> CharacterVisualVariant:
    variants = ensure_form_visual_variants(form)
    context = "；".join(
        part
        for part in (
            state.clothing if state else "",
            state.hair if state else "",
            state.state_note if state else "",
            panel.plot_content,
            panel.original_text,
            panel.image_prompt,
        )
        if part
    )
    scored = []
    for index, variant in enumerate(variants):
        score = visual_variant_match_score(variant, context)
        if score >= 0 and ref.variant_id and variant.variant_id == ref.variant_id:
            score += 2
        scored.append((score, index, variant))
    best_score, _index, best_variant = max(scored, key=lambda item: (item[0], -item[1]))
    if best_score > 0:
        return best_variant
    return variants[0]


def base_variant_for_generation(form: CharacterForm, variant: CharacterVisualVariant) -> CharacterVisualVariant | None:
    variants = ensure_form_visual_variants(form)
    if variant.based_on_variant_id:
        for candidate in variants:
            if candidate.variant_id == variant.based_on_variant_id:
                return candidate
    if variant.variant_id != variants[0].variant_id:
        return variants[0]
    return None


def variant_reference_images(form: CharacterForm, variant: CharacterVisualVariant) -> list[str]:
    base_variant = base_variant_for_generation(form, variant)
    if base_variant and base_variant.reference_image:
        return [base_variant.reference_image]
    if variant.variant_id != "V001" and form.reference_image:
        return [form.reference_image]
    return []


def sync_form_from_primary_variant(form: CharacterForm) -> None:
    variants = ensure_form_visual_variants(form)
    if not variants:
        return
    primary = variants[0]
    form.hair = form.hair or primary.hairstyle
    form.clothing = form.clothing or primary.outfit
    form.reference_image = primary.reference_image or form.reference_image
    form.reference_prompt = primary.reference_prompt or form.reference_prompt
    form.reference_status = primary.reference_status or form.reference_status
    form.reference_error = primary.reference_error or form.reference_error


def copy_character_form_images(source: CharacterAsset, target: CharacterAsset) -> None:
    ensure_character_forms(source)
    ensure_character_forms(target)
    source_forms = {(form.form_id, form.form_name): form for form in source.forms}
    source_by_id = {form.form_id: form for form in source.forms}
    target_form_ids = {form.form_id for form in target.forms}
    for source_form in source.forms:
        if source_form.form_id not in target_form_ids and (source_form.reference_image or source_form.reference_status in {"generated", "failed"}):
            target.forms.append(source_form.model_copy(deep=True))
            target_form_ids.add(source_form.form_id)
    for target_form in target.forms:
        source_form = source_forms.get((target_form.form_id, target_form.form_name)) or source_by_id.get(target_form.form_id)
        if not source_form:
            continue
        if source_form.reference_image or source_form.reference_status in {"generated", "failed"}:
            target_form.reference_image = source_form.reference_image
            target_form.reference_prompt = source_form.reference_prompt or target_form.reference_prompt
            target_form.reference_status = source_form.reference_status
            target_form.reference_error = source_form.reference_error
        source_variants = {variant.variant_id: variant for variant in ensure_form_visual_variants(source_form)}
        target_variants = ensure_form_visual_variants(target_form)
        target_by_id = {variant.variant_id: variant for variant in target_variants}
        for source_variant in source_variants.values():
            target_variant = target_by_id.get(source_variant.variant_id)
            if not target_variant:
                target_form.visual_variants.append(source_variant.model_copy(deep=True))
                continue
            if source_variant.reference_image or source_variant.reference_status in {"generated", "failed"}:
                target_variant.reference_image = source_variant.reference_image
                target_variant.reference_prompt = source_variant.reference_prompt or target_variant.reference_prompt
                target_variant.reference_status = source_variant.reference_status
                target_variant.reference_error = source_variant.reference_error
        sync_form_from_primary_variant(target_form)
    sync_character_primary_form(target)


def restore_asset_images_from_disk(request_id: str, characters: list[CharacterAsset], locations: list[LocationAsset]) -> None:
    for character in characters:
        ensure_character_forms(character)
        for form in character.forms:
            fullbody_stem = character_form_stem(character, form, "fullbody")
            fullbody_prefix = semantic_asset_stem("character", f"{character.character_id}-{form.form_id}", "", "")
            fullbody_route = existing_asset_image_route(request_id, fullbody_stem, f"{fullbody_prefix}-", "-fullbody")
            if fullbody_route and (not form.reference_image or form.reference_status != "generated"):
                character.needs_reference_image = True
                form.reference_image = fullbody_route
                form.reference_status = "generated"
                form.reference_error = ""
        sync_character_primary_form(character)

        fullbody_stem = semantic_asset_stem("character", character.character_id, character.name, "fullbody")
        fullbody_prefix = semantic_asset_stem("character", character.character_id, "", "")
        fullbody_route = existing_asset_image_route(request_id, fullbody_stem, f"{fullbody_prefix}-", "-fullbody")
        if fullbody_route and (not character.reference_image or character.reference_status != "generated"):
            character.needs_reference_image = True
            character.reference_image = fullbody_route
            character.reference_status = "generated"
            character.reference_error = ""

        if character.forms:
            primary = character.forms[0]
            primary.reference_image = primary.reference_image or character.reference_image
            primary.reference_status = "generated" if character.reference_image else primary.reference_status
            primary.reference_error = "" if character.reference_image else primary.reference_error
            sync_character_primary_form(character)

    for location in locations:
        base_stem = semantic_asset_stem("location", location.location_id, location.name, "base")
        base_prefix = semantic_asset_stem("location", location.location_id, "", "")
        base_route = existing_asset_image_route(request_id, base_stem, f"{base_prefix}-", "-base")
        if base_route and (not location.reference_image or location.reference_status != "generated"):
            location.reference_image = base_route
            location.reference_status = "generated"
            location.reference_error = ""


def restore_panel_images_from_disk(request_id: str, panels: list[PanelUnit]) -> None:
    for panel in panels:
        route = existing_asset_image_route(request_id, f"panel-{panel.panel_id}-image")
        if not route or route.lower().endswith(".svg"):
            continue
        panel.image_url = route
        panel.image_status = "generated"
        panel.image_error = ""


def merge_existing_asset_images_into_built(request_id: str, built: BuiltPipeline) -> None:
    with RESULT_LOCK:
        existing = RESULT_BY_ID.get(request_id)
    if not existing:
        restore_asset_images_from_disk(request_id, built.characters, built.locations)
        return
    restore_asset_images_from_disk(request_id, existing.characters, existing.locations)
    restore_asset_images_from_disk(request_id, built.characters, built.locations)

    existing_characters = {character.character_id: character for character in existing.characters}
    for character in built.characters:
        ensure_character_forms(character)
        source = existing_characters.get(character.character_id)
        if not source:
            continue
        copy_character_form_images(source, character)
        if source.reference_image or source.reference_status in {"generated", "failed"}:
            character.needs_reference_image = source.needs_reference_image
            character.reference_reason = source.reference_reason
            character.reference_image = source.reference_image
            character.reference_prompt = source.reference_prompt or character.reference_prompt
            character.reference_status = source.reference_status
            character.reference_error = source.reference_error
        sync_character_primary_form(character)

    existing_locations = {location.location_id: location for location in existing.locations}
    for location in built.locations:
        source = existing_locations.get(location.location_id)
        if not source:
            continue
        if source.reference_image or source.reference_status in {"generated", "failed"}:
            location.reference_image = source.reference_image
            location.reference_prompt = source.reference_prompt or location.reference_prompt
            location.reference_status = source.reference_status
            location.reference_error = source.reference_error


def copy_existing_asset_images(source: GenerateResponse, target: GenerateResponse) -> None:
    source_characters = {character.character_id: character for character in source.characters}
    for character in target.characters:
        ensure_character_forms(character)
        source_character = source_characters.get(character.character_id)
        if not source_character:
            continue
        copy_character_form_images(source_character, character)
        if source_character.reference_image or source_character.reference_status in {"generated", "failed"}:
            character.needs_reference_image = source_character.needs_reference_image
            character.reference_reason = source_character.reference_reason
            character.reference_image = source_character.reference_image
            character.reference_prompt = source_character.reference_prompt or character.reference_prompt
            character.reference_status = source_character.reference_status
            character.reference_error = source_character.reference_error
        sync_character_primary_form(character)

    source_locations = {location.location_id: location for location in source.locations}
    for location in target.locations:
        source_location = source_locations.get(location.location_id)
        if not source_location:
            continue
        if source_location.reference_image or source_location.reference_status in {"generated", "failed"}:
            location.reference_image = source_location.reference_image
            location.reference_prompt = source_location.reference_prompt or location.reference_prompt
            location.reference_status = source_location.reference_status
            location.reference_error = source_location.reference_error


def copy_conversation_asset_images_by_id(
    conversation_id: str,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
) -> None:
    if not conversation_id:
        return
    registry = load_conversation_asset_registry(conversation_id)

    registry_characters = {character.character_id: character for character in registry.characters}
    for character in characters:
        source_character = registry_characters.get(character.character_id)
        if not source_character:
            continue
        ensure_character_forms(character)
        ensure_character_forms(source_character)
        if source_character.reference_image or source_character.reference_status in {"generated", "failed"}:
            character.needs_reference_image = source_character.needs_reference_image
            character.reference_reason = source_character.reference_reason
            character.reference_image = source_character.reference_image
            character.reference_prompt = source_character.reference_prompt or character.reference_prompt
            character.reference_status = source_character.reference_status
            character.reference_error = source_character.reference_error

        source_forms = {form.form_id: form for form in source_character.forms}
        for form in character.forms:
            source_form = source_forms.get(form.form_id)
            if not source_form:
                continue
            if source_form.reference_image or source_form.reference_status in {"generated", "failed"}:
                form.reference_image = source_form.reference_image
                form.reference_prompt = source_form.reference_prompt or form.reference_prompt
                form.reference_status = source_form.reference_status
                form.reference_error = source_form.reference_error
            source_variants = {variant.variant_id: variant for variant in ensure_form_visual_variants(source_form)}
            for variant in ensure_form_visual_variants(form):
                source_variant = source_variants.get(variant.variant_id)
                if not source_variant:
                    continue
                if source_variant.reference_image or source_variant.reference_status in {"generated", "failed"}:
                    variant.reference_image = source_variant.reference_image
                    variant.reference_prompt = source_variant.reference_prompt or variant.reference_prompt
                    variant.reference_status = source_variant.reference_status
                    variant.reference_error = source_variant.reference_error
        sync_character_primary_form(character)

    registry_locations = {location.location_id: location for location in registry.locations}
    for location in locations:
        source_location = registry_locations.get(location.location_id)
        if not source_location:
            continue
        if source_location.reference_image or source_location.reference_status in {"generated", "failed"}:
            location.reference_image = source_location.reference_image
            location.reference_prompt = source_location.reference_prompt or location.reference_prompt
            location.reference_status = source_location.reference_status
            location.reference_error = source_location.reference_error


def set_result_preserving_existing_asset_images(request_id: str, result: GenerateResponse) -> GenerateResponse:
    ensure_request_can_write(request_id)
    with asset_save_lock(request_id):
        ensure_request_can_write(request_id)
        with RESULT_LOCK:
            existing = RESULT_BY_ID.get(request_id)
        if existing is None:
            existing = load_result_from_disk(request_id)
        apply_result_revision(request_id, result, existing)
        if existing:
            restore_asset_images_from_disk(request_id, existing.characters, existing.locations)
            restore_panel_images_from_disk(request_id, existing.panels)
            copy_existing_asset_images(existing, result)
        restore_asset_images_from_disk(request_id, result.characters, result.locations)
        restore_panel_images_from_disk(request_id, result.panels)
        externalize_assets_to_conversation_images(result.conversation_id or request_id, result.characters, result.locations)
        sync_panel_reference_images_from_assets(result.panels, result.characters, result.locations, result.beat_asset_snapshots)
        ensure_request_can_write(request_id)
        stored = save_result_to_disk(result)
        with RESULT_LOCK:
            RESULT_BY_ID[request_id] = stored
        return stored


def asset_save_lock(request_id: str) -> Lock:
    safe_id = request_id or "unknown"
    with ASSET_SAVE_LOCKS_LOCK:
        lock = ASSET_SAVE_LOCKS.get(safe_id)
        if lock is None:
            lock = Lock()
            ASSET_SAVE_LOCKS[safe_id] = lock
        return lock


LOCATION_WORDS = (
    "房间",
    "卧室",
    "客厅",
    "街道",
    "巷子",
    "教室",
    "学校",
    "医院",
    "咖啡馆",
    "森林",
    "宫殿",
    "办公室",
    "公交站台",
    "公交站",
    "便利店",
    "店里",
    "收银台",
    "车站",
    "门口",
    "走廊",
)

TEMPORARY_LOCATION_STATE_WORDS = (
    "破裂",
    "裂开",
    "裂隙",
    "崩塌",
    "坍塌",
    "倒塌",
    "毁坏",
    "损毁",
    "燃烧",
    "爆炸",
    "警报",
    "封锁",
    "污染",
    "血迹",
    "烟尘",
    "风暴",
    "失控",
    "战斗中",
    "下雪",
    "飘雪",
    "暴雪",
    "下雨",
    "暴雨",
    "雨幕",
    "临时",
    "暂时",
)

ACTION_WORDS = (
    "穿着",
    "穿",
    "说",
    "问",
    "喊",
    "看",
    "看着",
    "抱",
    "抱着",
    "盯",
    "盯着",
    "走",
    "走去",
    "站",
    "坐",
    "来到",
    "转头",
    "下意识",
    "咬",
    "嘀咕",
    "笑",
    "皱眉",
    "回头",
    "抬头",
    "低声",
    "沉默",
    "伸手",
    "推开",
    "握紧",
)

SPEECH_VERBS = ("说", "问", "喊", "低声说", "轻声说", "冷冷说", "笑着说", "皱眉说")
TEXT_TYPES = {"dialogue", "monologue", "narration", "sfx", "screen_text"}
SCREEN_SOURCE_WORDS = (
    "广告屏",
    "广告牌",
    "屏幕",
    "手机",
    "短信",
    "消息",
    "通知",
    "电量",
    "系统",
    "电视",
    "广播",
    "招牌",
    "公告",
    "弹窗",
    "显示屏",
)
SCREEN_CONTEXT_WORDS = (
    "手机",
    "屏幕",
    "短信",
    "消息",
    "通知",
    "电量",
    "广告屏",
    "广告牌",
    "招牌",
    "显示屏",
)
SFX_WORDS = ("砰", "轰", "啪", "咔哒", "哗啦", "滋", "嗡", "滴", "咚", "咔")
INVALID_CHARACTER_NAME_PARTS = (
    "穿着",
    "外套",
    "连衣裙",
    "校服",
    "衬衫",
    "长裙",
    "西装",
    "风衣",
    "斗篷",
    "睡衣",
    "公交",
    "公交站",
    "公交站台",
    "自己",
    "他",
    "她",
    "一个人",
    "那行字",
    "四个字",
    "比外面",
    "从不",
    "小声",
    "售价",
    "三枚",
    "微笑",
    "越",
    "看见",
    "发现",
    "弹出",
    "消息",
    "广告屏",
    "广告牌",
    "屏幕",
    "手机",
    "电量",
    "系统",
    "广播",
    "招牌",
    "公告",
    "显示",
)
CHARACTER_PROP_FRAGMENT_WORDS = (
    "鳞片",
    "龙鳞",
    "羽毛",
    "头发丝",
    "发丝",
    "血迹",
    "血污",
    "衣角",
    "碎布",
    "武器",
    "玉佩",
    "信物",
    "照片",
    "画像",
    "雕像",
    "投影",
    "影子",
)
CHARACTER_BODY_EVIDENCE_WORDS = (
    "龙形",
    "龙身",
    "巨龙",
    "龙爪",
    "龙尾",
    "龙翼",
    "龙首",
    "人形",
    "男子",
    "男人",
    "青年",
    "少女",
    "女人",
    "女性",
    "身形",
    "身体",
    "全身",
)
NON_HUMAN_ALIAS_WORDS = ("龙", "兽", "妖", "魔", "怪物", "巨兽", "异兽", "本体")
HUMAN_ALIAS_WORDS = ("人形", "男子", "男人", "青年", "少年", "少女", "女人", "女性", "黑衣")
IDENTITY_LINK_WORDS = ("化作", "化为", "变成", "变为", "就是", "正是", "同一", "本体", "人形")


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    current: list[str] = []
    ending = "。！？!?；;"
    quote_chars = "”\""
    bracket_depth = 0
    index = 0
    while index < len(text):
        char = text[index]
        current.append(char)
        if char in "【[":
            bracket_depth += 1
        elif char in "】]" and bracket_depth:
            bracket_depth -= 1
        if char in ending and bracket_depth == 0:
            if index + 1 < len(text) and text[index + 1] in quote_chars:
                index += 1
                current.append(text[index])
            sentence = "".join(current).strip()
            if sentence:
                sentences.append(sentence)
            current = []
        index += 1
    tail = "".join(current).strip()
    if tail:
        sentences.append(tail)
    return sentences


def short_text(text: str, max_len: int = 48) -> str:
    compact = re.sub(r"\s+", "", text)
    if len(compact) <= max_len:
        return compact
    return compact[:max_len] + "..."


def location_source_text_from_resolved_text(name: str, visual_anchor: str, resolved_text: str) -> str:
    if not resolved_text:
        return ""
    anchor_terms = [
        term
        for term in re.split(r"[\s，,。；;、：:（）()《》\"'“”\-_/]+", visual_anchor or "")
        if len(term) >= 2 and term not in {"保持", "空间", "布局", "主色调", "核心", "道具", "一致"}
    ]
    best_sentence = ""
    best_score = 0
    for sentence in split_sentences(resolved_text):
        score = 0
        if name and name in sentence:
            score += 8
        score += sum(2 for term in anchor_terms[:12] if term and term in sentence)
        if score > best_score:
            best_sentence = sentence
            best_score = score
    if best_score <= 0:
        return ""
    return best_sentence if len(best_sentence) <= 160 else best_sentence[:160] + "..."


def conversation_title_from_request(request: GenerateRequest) -> str:
    return request.conversation_title or request.chapter_title or short_text(request.novel_text, 18) or "新漫画对话"


def conversation_memory_trace_path(conversation_id: str) -> str:
    if not conversation_id:
        return ""
    path = conversation_path(conversation_id)
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def conversation_memory_trace_value(memory: ConversationMemory | None) -> dict[str, Any] | None:
    return memory.model_dump() if memory else None


def conversation_prompt_context(memory: ConversationMemory, segment_index: int) -> str:
    if segment_index <= 1 and not memory.story_so_far_summary and not memory.last_beat_state:
        return ""
    return (
        f"对话ID：{memory.conversation_id}\n"
        f"对话标题：{memory.title or '新漫画对话'}\n"
        f"当前输入段落：第{segment_index}段\n"
        f"前情摘要：{memory.story_so_far_summary or '无'}\n"
        f"上一段结尾状态：{memory.last_beat_state or '无'}\n"
        "使用规则：当前小说文本是本次生成的唯一剧情来源；前情只用于身份、地点、状态和连续性判断。"
    )


def asset_recognition_conversation_context(conversation_context: str, memory: ConversationMemory | None) -> str:
    brief = (memory.last_segment_brief if memory else "").strip()
    last_beat_state = (memory.last_beat_state if memory else "").strip()
    if not brief and not last_beat_state:
        return conversation_context
    extra_parts = []
    if brief:
        extra_parts.append(f"上一段漫画概要：{brief}")
    if last_beat_state:
        extra_parts.append(f"上一段结尾状态：{last_beat_state}")
    extra_parts.append(
        "使用限制：只用于资产识别判断角色、地点、形态、服装、头发和视觉版本是否沿用；"
        "不得把这些摘要里的剧情当作当前段新剧情或新资产输出。"
    )
    return "\n".join(part for part in [conversation_context.strip(), *extra_parts] if part).strip()


def prepare_conversation_request(request: GenerateRequest, request_id: str) -> ConversationMemory:
    title = conversation_title_from_request(request)
    memory, segment_index = begin_conversation_segment(request.conversation_id, request_id, title)
    request.conversation_id = memory.conversation_id
    request.conversation_title = memory.title or title
    request.segment_index = segment_index
    request.conversation_context = conversation_prompt_context(memory, segment_index)
    return memory


def result_segment_summary(result: GenerateResponse) -> str:
    if result.story_plan and result.story_plan.comic_logline:
        return short_text(result.story_plan.comic_logline, 220)
    if result.beats:
        return short_text("；".join(beat.summary for beat in result.beats if beat.summary), 220)
    return short_text(result.title or result.cleaned_text, 220)


def result_segment_brief(result: GenerateResponse) -> str:
    if result.story_plan and result.story_plan.comic_logline:
        return short_text(result.story_plan.comic_logline, 80)
    return short_text(result_segment_summary(result), 80)


def result_last_beat_state(result: GenerateResponse) -> str:
    lines: list[str] = [f"最近生成：第{result.segment_index or 1}段《{result.title}》"]
    if result.beats:
        last_beat = result.beats[-1]
        lines.append(f"最后节拍：{last_beat.beat_title or last_beat.summary}")
        if last_beat.location_name:
            lines.append(f"地点提示：{last_beat.location_name}")
    if result.beat_asset_snapshots:
        snapshot = result.beat_asset_snapshots[-1]
        if snapshot.location_state:
            location = snapshot.location_state
            location_parts = [
                f"地点={location.name}",
                f"时间={location.time}",
                f"光线={location.lighting}",
                f"天气={location.weather}",
            ]
            if location.state_note:
                location_parts.append(f"状态={location.state_note}")
            lines.append("结尾地点状态：" + "；".join(part for part in location_parts if part))
        character_lines = []
        for state in snapshot.character_states[:8]:
            parts = [
                state.name,
                f"形态={state.form_id or '未明确'}/{state.form_name or '未明确'}",
                f"视觉版本={state.variant_id or '未明确'}",
                f"服装={state.clothing or '未明确'}",
                f"情绪={state.emotion or '未明确'}",
            ]
            if state.state_note:
                parts.append(f"状态={state.state_note}")
            character_lines.append("；".join(parts))
        if character_lines:
            lines.append("结尾角色状态：" + " | ".join(character_lines))
    elif result.panels:
        last_panel = result.panels[-1]
        lines.append(f"最后分镜：{last_panel.plot_content or last_panel.original_text}")
    return short_text("\n".join(lines), 900)


def update_conversation_memory_from_result(result: GenerateResponse) -> None:
    if not result.conversation_id:
        return
    segment_summary = result_segment_summary(result)
    last_segment_brief = result_segment_brief(result)
    last_beat_state = result_last_beat_state(result)
    stored_memory_before = load_conversation_memory(result.conversation_id)
    stored_memory_after = upsert_conversation_result(
        result.conversation_id,
        result.request_id,
        result.segment_index or 1,
        result.conversation_title or result.title,
        segment_summary,
        last_segment_brief,
        last_beat_state,
    )
    upsert_node_trace(
        result.node_traces,
        NodeTrace(
            key="conversation_memory_update",
            name="对话记忆更新",
            node_type="local",
            status="done",
            detail=f"已更新对话记忆：{result.conversation_title or result.title}，第 {result.segment_index or 1} 段",
            prompt=(
                "本节点不调用大模型。后端根据本次结构化结果写回连续对话记忆，"
                "用于后续段落的身份、地点、状态和前情连续性。"
            ),
            result={
                "conversation_id": result.conversation_id,
                "conversation_title": result.conversation_title or result.title,
                "request_id": result.request_id,
                "segment_index": result.segment_index or 1,
                "memory_path": conversation_memory_trace_path(result.conversation_id),
                "stored_memory_before": conversation_memory_trace_value(stored_memory_before),
                "write_input": {
                    "conversation_id": result.conversation_id,
                    "conversation_title": result.conversation_title or result.title,
                    "request_id": result.request_id,
                    "segment_index": result.segment_index or 1,
                    "segment_summary": segment_summary,
                    "last_segment_brief": last_segment_brief,
                    "last_beat_state": last_beat_state,
                },
                "stored_memory_after": conversation_memory_trace_value(stored_memory_after),
                "segment_summary": segment_summary,
                "last_segment_brief": last_segment_brief,
                "last_beat_state": last_beat_state,
                "passed_downstream": {
                    "used_by": "下一段生成开始时的 conversation_memory_load 节点",
                    "next_segment_index": stored_memory_after.next_segment_index if stored_memory_after else result.segment_index + 1,
                    "story_so_far_summary": stored_memory_after.story_so_far_summary if stored_memory_after else "",
                    "last_segment_brief": stored_memory_after.last_segment_brief if stored_memory_after else last_segment_brief,
                    "last_beat_state": stored_memory_after.last_beat_state if stored_memory_after else last_beat_state,
                },
            },
        ),
    )


def normalize_character_name(name: str) -> str:
    normalized = name.strip(" ：:“”\"")
    for _ in range(2):
        for prefix in ("看见", "发现", "看着", "盯着", "望见", "遇见"):
            if normalized.startswith(prefix) and len(normalized) > len(prefix) + 1:
                normalized = normalized[len(prefix) :]
        for verb in sorted(SPEECH_VERBS + ACTION_WORDS, key=len, reverse=True):
            if normalized.endswith(verb):
                normalized = normalized[: -len(verb)]
        normalized = re.sub(r"(了|越|又|也|还|从不|小声)$", "", normalized)
    return normalized


def clean_display_text_value(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = cleaned.strip(" “”“\"")
    cleaned = re.sub(r"^[【\[]\s*", "", cleaned)
    cleaned = re.sub(r"\s*[】\]]$", "", cleaned)
    return cleaned.strip()


def split_embedded_speaker(text: str) -> tuple[str, str]:
    cleaned = clean_display_text_value(text)
    match = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]{1,10})[：:]\s*(.+)$", cleaned)
    if not match:
        return "", cleaned
    speaker = match.group(1).strip()
    speech = clean_display_text_value(match.group(2))
    return speaker, speech


def ensure_sentence_end(text: str, text_type: str) -> str:
    if not text or text[-1] in "。！？!?……—":
        return text
    if text_type == "narration":
        return text + "。"
    return text


def first_complete_clause(text: str, limit: int, text_type: str) -> str:
    compact = re.sub(r"\s+", "", text).strip()
    if len(compact) <= limit:
        return ensure_sentence_end(compact, text_type)

    sentence_parts = re.split(r"(?<=[。！？!?；;])", compact)
    for part in sentence_parts:
        if part and len(part) <= limit:
            return ensure_sentence_end(part, text_type)

    for separator in ("，", ",", "、", "；", ";"):
        if separator in compact:
            head = compact.split(separator, 1)[0]
            if 4 <= len(head) <= limit:
                return ensure_sentence_end(head, text_type)

    truncated = compact[:limit].rstrip("，,、；;：:")
    return ensure_sentence_end(truncated, text_type)


def display_text_limit(text_type: str, placement_hint: str) -> int:
    if text_type == "dialogue":
        return 14
    if text_type == "sfx":
        return 6
    if text_type == "screen_text":
        return 24 if "手机" in placement_hint or "消息" in placement_hint else 16
    if "手机" in placement_hint or "消息" in placement_hint:
        return 24
    if "屏幕" in placement_hint:
        return 16
    if text_type == "narration":
        return 18
    return 14


def compact_display_text(text: str, text_type: str, placement_hint: str) -> str:
    return clean_display_text_value(text)


def text_looks_like_sfx(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if any(word in compact for word in SFX_WORDS):
        return True
    return bool(re.fullmatch(r"[—\-~…!！]+", compact))


def display_source_is_screen(speaker: str, placement_hint: str, text: str, context: str = "") -> bool:
    source = f"{speaker}{placement_hint}{text}"
    if any(word in source for word in SCREEN_SOURCE_WORDS):
        return True
    if any(word in context for word in SCREEN_CONTEXT_WORDS):
        if speaker and any(word in context for word in ("手机", "短信", "消息", "通知", "电量")):
            return True
    return False


def normalize_display_texts(texts: list[DisplayText], context: str = "") -> list[DisplayText]:
    normalized: list[DisplayText] = []
    seen: set[tuple[str, str, str, str]] = set()
    for item in texts:
        embedded_speaker, text = split_embedded_speaker(item.text)
        speaker = clean_display_text_value(item.speaker) or embedded_speaker
        placement_hint = clean_display_text_value(item.placement_hint) or "对话气泡"
        text_type = item.text_type
        if text_type == "emotion":
            text_type = "narration"
            if placement_hint in {"", "对话气泡"}:
                placement_hint = "旁白/信息框"
        if text_type not in TEXT_TYPES:
            text_type = "narration"

        if display_source_is_screen(speaker, placement_hint, text, context):
            if text_looks_like_sfx(text):
                text_type = "sfx"
                placement_hint = "屏幕音效字"
            elif any(word in f"{speaker}{placement_hint}{context}" for word in ("手机", "短信", "消息", "通知", "电量")):
                text_type = "screen_text"
                placement_hint = "手机消息框"
            else:
                text_type = "screen_text"
                placement_hint = "屏幕文字"
            speaker = ""
        elif text_looks_like_sfx(text) and not speaker:
            text_type = "sfx"
            placement_hint = "音效字"

        text = compact_display_text(text, text_type, placement_hint)
        key = (text_type, speaker, text, placement_hint)
        if key in seen:
            continue
        seen.add(key)
        normalized.append(
            DisplayText(
                text=text,
                text_type=text_type,
                speaker=speaker,
                placement_hint=placement_hint,
            )
        )
    return normalized


def extract_display_text(sentence: str) -> list[DisplayText]:
    texts: list[DisplayText] = []
    screen_bracket_pattern = (
        r"(广告屏|广告牌|屏幕|手机|短信|消息|通知|系统|广播|招牌|公告|显示屏)"
        r"(?:上|里|中)?(?:显示|写着|弹出|出现|提示)?[：:][【\[]([^】\]\n]+)[】\]]"
    )
    screen_plain_pattern = (
        r"(广告屏|广告牌|屏幕|手机|短信|消息|通知|系统|广播|招牌|公告|显示屏)"
        r"(?:上|里|中)?(?:显示|写着|弹出|出现|提示)?[：:][“\"]?([^。！？!?；;\n”\"]+[。！？!?；;]?)"
    )
    for speaker, speech in re.findall(screen_bracket_pattern, sentence):
        texts.append(
            DisplayText(
                text=speech.strip(),
                text_type="screen_text",
                speaker="",
                placement_hint="屏幕文字",
            )
        )
    plain_source = re.sub(screen_bracket_pattern, "", sentence)
    for speaker, speech in re.findall(screen_plain_pattern, plain_source):
        if any(clean_display_text_value(item.text) == clean_display_text_value(speech) for item in texts):
            continue
        texts.append(
            DisplayText(
                text=speech.strip(),
                text_type="screen_text",
                speaker="",
                placement_hint="屏幕文字",
            )
        )
    for speaker, speech in re.findall(r"([\u4e00-\u9fff]{2,4})(?:说|问|喊)?[：:][“\"]?([^”\"\n]+)", sentence):
        if any(word in speaker for word in SCREEN_SOURCE_WORDS + SCREEN_CONTEXT_WORDS + ("弹出", "显示")):
            continue
        if any(clean_display_text_value(item.text) == clean_display_text_value(speech) for item in texts):
            continue
        normalized_speaker = normalize_character_name(speaker)
        texts.append(
            DisplayText(
                text=speech.strip(),
                text_type="dialogue",
                speaker=normalized_speaker,
                placement_hint="对话气泡",
            )
        )
    for quote_text in re.findall(r"[“\"]([^”\"]+)[”\"]", sentence):
        if not any(item.text == quote_text for item in texts):
            texts.append(
                DisplayText(
                    text=quote_text.strip(),
                    text_type="dialogue",
                    placement_hint="对话气泡",
                )
            )
    for sfx in re.findall(r"(砰|轰|啪|咔哒|哗啦)", sentence):
        texts.append(DisplayText(text=sfx, text_type="sfx", placement_hint="音效字"))
    return normalize_display_texts(texts, sentence)[:3]


def infer_display_texts(sentence: str, panel_type: str = "") -> list[DisplayText]:
    texts = extract_display_text(sentence)
    if texts:
        return normalize_display_texts(texts, sentence)
    if not sentence.strip():
        return []
    narration = clean_display_text_value(sentence)
    if not narration:
        return []
    return normalize_display_texts([
        DisplayText(
            text=narration,
            text_type="narration",
            speaker="",
            placement_hint="旁白框",
        )
    ], sentence)


def unique_names(names: list[str]) -> list[str]:
    deduped: list[str] = []
    for name in names:
        if name and name not in deduped:
            deduped.append(name)
    return deduped


def names_in_context(text: str, known_names: list[str]) -> list[str]:
    found: list[tuple[int, str]] = []
    for name in known_names:
        index = text.find(name)
        if index >= 0:
            found.append((index, name))
    return [name for _, name in sorted(found, key=lambda item: item[0])]


def beat_core_names(beat_text: str, known_names: list[str], limit: int = 4) -> list[str]:
    names = names_in_context(beat_text, known_names)
    return unique_names(names)[:limit]


def speaker_names(display_texts: list[DisplayText], known_names: list[str]) -> list[str]:
    names = []
    for item in display_texts:
        if item.speaker and item.speaker in known_names:
            names.append(item.speaker)
    return unique_names(names)


def should_expand_to_beat_cast(sentence: str, panel_type: str, display_texts: list[DisplayText]) -> bool:
    interaction_words = ("说", "问", "喊", "看着", "盯着", "递", "接过", "抱", "拉", "推", "扶", "对视", "回头")
    if any(item.text_type in {"dialogue", "monologue"} for item in display_texts):
        return True
    if panel_type in {"对白推进", "动作推进"} and any(word in sentence for word in interaction_words):
        return True
    return False


def display_texts_are_screen_only(display_texts: list[DisplayText], context: str) -> bool:
    if not display_texts:
        return False
    if any(item.text_type in {"dialogue", "monologue"} and not display_source_is_screen(item.speaker, item.placement_hint, item.text, context) for item in display_texts):
        return False
    source = context + "".join(f"{item.speaker}{item.placement_hint}{item.text}" for item in display_texts)
    return any(word in source for word in SCREEN_SOURCE_WORDS + SCREEN_CONTEXT_WORDS)


def infer_visible_characters(
    sentence: str,
    beat_text: str,
    known_names: list[str],
    display_texts: list[DisplayText],
    panel_type: str,
    requested_names: list[str] | None = None,
) -> list[str]:
    explicit = names_in_context(sentence, known_names)
    requested = [name for name in requested_names or [] if name in known_names]
    speakers = speaker_names(display_texts, known_names)
    beat_names = beat_core_names(beat_text, known_names)
    visible = unique_names(speakers + requested + explicit)

    if not visible and display_texts_are_screen_only(display_texts, sentence):
        return []

    if should_expand_to_beat_cast(sentence, panel_type, display_texts):
        visible = unique_names(visible + beat_names[:3])

    if not visible and panel_type != "环境交代":
        visible = beat_names[:2]
    if not visible and known_names and panel_type != "环境交代":
        visible = known_names[:1]
    return visible[:4]


def apply_default_dialogue_speakers(display_texts: list[DisplayText], visible_characters: list[str]) -> list[DisplayText]:
    if not visible_characters:
        return display_texts
    for item in display_texts:
        if item.text_type in {"dialogue", "monologue"} and not item.speaker:
            item.speaker = visible_characters[0]
    return display_texts


def refine_shot_type(
    sentence: str,
    panel_type: str,
    visible_characters: list[str],
    current_shot_type: str = "",
) -> str:
    current = current_shot_type.strip()
    return current or "中景"


def select_panel_sentences(sentences: list[str], limit: int = 8) -> list[str]:
    selected: list[str] = []

    def add(sentence: str) -> None:
        if sentence and sentence not in selected and len(selected) < limit:
            selected.append(sentence)

    for sentence in sentences[:2]:
        add(sentence)
    for sentence in sentences:
        if extract_display_text(sentence):
            add(sentence)
    for sentence in sentences:
        if any(word in sentence for word in ["推开", "看见", "发现", "拿出", "递", "冲", "跑", "亮起", "熄灭"]):
            add(sentence)
    for sentence in sentences:
        add(sentence)
    return selected


def svg_data_url(index: int, title: str, style: str, panel_type: str, shot_type: str) -> str:
    colors = [
        ("#f6d365", "#6a5acd"),
        ("#9be7c3", "#243b55"),
        ("#f7b2ad", "#184e77"),
        ("#b8c6ff", "#2f4858"),
        ("#ffd166", "#355070"),
    ]
    start, end = colors[(index - 1) % len(colors)]
    safe_title = html.escape(short_text(title, 18))
    safe_style = html.escape(style)
    safe_meta = html.escape(f"{panel_type} / {shot_type}")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1536" viewBox="0 0 810 1215">
<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
<stop offset="0%" stop-color="{start}"/>
<stop offset="100%" stop-color="{end}"/>
</linearGradient>
</defs>
<rect width="810" height="1215" fill="url(#bg)"/>
<rect x="54" y="64" width="702" height="946" rx="28" fill="rgba(255,255,255,0.18)" stroke="rgba(255,255,255,0.55)" stroke-width="3"/>
<circle cx="620" cy="238" r="82" fill="rgba(255,255,255,0.26)"/>
<path d="M128 738 C242 560 365 612 448 470 C532 328 620 382 694 284" fill="none" stroke="rgba(255,255,255,0.58)" stroke-width="24" stroke-linecap="round"/>
<rect x="104" y="804" width="602" height="118" rx="24" fill="rgba(13,18,31,0.62)"/>
<text x="122" y="858" fill="#fff" font-size="34" font-family="Arial, sans-serif">{safe_title}</text>
<text x="122" y="902" fill="rgba(255,255,255,0.78)" font-size="24" font-family="Arial, sans-serif">{safe_meta}</text>
<text x="104" y="148" fill="rgba(255,255,255,0.9)" font-size="28" font-family="Arial, sans-serif">{safe_style}</text>
<text x="104" y="206" fill="rgba(255,255,255,0.86)" font-size="64" font-weight="700" font-family="Arial, sans-serif">P{index:03d}</text>
</svg>"""
    return "data:image/svg+xml;charset=utf-8," + quote(svg)


def paginate(panels: list[PanelUnit]) -> list[ComicPage]:
    pages: list[ComicPage] = []
    for index in range(0, len(panels), 4):
        page_number = len(pages) + 1
        pages.append(
            ComicPage(
                page_id=f"PAGE-{page_number:03d}",
                page_size="1024x1536",
                panels=panels[index : index + 4],
            )
        )
    return pages


@dataclass
class BuiltPipeline:
    cleaned_text: str
    resolved_text: str
    style: str
    characters: list[CharacterAsset]
    locations: list[LocationAsset]
    story_plan: ComicStoryPlan | None
    beats: list[BeatUnit]
    beat_asset_snapshots: list[BeatAssetSnapshot]
    panels: list[PanelUnit]
    llm_status: Literal["done", "skipped"]
    llm_detail: str
    node_traces: list[NodeTrace]


def built_pipeline_from_result(result: GenerateResponse) -> BuiltPipeline:
    return BuiltPipeline(
        cleaned_text=result.cleaned_text,
        resolved_text=result.resolved_text,
        style=result.style,
        characters=result.characters,
        locations=result.locations,
        story_plan=result.story_plan,
        beats=result.beats,
        beat_asset_snapshots=result.beat_asset_snapshots,
        panels=result.panels,
        llm_status="done",
        llm_detail="已从已保存结果恢复文本节点状态",
        node_traces=result.node_traces,
    )


def refresh_asset_reference_prompts(characters: list[CharacterAsset], locations: list[LocationAsset], style: str) -> None:
    for character in characters:
        ensure_character_forms(character)
        for form in character.forms:
            variants = ensure_form_visual_variants(form)
            for variant in variants:
                base_variant = base_variant_for_generation(form, variant)
                variant.reference_prompt = character_reference_prompt(character, style, form, variant, base_variant)
            if variants:
                primary = variants[0]
                form.reference_prompt = primary.reference_prompt
                form.reference_image = form.reference_image or primary.reference_image
                form.reference_status = form.reference_status or primary.reference_status
                form.reference_error = form.reference_error or primary.reference_error
            else:
                form.reference_prompt = character_reference_prompt(character, style, form)
        sync_character_primary_form(character)
    for location in locations:
        location.reference_prompt = location_reference_prompt(location, style, locations)


def character_reference_prompt_debug(character: CharacterAsset) -> str:
    ensure_character_forms(character)
    form_prompts = "\n\n".join(
        "\n\n".join(
            (
                f"{character.character_id}/{form.form_id}/{variant.variant_id}｜{character.name}｜{form.form_name}\n"
                f"needs_reference_image: {character.needs_reference_image}\n"
                f"reference_status: {variant.reference_status}\n"
                "[character_reference_prompt]\n"
                f"{variant.reference_prompt or form.reference_prompt or '暂无角色全身定妆图 prompt'}"
            )
            for variant in ensure_form_visual_variants(form)
        )
        for form in character.forms
    )
    fallback_prompt = "[character_reference_prompt]\n暂无角色全身定妆图 prompt"
    return (
        f"{character.character_id}｜{character.name}｜{character.role_type}\n"
        f"needs_reference_image: {character.needs_reference_image}\n"
        f"forms: {len(character.forms)}\n"
        f"{form_prompts or fallback_prompt}"
    )


def update_character_reference_node_trace(built: BuiltPipeline) -> None:
    if not built.characters:
        return
    for character in built.characters:
        ensure_character_forms(character)
    needed = [
        (character, form, variant)
        for character in built.characters
        if character.needs_reference_image
        for form in character.forms
        for variant in ensure_form_visual_variants(form)
    ]
    generated_count = sum(1 for _, _, variant in needed if variant.reference_status == "generated" and variant.reference_image)
    failed_count = sum(1 for _, _, variant in needed if variant.reference_status == "failed")
    pending_count = max(0, len(needed) - generated_count - failed_count)
    skipped_count = sum(1 for character in built.characters if not character.needs_reference_image)
    status: Literal["done", "skipped"] = "done" if needed and generated_count == len(needed) else "skipped"
    detail = (
        f"角色视觉版本定妆图：需要 {len(needed)} 个，已生成 {generated_count} 个，"
        f"待生成 {pending_count} 个，失败 {failed_count} 个，跳过 {skipped_count} 个"
    )
    upsert_node_trace(
        built.node_traces,
        NodeTrace(
            key="character_reference_images",
            name="角色全身定妆图",
            node_type="image",
            status=status,
            detail=detail,
            prompt="\n\n".join(character_reference_prompt_debug(character) for character in built.characters),
            result={
                "characters": [
                    {
                        "character_id": character.character_id,
                        "name": character.name,
                        "role_type": character.role_type,
                        "needs_reference_image": character.needs_reference_image,
                        "reference_reason": character.reference_reason,
                        "reference_prompt": character.reference_prompt,
                        "reference_status": character.reference_status,
                        "reference_image": character.reference_image,
                        "reference_error": character.reference_error,
                        "forms": [form.model_dump() for form in character.forms],
                    }
                    for character in built.characters
                ],
                "summary": {
                    "needed": len(needed),
                    "generated": generated_count,
                    "pending": pending_count,
                    "failed": failed_count,
                    "skipped": skipped_count,
                },
            },
        ),
    )


def refresh_assets_trace_from_result(result: GenerateResponse) -> None:
    for trace in result.node_traces:
        if trace.key != "llm_assets":
            continue
        trace_result = trace.result if isinstance(trace.result, dict) else {}
        previous_backend_assets = trace_result.get("backend_normalized_assets")
        raw_extracted = (
            previous_backend_assets.get("raw_extracted")
            if isinstance(previous_backend_assets, dict)
            else None
        )
        trace.result = {
            **trace_result,
            "backend_normalized_assets": {
                "note": "以下为后端根据 LLM 输出规范化、合并对话级稳定 ID、补 needs_reference_image/reference_reason、参考图 prompt、地点层级和状态字段后的最终资产对象。",
                "characters": [character.model_dump() for character in result.characters],
                "locations": [location.model_dump() for location in result.locations],
                "raw_extracted": raw_extracted or {
                    "characters": [character.model_dump() for character in result.characters],
                    "locations": [location.model_dump() for location in result.locations],
                },
            },
        }
        return


def panel_image_prompt_debug(settings: OpenAISettings, panel: PanelUnit, style: str) -> str:
    return (
        f"{panel.panel_id}｜{panel.panel_type}｜{panel.shot_type}\n"
        f"covered_beat_ids: {', '.join(panel.covered_beat_ids) or '无'}\n"
        "[final_image_prompt]\n"
        f"{build_panel_image_prompt(settings, panel, style)}\n"
        "[panel_image_prompt]\n"
        f"{panel.image_prompt}"
    )


def pending_image_node_trace(built: BuiltPipeline) -> NodeTrace:
    settings = get_openai_settings()
    return NodeTrace(
        key="image_generation",
        name="分镜图片生成",
        node_type="image",
        status="skipped",
        detail="等待前端确认是否继续生成图片",
        prompt="\n\n".join(
            panel_image_prompt_debug(settings, panel, built.style) for panel in built.panels
        ),
        result={
            "pending_panels": [
                {
                    "panel_id": panel.panel_id,
                    "beat_id": panel.beat_id,
                    "covered_beat_ids": panel.covered_beat_ids,
                    "panel_type": panel.panel_type,
                    "shot_type": panel.shot_type,
                    "image_prompt": panel.image_prompt,
                    "final_image_prompt": build_panel_image_prompt(settings, panel, built.style),
                    "characters": panel.characters,
                    "location": panel.location,
                    "image_status": panel.image_status,
                }
                for panel in built.panels
            ],
            "message": "点击同意后将继续调用图片模型生成分镜图",
        },
    )


class PipelineHaltError(RuntimeError):
    pass


class PipelineCancelled(Exception):
    pass


class ImageRetryConfirmationRequired(RuntimeError):
    pass


def cancel_request(request_id: str) -> None:
    with CANCEL_LOCK:
        CANCELLED_REQUEST_IDS.add(request_id)


def mark_request_deleted(request_id: str) -> None:
    with CANCEL_LOCK:
        CANCELLED_REQUEST_IDS.add(request_id)
        DELETED_REQUEST_IDS.add(request_id)


def clear_cancel_request(request_id: str) -> None:
    with CANCEL_LOCK:
        CANCELLED_REQUEST_IDS.discard(request_id)


def request_cancelled(request_id: str) -> bool:
    with CANCEL_LOCK:
        return request_id in CANCELLED_REQUEST_IDS


def request_deleted(request_id: str) -> bool:
    with CANCEL_LOCK:
        return request_id in DELETED_REQUEST_IDS


def ensure_request_can_write(request_id: str) -> None:
    if request_deleted(request_id):
        raise PipelineCancelled("结果已删除，停止后续写入")
    if request_cancelled(request_id):
        raise PipelineCancelled("用户已终止漫画生成")


def raise_if_cancelled(request_id: str) -> None:
    ensure_request_can_write(request_id)


def upsert_node_trace(node_traces: list[NodeTrace], trace: NodeTrace) -> None:
    for index, existing in enumerate(node_traces):
        if existing.key == trace.key:
            node_traces[index] = trace
            return
    node_traces.append(trace)


def text_provider_sequence(settings: OpenAISettings) -> list[tuple[int, OpenAIProvider]]:
    global TEXT_KEY_CURSOR

    providers = list(settings.text_providers or ())
    if not providers:
        return []
    with TEXT_KEY_LOCK:
        start = TEXT_KEY_CURSOR % len(providers)
        TEXT_KEY_CURSOR = (TEXT_KEY_CURSOR + 1) % len(providers)
    return [((start + offset) % len(providers), providers[(start + offset) % len(providers)]) for offset in range(len(providers))]


def text_key_label(index: int) -> str:
    return f"text-key-{index + 1}"


def text_provider_allows_responses(provider: OpenAIProvider) -> bool:
    configured = scoped_env_value(TEXT_ENV_PATH, "OPENAI_TEXT_ENABLE_RESPONSES")
    if configured:
        return parse_bool(configured)
    return "api.openai.com" in provider.base_url.lower()


def text_attempt_failure_reason(errors: list[str]) -> str:
    if not errors:
        return "unknown error"
    chat_errors = [error for error in errors if "Responses API" not in error]
    return chat_errors[-1] if chat_errors else errors[-1]


def openai_post_json(
    settings: OpenAISettings,
    path: str,
    payload: dict[str, Any],
    timeout: float | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    effective_api_key = api_key or settings.api_key
    if not effective_api_key:
        raise RuntimeError("missing api key")
    effective_base_url = (base_url or settings.base_url).rstrip("/")
    effective_timeout = timeout if timeout is not None else settings.timeout
    if effective_timeout <= 0:
        effective_timeout = None

    try:
        with httpx.Client(
            trust_env=False,
            timeout=effective_timeout,
            headers=OPENAI_DEFAULT_HEADERS,
        ) as client:
            response = client.post(
                f"{effective_base_url}/{path.lstrip('/')}",
                headers={
                    "Authorization": f"Bearer {effective_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if "text/event-stream" in content_type:
                return parse_sse_response(response.text)
            return response.json()
    except httpx.HTTPStatusError as exc:
        error_body = exc.response.text
        raise RuntimeError(f"HTTP {exc.response.status_code}: {short_text(error_body, 140)}") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"network error: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("invalid json response") from exc


def parse_sse_response(raw_text: str) -> dict[str, Any]:
    chunks: list[str] = []
    payloads: list[dict[str, Any]] = []

    for line in raw_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if not data or data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            payloads.append(payload)
            content = extract_stream_payload_text(payload)
            if content:
                chunks.append(content)

    text = "".join(chunks).strip()
    if not text:
        text = extract_sse_fallback_text(payloads)
    if not text:
        raise RuntimeError(f"stream response missing text content; events={sse_debug_summary(payloads)}")

    return {
        "choices": [
            {
                "message": {
                    "content": text,
                }
            }
        ],
        "stream_payloads": payloads,
    }


def extract_stream_payload_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if isinstance(choices, list):
        chunks: list[str] = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                chunks.extend(extract_text_value(content))
            message = choice.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                chunks.extend(extract_text_value(content))
            text = choice.get("text")
            chunks.extend(extract_text_value(text))
        if chunks:
            return "".join(chunks)

    event_type = payload.get("type")
    if event_type == "response.output_text.delta":
        return "".join(extract_text_value(payload.get("delta")))
    for key in ("content", "text", "output_text", "delta"):
        chunks = extract_text_value(payload.get(key))
        if chunks:
            return "".join(chunks)
    for key in ("part", "item"):
        chunks = extract_text_value(payload.get(key))
        if chunks:
            return "".join(chunks)
    response = payload.get("response")
    if isinstance(response, dict):
        text = extract_response_text(response)
        if text:
            return text
    return ""


def sse_debug_summary(payloads: list[dict[str, Any]], limit: int = 5) -> str:
    if not payloads:
        return "none"
    summaries = []
    for payload in payloads[-limit:]:
        event_type = payload.get("type") or payload.get("event") or "unknown"
        keys = ",".join(sorted(str(key) for key in payload.keys())[:8])
        error = payload.get("error")
        if isinstance(error, dict):
            message = short_text(str(error.get("message") or error), 80)
            summaries.append(f"{event_type}[{keys}] error={message}")
        else:
            summaries.append(f"{event_type}[{keys}]")
    return " | ".join(summaries)


def extract_text_value(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        chunks: list[str] = []
        for item in value:
            chunks.extend(extract_text_value(item))
        return chunks
    if not isinstance(value, dict):
        return []

    chunks: list[str] = []
    for key in ("text", "content", "output_text", "value", "delta"):
        nested = value.get(key)
        if nested is value:
            continue
        chunks.extend(extract_text_value(nested))
    return chunks


def extract_text_parts(parts: list[Any]) -> list[str]:
    chunks: list[str] = []
    for part in parts:
        chunks.extend(extract_text_value(part))
    return chunks


def extract_sse_fallback_text(payloads: list[dict[str, Any]]) -> str:
    for payload in reversed(payloads):
        text = extract_chat_text(payload)
        if text:
            return text
        text = extract_response_text(payload)
        if text:
            return text
    return ""


def extract_response_text(payload: dict[str, Any]) -> str:
    output_text = payload.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    chunks: list[str] = []
    output = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            chunks.extend(extract_text_value(content))

    return "\n".join(chunk for chunk in chunks if chunk.strip()).strip()


def extract_chat_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return "".join(extract_text_value(content)).strip()


def safe_debug_filename_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")[:80] or "unknown"


def save_llm_parse_failure(
    request_id: str,
    node_key: str,
    node_name: str,
    label: str,
    key_label: str,
    raw_text: str,
    error: Exception,
) -> str:
    if not raw_text:
        return ""
    try:
        failure_dir = ROOT_DIR / "data" / "llm_parse_failures"
        failure_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        filename = "-".join(
            [
                timestamp,
                safe_debug_filename_part(request_id),
                safe_debug_filename_part(node_key),
                safe_debug_filename_part(label),
                safe_debug_filename_part(key_label),
            ]
        )
        path = failure_dir / f"{filename}.txt"
        repaired = repair_json_decode_errors(repair_json_text(raw_text))
        path.write_text(
            "\n".join(
                [
                    f"request_id: {request_id}",
                    f"node_key: {node_key}",
                    f"node_name: {node_name}",
                    f"attempt: {label} / {key_label}",
                    f"error: {error}",
                    "",
                    "=== raw_text ===",
                    raw_text,
                    "",
                    "=== repaired_text ===",
                    repaired,
                ]
            ),
            encoding="utf-8",
        )
        try:
            return str(path.relative_to(ROOT_DIR))
        except ValueError:
            return str(path)
    except Exception:
        return ""


def call_llm_node_payload(
    node_key: str,
    node_name: str,
    system_prompt: str,
    user_prompt: str,
    request_id: str,
) -> tuple[dict[str, Any], Literal["done"], str]:
    raise_if_cancelled(request_id)
    settings = get_openai_settings()
    sequence = text_provider_sequence(settings)
    if not sequence:
        raise PipelineHaltError(f"{node_name} 无法调用大模型：未配置 API_KEY / OPENAI_API_KEY")

    timeout_text = "不设超时" if settings.text_timeout <= 0 else f"超时 {settings.text_timeout:g}s"
    base_payload = {
        "model": settings.text_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    attempts: list[tuple[str, str, dict[str, Any]]] = [
        ("Chat Completions JSON Stream", "chat/completions", {**base_payload, "stream": True}),
        ("Chat Completions JSON", "chat/completions", base_payload),
    ]
    if any(text_provider_allows_responses(provider) for _, provider in sequence):
        attempts.append(
            (
                "Responses API JSON",
                "responses",
                {
                    "model": settings.text_model,
                    "input": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "text": {"format": {"type": "json_object"}},
                },
            )
        )
    call_errors: list[str] = []
    parse_errors: list[str] = []
    total_attempts = len(attempts) * len(sequence)
    attempt_number = 0
    for label, path, payload in attempts:
        for key_index, provider in sequence:
            raise_if_cancelled(request_id)
            attempt_number += 1
            key_label = text_key_label(key_index)
            try:
                set_progress(
                    request_id,
                    node_key,
                    f"正在调用 {settings.text_model}：{node_name}（{label}，{attempt_number}/{total_attempts}，{key_label}，文本 key {len(sequence)} 个轮换，{timeout_text}）",
                )
                response = openai_post_json(
                    settings,
                    path,
                    payload,
                    timeout=settings.text_timeout,
                    api_key=provider.api_key,
                    base_url=provider.base_url,
                )
                raise_if_cancelled(request_id)
                raw_text = extract_response_text(response) if path == "responses" else extract_chat_text(response)
                try:
                    parsed = parse_json_object(raw_text)
                except (ValueError, json.JSONDecodeError) as exc:
                    parse_errors.append(f"{label} {key_label}: {exc}")
                    failure_path = save_llm_parse_failure(
                        request_id,
                        node_key,
                        node_name,
                        label,
                        key_label,
                        raw_text,
                        exc,
                    )
                    failure_suffix = f"，原文已保存：{failure_path}" if failure_path else ""
                    set_progress(
                        request_id,
                        node_key,
                        f"{label} {key_label} 已返回但 JSON 解析失败，准备尝试下一个文本 key 或接口：{short_text(str(exc), 100)}{failure_suffix}",
                    )
                    continue
                raise_if_cancelled(request_id)
                set_progress(request_id, node_key, f"{node_name} 完成：{label}（{key_label}）")
                return parsed, "done", f"{node_name} 已调用 {settings.text_model} 成功（{label}，{key_label}）"
            except RuntimeError as exc:
                call_errors.append(f"{label} {key_label}: {exc}")
                set_progress(request_id, node_key, f"{label} {key_label} 调用失败，准备尝试下一个文本 key 或接口：{short_text(str(exc), 100)}")

    if parse_errors:
        reason = short_text(text_attempt_failure_reason(parse_errors), 140)
        raise PipelineHaltError(f"{node_name} 已调用大模型，但返回 JSON 无法解析：{reason}")

    reason = short_text(text_attempt_failure_reason(call_errors), 140)
    raise PipelineHaltError(f"{node_name} 无法调用大模型：{reason}")


def maybe_truncate_for_llm(text: str, request_id: str, label: str) -> str:
    settings = get_openai_settings()
    if settings.text_max_chars > 0 and len(text) > settings.text_max_chars:
        truncated = text[: settings.text_max_chars]
        set_progress(request_id, "llm_pipeline", f"{label} 截断 LLM 输入：{len(text)} 字 -> {len(truncated)} 字")
        return truncated
    return text


def call_llm_resolve_text(
    cleaned_text: str,
    local_resolved: str,
    request_id: str,
    conversation_context: str = "",
) -> tuple[str, Literal["done", "skipped"], str, str, Any]:
    llm_text = maybe_truncate_for_llm(cleaned_text, request_id, "指代消解节点")
    user_prompt = resolve_text_user_prompt(llm_text, conversation_context)
    payload, status, detail = call_llm_node_payload(
        "llm_resolve",
        "指代消解节点",
        llm_node_system_prompt("指代消解节点"),
        user_prompt,
        request_id,
    )
    resolved = as_text(payload.get("resolved_text"))
    if not resolved:
        raise PipelineHaltError("指代消解节点无法继续：大模型返回结果缺少 resolved_text")
    return resolved, status, detail, user_prompt, payload


def call_llm_assets(
    resolved_text: str,
    request_id: str,
    conversation_context: str = "",
) -> tuple[list[CharacterAsset], list[LocationAsset], Literal["done", "skipped"], str, str, Any]:
    llm_text = maybe_truncate_for_llm(resolved_text, request_id, "基础资产节点")
    user_prompt = assets_user_prompt(llm_text, conversation_context)
    payload, status, detail = call_llm_node_payload(
        "llm_assets",
        "基础资产识别节点",
        llm_node_system_prompt("基础资产识别节点"),
        user_prompt,
        request_id,
    )
    characters = coerce_characters(payload.get("characters"), resolved_text)
    locations = coerce_locations(payload.get("locations"), resolved_text)
    if not characters:
        raise PipelineHaltError("基础资产识别节点无法继续：大模型未返回有效 characters")
    if not locations:
        raise PipelineHaltError("基础资产识别节点无法继续：大模型未返回有效 locations")
    return characters, locations, status, detail, user_prompt, payload


def call_llm_story_plan(
    resolved_text: str,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    request_id: str,
    conversation_context: str = "",
) -> tuple[ComicStoryPlan, Literal["done", "skipped"], str, str, Any]:
    settings = get_openai_settings()
    llm_text = maybe_truncate_for_llm(resolved_text, request_id, "漫画主线规划节点")
    user_prompt = story_plan_user_prompt(llm_text, characters, locations, conversation_context)
    try:
        payload, status, detail = call_llm_node_payload(
            "llm_story_plan",
            "漫画主线规划节点",
            llm_node_system_prompt("漫画主线规划节点"),
            user_prompt,
            request_id,
        )
    except PipelineHaltError as exc:
        story_plan = local_story_plan_from_text(resolved_text, characters, locations, settings.pipeline_max_panels)
        fill_missing_beat_character_states(story_plan, characters)
        fill_missing_beat_location_states(story_plan, locations)
        if "已调用大模型，但返回 JSON 无法解析" in str(exc):
            detail = f"漫画主线规划节点返回 JSON 无法解析，已使用本地兜底规划：{short_text(str(exc), 160)}"
        else:
            detail = f"漫画主线规划节点无法调用大模型，已使用本地兜底规划：{short_text(str(exc), 160)}"
        set_progress(request_id, "llm_story_plan", detail)
        return story_plan, "skipped", detail, user_prompt, {
            "error": str(exc),
            "fallback": "local_story_plan_from_text",
            "story_plan": story_plan.model_dump(),
        }
    story_plan = coerce_story_plan(payload)
    fill_missing_beat_character_states(story_plan, characters)
    fill_missing_beat_location_states(story_plan, locations)
    return story_plan, status, detail, user_prompt, payload


def renumber_panels(panels: list[PanelUnit], start_index: int, style: str) -> list[PanelUnit]:
    for offset, panel in enumerate(panels, start=start_index):
        panel.panel_id = f"P{offset:03d}"
        panel.image_url = svg_data_url(offset, panel.original_text, style, panel.panel_type, panel.shot_type)
    return panels


def call_llm_panels_for_beat(
    beat: ComicStoryBeat,
    beat_index: int,
    snapshot: BeatAssetSnapshot | None,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    style: str,
    request_id: str,
) -> tuple[list[PanelUnit], Literal["done", "skipped"], str, str, Any]:
    user_prompt = panels_for_beat_user_prompt(beat, locations, style, snapshot)
    try:
        payload, status, detail = call_llm_node_payload(
            "llm_panels",
            f"分镜拆解节点 {beat.beat_id}",
            llm_node_system_prompt("分镜拆解节点"),
            user_prompt,
            request_id,
        )
    except PipelineHaltError as exc:
        panels = local_panels_for_beat(beat, beat_index, snapshot, characters, locations, style)
        detail = f"分镜拆解节点 {beat.beat_id} 无法调用大模型，已使用本地兜底分镜：{short_text(str(exc), 160)}"
        set_progress(request_id, "llm_panels", detail)
        return panels, "skipped", detail, user_prompt, {
            "error": str(exc),
            "fallback": "local_panels_for_beat",
            "panels": [panel.model_dump() for panel in panels],
        }
    panels = coerce_panels(
        payload.get("panels"),
        characters,
        locations,
        style,
        beat,
        snapshot=snapshot,
    )
    if not panels:
        panels = local_panels_for_beat(beat, beat_index, snapshot, characters, locations, style)
        detail = f"分镜拆解节点 {beat.beat_id} 未返回有效 panels，已使用本地兜底分镜"
        set_progress(request_id, "llm_panels", detail)
        return panels, "skipped", detail, user_prompt, {
            "llm_payload": payload,
            "fallback": "local_panels_for_beat",
            "panels": [panel.model_dump() for panel in panels],
        }
    validate_beat_panel_coverage(beat, panels, beat_index)
    for panel in panels:
        panel.beat_id = beat.beat_id
    return panels, status, detail, user_prompt, payload


def as_text(value: Any, fallback: str = "") -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if value is None:
        return fallback
    return str(value).strip() or fallback


def as_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [as_text(item) for item in value if as_text(item)]
    if isinstance(value, str) and value.strip():
        return [item.strip() for item in re.split(r"[、,，/]", value) if item.strip()]
    return []


def split_loose_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [as_text(item) for item in value if as_text(item)]
    if isinstance(value, str) and value.strip():
        return [item.strip(" 　。；;，,、") for item in re.split(r"[、,，/；;\n]", value) if item.strip(" 　。；;，,、")]
    return []


def is_temporary_location_state_text(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    return any(word in compact for word in TEMPORARY_LOCATION_STATE_WORDS)


def coerce_location_stable_elements(item: dict[str, Any], visual_anchor: str = "") -> list[str]:
    raw_values = (
        item.get("stable_elements")
        or item.get("stable_assets")
        or item.get("fixed_elements")
        or item.get("core_elements")
        or item.get("key_elements")
        or item.get("地点内稳定资产")
        or item.get("稳定资产")
        or item.get("固定元素")
        or item.get("核心元素")
        or item.get("关键元素")
        or item.get("内部资产")
    )
    candidates = split_loose_string_list(raw_values)
    if not candidates and visual_anchor:
        candidates = [
            fragment
            for fragment in split_loose_string_list(visual_anchor)
            if 2 <= len(fragment) <= 18 and not any(word in fragment for word in ("保持", "一致", "稳定空间", "主色调"))
        ]

    elements: list[str] = []
    for element in candidates:
        normalized = re.sub(r"\s+", "", element)
        if not normalized or len(normalized) > 24:
            continue
        if is_temporary_location_state_text(normalized):
            continue
        if normalized not in elements:
            elements.append(normalized)
    return elements[:12]


def extract_stable_elements_from_context(name: str, text: str) -> list[str]:
    source = location_source_text_from_resolved_text(name, "", text) or text[:240]
    candidates = (
        "温泉池",
        "温泉",
        "水汽",
        "硫磺水汽",
        "古树",
        "树木",
        "灌木丛",
        "灌木",
        "藤蔓",
        "红浆果",
        "浆果",
        "玻璃箱",
        "展示台",
        "升降装置",
        "观众席",
        "座位",
        "培养皿",
        "实验设备",
        "金属墙面",
        "长餐桌",
        "水晶灯",
        "红绒毯",
        "入口",
        "窗户",
    )
    elements: list[str] = []
    for candidate in candidates:
        if candidate in source and not is_temporary_location_state_text(candidate):
            elements.append(candidate)
    return elements[:8]


def as_bool(value: Any, fallback: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "y", "1", "需要", "是", "生成", "需要生成"}:
            return True
        if normalized in {"false", "no", "n", "0", "不需要", "否", "不生成", "无需生成"}:
            return False
    return fallback


def default_needs_reference_image(role_type: str, index: int) -> bool:
    if any(word in role_type for word in ("主要", "主角", "男主", "女主", "核心", "主线")):
        return True
    if any(word in role_type for word in ("配角", "路人", "群体", "群众", "观众")):
        return False
    return index == 1


def should_force_character_reference(name: str, role_type: str, resolved_text: str) -> bool:
    if not name:
        return False
    if any(word in role_type for word in ("主要", "主角", "男主", "女主", "核心", "主线")):
        return True
    if any(word in role_type for word in ("路人", "群体", "群众", "观众", "众人", "围观")):
        return False
    if any(word in name for word in ("路人", "众人", "观众", "客人们", "人群", "同学们", "村民们")):
        return False
    occurrences = resolved_text.count(name)
    if occurrences >= 2:
        return True
    role_drivers = ("拍卖师", "主持人", "司仪", "讲解员", "医生", "老师", "班主任", "司机", "守卫", "保镖", "黑衣男人")
    if any(word in name for word in role_drivers) and re.search(rf"{re.escape(name)}[^。！？\n]{{0,16}}(说|问|喊|介绍|宣布|示意|扬手|看着)", resolved_text):
        return True
    return False


def character_appearance_text(
    gender: str,
    hair: str,
    facial_features: str,
    body_type: str,
    height: str,
    fallback: str,
) -> str:
    parts = []
    if gender:
        parts.append(f"性别:{gender}")
    if hair:
        parts.append(f"发型发色:{hair}")
    if facial_features:
        parts.append(f"五官特征:{facial_features}")
    if body_type:
        parts.append(f"身材体型:{body_type}")
    if height:
        parts.append(f"身高:{height}")
    if fallback and fallback != "原文未明确":
        parts.append(f"补充外观:{fallback}")
    return "；".join(parts) or fallback or "原文未明确"


def text_looks_like_character_prop_fragment(text: str) -> bool:
    compact = re.sub(r"\s+", "", text or "")
    if not compact:
        return False
    if not any(word in compact for word in CHARACTER_PROP_FRAGMENT_WORDS):
        return False
    if any(word in compact for word in ("周身", "全身", "覆盖全身", "覆盖周身", "龙形本体", "龙身")):
        return False
    return not any(word in compact for word in CHARACTER_BODY_EVIDENCE_WORDS)


def sanitize_character_prop_fragment_field(text: str, *, replacement: str = "") -> str:
    return replacement if text_looks_like_character_prop_fragment(text) else text


def merge_body_type_and_height(body_type: str, height: str) -> str:
    clean_body = sanitize_character_prop_fragment_field(body_type)
    clean_height = sanitize_character_prop_fragment_field(height)
    if not clean_height:
        return clean_body
    if not clean_body:
        return clean_height
    if clean_height in clean_body or clean_body in clean_height:
        return clean_body
    return f"{clean_body}；体量:{clean_height}"


def identity_alias_supported(name: str, alias: str, resolved_text: str) -> bool:
    name_compact = re.sub(r"\s+", "", name or "")
    alias_compact = re.sub(r"\s+", "", alias or "")
    if not name_compact or not alias_compact:
        return False
    non_human_to_human = (
        any(word in name_compact for word in NON_HUMAN_ALIAS_WORDS)
        and any(word in alias_compact for word in HUMAN_ALIAS_WORDS)
    ) or (
        any(word in alias_compact for word in NON_HUMAN_ALIAS_WORDS)
        and any(word in name_compact for word in HUMAN_ALIAS_WORDS)
    )
    if not non_human_to_human:
        return True
    link_words = "|".join(re.escape(word) for word in IDENTITY_LINK_WORDS)
    pattern = rf"{re.escape(name_compact)}[^。！？\n]{{0,24}}({link_words})|{re.escape(alias_compact)}[^。！？\n]{{0,24}}({link_words})"
    return bool(re.search(pattern, re.sub(r"\s+", "", resolved_text or "")))


def coerce_characters(value: Any, resolved_text: str) -> list[CharacterAsset]:
    characters: list[CharacterAsset] = []
    if isinstance(value, list):
        for item in value[:8]:
            if not isinstance(item, dict):
                continue
            name = normalize_character_name(as_text(item.get("name")))
            if not name or any(word in name for word in LOCATION_WORDS + INVALID_CHARACTER_NAME_PARTS):
                continue
            aliases = [
                alias
                for alias in as_string_list(item.get("aliases") or item.get("alias") or item.get("别名"))
                if alias and alias != name and identity_alias_supported(name, alias, resolved_text)
            ]
            gender = as_text(item.get("gender") or item.get("sex"))
            hair = as_text(item.get("hair") or item.get("hair_color") or item.get("hairstyle"))
            facial_features = as_text(item.get("facial_features") or item.get("face") or item.get("features"))
            body_type = as_text(item.get("body_type") or item.get("build") or item.get("figure"))
            body_type = merge_body_type_and_height(body_type, as_text(item.get("height") or item.get("身高")))
            height = ""
            clothing = as_text(item.get("clothing") or item.get("current_clothing") or item.get("服装"))
            raw_appearance = as_text(item.get("appearance"), "原文未明确")
            index = len(characters) + 1
            role_type = as_text(item.get("role_type"), "剧情角色")
            needs_reference_image = as_bool(
                item.get("needs_reference_image"),
                default_needs_reference_image(role_type, index),
            )
            if not needs_reference_image and should_force_character_reference(name, role_type, resolved_text):
                needs_reference_image = True
            reference_reason = as_text(
                item.get("reference_reason"),
                "主要/核心角色需要保持连续漫画视觉一致性" if needs_reference_image else "非主要角色无需生成定妆参考图",
            )
            if needs_reference_image and any(word in reference_reason for word in ("不需要", "无需", "不生成")):
                reference_reason = "正文中多次出现或承担对白/动作/剧情推动，需要保持连续漫画视觉一致性"
            appearance = character_appearance_text(
                gender,
                hair,
                facial_features,
                body_type,
                height,
                raw_appearance,
            )
            forms: list[CharacterForm] = []
            raw_forms = item.get("forms")
            if isinstance(raw_forms, list):
                for form_index, raw_form in enumerate(raw_forms[:5], start=1):
                    if not isinstance(raw_form, dict):
                        continue
                    form_id = as_text(raw_form.get("form_id") or raw_form.get("id") or raw_form.get("形态ID"))
                    form_name = as_text(raw_form.get("form_name") or raw_form.get("name") or raw_form.get("形态名"))
                    form_type = as_text(raw_form.get("form_type") or raw_form.get("type") or raw_form.get("形态类型"))
                    form_gender = as_text(raw_form.get("gender") or raw_form.get("sex") or raw_form.get("性别"))
                    form_age_appearance = as_text(raw_form.get("age_appearance") or raw_form.get("age") or raw_form.get("年龄感"))
                    form_hair = as_text(raw_form.get("hair") or raw_form.get("hair_color") or raw_form.get("hairstyle") or raw_form.get("发型发色"))
                    form_facial_features = as_text(raw_form.get("facial_features") or raw_form.get("face") or raw_form.get("features") or raw_form.get("五官特征"))
                    form_body_type = as_text(raw_form.get("body_type") or raw_form.get("build") or raw_form.get("figure") or raw_form.get("身材体型"))
                    form_body_type = merge_body_type_and_height(
                        form_body_type,
                        as_text(raw_form.get("height") or raw_form.get("身高")),
                    )
                    form_height = ""
                    form_clothing = sanitize_character_prop_fragment_field(
                        as_text(raw_form.get("clothing") or raw_form.get("服装")),
                        replacement="沿用上一视觉版本服装",
                    )
                    source_text = as_text(raw_form.get("source_text") or raw_form.get("依据"))
                    raw_visual_variants = raw_form.get("visual_variants")
                    visual_variants: list[CharacterVisualVariant] = []
                    if isinstance(raw_visual_variants, list):
                        for raw_variant in raw_visual_variants[:5]:
                            if not isinstance(raw_variant, dict):
                                continue
                            variant_id = as_text(raw_variant.get("variant_id") or raw_variant.get("id") or raw_variant.get("视觉版本ID"))
                            clothing = sanitize_character_prop_fragment_field(
                                as_text(raw_variant.get("clothing") or raw_variant.get("outfit") or raw_variant.get("服装")),
                                replacement="沿用上一视觉版本服装",
                            )
                            hair = as_text(raw_variant.get("hair") or raw_variant.get("hairstyle") or raw_variant.get("hair_color") or raw_variant.get("发型发色"))
                            if not any((clothing, hair)):
                                continue
                            visual_variants.append(
                                CharacterVisualVariant(
                                    variant_id=variant_id,
                                    outfit=clothing,
                                    hairstyle=hair,
                                )
                            )
                    if not visual_variants and (form_hair or form_clothing):
                        visual_variants.append(
                            CharacterVisualVariant(
                                outfit=form_clothing,
                                hairstyle=form_hair,
                            )
                        )
                    if not any(
                        (
                            form_name,
                            form_type,
                            form_gender,
                            form_age_appearance,
                            form_hair,
                            form_facial_features,
                            form_body_type,
                            form_height,
                            form_clothing,
                            source_text,
                        )
                    ):
                        continue
                    forms.append(
                        CharacterForm(
                            form_id=form_id or f"F{form_index:03d}",
                            form_name=form_name or (DEFAULT_FORM_NAME if form_index == 1 else f"形态{form_index}"),
                            form_type=form_type,
                            gender=form_gender,
                            age_appearance=form_age_appearance,
                            hair=form_hair,
                            facial_features=form_facial_features,
                            body_type=form_body_type,
                            height=form_height,
                            clothing=form_clothing,
                            source_text=source_text,
                            visual_variants=visual_variants,
                            reference_status="pending" if needs_reference_image else "skipped",
                            reference_error="" if needs_reference_image else reference_reason,
                        )
                    )
            character = CharacterAsset(
                character_id=f"C{index:03d}",
                name=name,
                aliases=aliases,
                role_type=role_type,
                needs_reference_image=needs_reference_image,
                reference_reason=reference_reason,
                reference_status="pending" if needs_reference_image else "skipped",
                reference_error="" if needs_reference_image else reference_reason,
                gender=gender,
                hair=hair,
                facial_features=facial_features,
                body_type=body_type,
                height=height,
                clothing=clothing,
                appearance=appearance,
                forms=forms,
            )
            ensure_character_forms(character)
            characters.append(character)
    return characters


def find_location_asset(locations: list[LocationAsset], location_id: str = "", name: str = "") -> LocationAsset | None:
    if location_id:
        found = next((location for location in locations if location.location_id == location_id), None)
        if found:
            return found
    if name:
        return next((location for location in locations if location.name == name), None)
    return None


def locations_in_text(locations: list[LocationAsset], text: str) -> list[LocationAsset]:
    return [location for location in locations if location.name and location.name in text]


def most_specific_location(locations: list[LocationAsset]) -> LocationAsset | None:
    if not locations:
        return None
    return sorted(
        locations,
        key=lambda location: len(location.name),
        reverse=True,
    )[0]


def coerce_location_hierarchy(item: dict[str, Any]) -> str:
    hierarchy = as_text(
        item.get("location_hierarchy")
        or item.get("地点层级关系")
        or item.get("hierarchy")
    )
    if hierarchy:
        return hierarchy

    legacy_parts = [
        as_text(item.get("spatial_relation")),
        as_text(item.get("environment_inheritance") or item.get("environment_relation")),
    ]
    parent_name = as_text(item.get("parent_location_name") or item.get("parent_location"))
    if parent_name:
        legacy_parts.insert(0, f"上级/外层地点：{parent_name}")
    return "；".join(part for part in legacy_parts if part)


def coerce_locations(value: Any, resolved_text: str) -> list[LocationAsset]:
    locations: list[LocationAsset] = []
    if isinstance(value, list):
        for index, item in enumerate(value[:6], start=1):
            if not isinstance(item, dict):
                continue
            name = as_text(item.get("name"))
            if not name:
                continue
            visual_anchor = as_text(item.get("visual_anchor"), "保持空间布局、主色调和核心道具一致")
            source_text = as_text(item.get("source_text") or item.get("依据"))
            if not source_text:
                source_text = location_source_text_from_resolved_text(name, visual_anchor, resolved_text)
            stable_elements = coerce_location_stable_elements(item, visual_anchor)
            locations.append(
                LocationAsset(
                    location_id=f"L{index:03d}",
                    name=name,
                    visual_anchor=visual_anchor,
                    stable_elements=stable_elements,
                    source_text=source_text,
                    location_hierarchy=coerce_location_hierarchy(item),
                )
            )
    return locations


def sync_panel_location_refs_from_assets(panels: list[PanelUnit], locations: list[LocationAsset]) -> None:
    by_id = {location.location_id: location for location in locations}
    by_name = {location.name: location for location in locations}
    for panel in panels:
        ref = panel.location_ref
        if not ref:
            continue
        location = by_id.get(ref.location_id) or by_name.get(ref.name) or by_name.get(panel.location)
        if not location:
            continue
        ref.location_hierarchy = location.location_hierarchy
        if location.reference_image:
            ref.reference_image = location.reference_image


def sync_panel_reference_images_from_assets(
    panels: list[PanelUnit],
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    snapshots: list[BeatAssetSnapshot] | None = None,
) -> None:
    characters_by_id = {character.character_id: character for character in characters}
    characters_by_name = {character.name: character for character in characters}
    states_by_beat = {
        snapshot.beat_id: {state.state_id: state for state in snapshot.character_states}
        for snapshot in (snapshots or [])
    }
    for panel in panels:
        for ref in panel.character_refs:
            character = characters_by_id.get(ref.character_id) or characters_by_name.get(ref.name)
            if not character:
                continue
            form = find_character_form(character, ref.form_id, ref.form_name)
            ref.form_id = form.form_id
            ref.form_name = form.form_name
            state = states_by_beat.get(panel.beat_id, {}).get(ref.state_id)
            variant = select_character_visual_variant_for_panel(form, ref, panel, state)
            ref.variant_id = variant.variant_id
            if variant.reference_image and variant.reference_status == "generated":
                ref.reference_image = variant.reference_image
            elif form.reference_image:
                ref.reference_image = form.reference_image
    sync_panel_location_refs_from_assets(panels, locations)


def refresh_result_assets(result: GenerateResponse) -> GenerateResponse:
    restore_asset_images_from_disk(result.request_id, result.characters, result.locations)
    restore_panel_images_from_disk(result.request_id, result.panels)
    sync_panel_location_refs_from_assets(result.panels, result.locations)
    sync_panel_reference_images_from_assets(result.panels, result.characters, result.locations, result.beat_asset_snapshots)
    for page in result.pages:
        restore_panel_images_from_disk(result.request_id, page.panels)
        sync_panel_location_refs_from_assets(page.panels, result.locations)
        sync_panel_reference_images_from_assets(page.panels, result.characters, result.locations, result.beat_asset_snapshots)
    refresh_asset_reference_prompts(result.characters, result.locations, result.style)
    refresh_assets_trace_from_result(result)
    restored_built = built_pipeline_from_result(result)
    update_character_reference_node_trace(restored_built)
    result.node_traces = restored_built.node_traces
    ensure_result_node_trace_completeness(result)
    normalize_stale_running_node_traces(result)
    restore_interrupted_text_partial_state(result)
    restore_incomplete_image_generation_state(result)
    normalize_asset_reference_detail_leak(result)
    return result


def coerce_story_plan(value: Any) -> ComicStoryPlan:
    if not isinstance(value, dict):
        raise PipelineHaltError("漫画主线规划节点无法继续：大模型返回结果不是 JSON 对象")

    beats: list[ComicStoryBeat] = []
    raw_beats = value.get("must_show_beats")
    if isinstance(raw_beats, list):
        for item in raw_beats:
            if not isinstance(item, dict):
                continue
            source_text = as_text(item.get("source_text"))
            summary = as_text(item.get("summary"))
            if not source_text and not summary:
                continue
            character_states = coerce_story_character_states(item.get("character_states") or item.get("character_state"))
            location_states = coerce_story_location_states(
                item.get("location_states") or item.get("location_state") or item.get("地点状态")
            )
            compressed_info = coerce_compressed_info(item.get("compressed_info"))
            beats.append(
                ComicStoryBeat(
                    beat_id=as_text(item.get("beat_id"), f"B{len(beats) + 1:03d}"),
                    source_text=source_text or summary,
                    summary=summary or short_text(source_text, 48),
                    location_name=as_text(item.get("location_name") or item.get("primary_location_name") or item.get("location")),
                    character_names=as_string_list(item.get("character_names") or item.get("characters")),
                    visual_reason=as_text(item.get("visual_reason")),
                    compressed_info=compressed_info,
                    character_states=character_states,
                    location_states=location_states,
                )
            )

    if not beats:
        raise PipelineHaltError("漫画主线规划节点无法继续：大模型未返回有效 must_show_beats")

    skips: list[ComicSkipPlan] = []
    raw_skips = value.get("skip_for_comic")
    if isinstance(raw_skips, list):
        for item in raw_skips[:12]:
            if not isinstance(item, dict):
                continue
            source_text = as_text(item.get("source_text"))
            reason = as_text(item.get("reason"))
            if not source_text and not reason:
                continue
            skips.append(
                ComicSkipPlan(
                    source_text=source_text or reason,
                    reason=reason or "不适合单独漫画展示",
                )
            )

    return ComicStoryPlan(
        comic_logline=as_text(value.get("comic_logline"), beats[0].summary),
        adaptation_goal=as_text(value.get("adaptation_goal"), "围绕必须画出的剧情节拍完成本章漫画改编"),
        must_show_beats=beats,
        skip_for_comic=skips,
        emotional_arc=as_string_list(value.get("emotional_arc")),
        visual_continuity_notes=as_string_list(value.get("visual_continuity_notes")),
    )


def local_story_plan_from_text(
    resolved_text: str,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    max_panels: int,
) -> ComicStoryPlan:
    sentences = split_sentences(resolved_text)
    if not sentences:
        sentences = [resolved_text.strip()] if resolved_text.strip() else []
    limit = min(max(4, min(max_panels, 8)), MAX_STORY_BEATS)
    selected = select_panel_sentences(sentences, limit=limit)
    if not selected:
        selected = [short_text(resolved_text, 120) or "正文关键剧情"]

    character_names = [character.name for character in characters]
    beats: list[ComicStoryBeat] = []
    for sentence in selected:
        matched_locations = locations_in_text(locations, sentence)
        primary_location = most_specific_location(matched_locations) or (locations[0] if locations else None)
        visible_characters = names_in_context(sentence, character_names)
        if not visible_characters and len(characters) == 1:
            visible_characters = [characters[0].name]
        beats.append(
            ComicStoryBeat(
                beat_id=f"B{len(beats) + 1:03d}",
                source_text=sentence,
                summary=short_text(sentence, 48),
                location_name=primary_location.name if primary_location else "",
                supporting_location_names=[
                    location.name
                    for location in matched_locations
                    if primary_location and location.location_id != primary_location.location_id
                ],
                character_names=visible_characters,
                visual_reason="本地兜底：该句包含可视化剧情、动作、对白或关键情绪，适合作为漫画必画节拍。",
                suggested_panel_count=1,
            )
        )

    return ComicStoryPlan(
        comic_logline=short_text(selected[0], 80),
        adaptation_goal="大模型不可用或返回无效时的本地兜底规划：按正文关键句保留主要动作、对白和情绪转折，继续生成漫画。",
        must_show_beats=beats,
        skip_for_comic=[],
        emotional_arc=[short_text(sentence, 28) for sentence in selected[:5]],
        visual_continuity_notes=["本地兜底规划已尽量沿用基础资产中的角色、形态、服装和地点。"],
    )


def coerce_story_location_states(value: Any) -> list[StoryLocationState]:
    states: list[StoryLocationState] = []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return states
    for item in value[:8]:
        if not isinstance(item, dict):
            continue
        name = as_text(item.get("name") or item.get("location_name") or item.get("地点名"))
        if not name:
            continue
        states.append(
            StoryLocationState(
                name=name,
                current_state=as_text(
                    item.get("current_state")
                    or item.get("location_state")
                    or item.get("state_note")
                    or item.get("note")
                    or item.get("当前状态")
                ),
                source_text=as_text(item.get("source_text") or item.get("state_source_text") or item.get("evidence_text") or item.get("状态依据")),
            )
        )
    return states


def coerce_story_character_states(value: Any) -> list[StoryCharacterState]:
    states: list[StoryCharacterState] = []
    if not isinstance(value, list):
        return states
    for item in value[:8]:
        if not isinstance(item, dict):
            continue
        name = normalize_character_name(as_text(item.get("name") or item.get("character_name") or item.get("角色名")))
        if not name:
            continue
        states.append(
            StoryCharacterState(
                name=name,
                form_id=as_text(item.get("form_id") or item.get("形态ID")),
                form_name=as_text(item.get("form_name") or item.get("形态名")),
                variant_id=as_text(item.get("variant_id") or item.get("视觉版本ID")),
                hair=as_text(item.get("hair") or item.get("current_hair") or item.get("发型")),
                clothing=as_text(item.get("clothing") or item.get("current_clothing") or item.get("服装")),
                clothing_source_text=as_text(item.get("clothing_source_text") or item.get("source_text") or item.get("服装依据")),
                state_note=as_text(item.get("state_note") or item.get("note") or item.get("状态说明")),
            )
        )
    return states


def coerce_compressed_info(value: Any) -> list[ComicCompressedInfo]:
    items: list[ComicCompressedInfo] = []
    if not isinstance(value, list):
        return items
    for item in value[:8]:
        if not isinstance(item, dict):
            continue
        source_text = as_text(item.get("source_text"))
        caption = as_text(item.get("caption") or item.get("text"))
        if not source_text or not caption:
            continue
        items.append(
            ComicCompressedInfo(
                source_text=source_text,
                caption=caption,
                reason=as_text(item.get("reason") or item.get("usage_hint")),
            )
        )
    return items


def fill_missing_beat_character_states(story_plan: ComicStoryPlan, characters: list[CharacterAsset]) -> None:
    character_by_name = {character.name: character for character in characters}
    last_clothing_by_form: dict[tuple[str, str], str] = {}
    last_hair_by_form: dict[tuple[str, str], str] = {}
    last_form_by_name: dict[str, tuple[str, str]] = {}
    for character in characters:
        forms = ensure_character_forms(character)
        if forms:
            last_form_by_name[character.name] = (forms[0].form_id, forms[0].form_name)
            if forms[0].hair:
                last_hair_by_form[(character.name, forms[0].form_id)] = forms[0].hair
            if forms[0].clothing:
                last_clothing_by_form[(character.name, forms[0].form_id)] = forms[0].clothing

    for beat in story_plan.must_show_beats:
        states_by_name = {state.name: state for state in beat.character_states}
        for name in beat.character_names:
            if name not in character_by_name:
                continue
            character = character_by_name[name]
            state = states_by_name.get(name)
            if state:
                form = find_character_form(character, state.form_id, state.form_name)
                state.form_id = state.form_id or form.form_id
                state.form_name = state.form_name or form.form_name
                variants = ensure_form_visual_variants(form)
                if variants and not state.variant_id:
                    state.variant_id = variants[0].variant_id
                last_form_by_name[name] = (state.form_id, state.form_name)
                if state.hair:
                    last_hair_by_form[(name, state.form_id)] = state.hair
                if state.clothing:
                    last_clothing_by_form[(name, state.form_id)] = state.clothing
                    continue
            inherited_form_id, inherited_form_name = last_form_by_name.get(name, (DEFAULT_FORM_ID, DEFAULT_FORM_NAME))
            state = states_by_name.get(name)
            inherited_form = find_character_form(character, inherited_form_id, inherited_form_name)
            inherited_variants = ensure_form_visual_variants(inherited_form)
            inherited_variant = inherited_variants[0] if inherited_variants else None
            fallback_hair = last_hair_by_form.get((name, inherited_form.form_id)) or inherited_form.hair
            fallback_clothing = last_clothing_by_form.get((name, inherited_form.form_id)) or inherited_form.clothing
            if not fallback_hair and not fallback_clothing:
                continue
            beat.character_states.append(
                StoryCharacterState(
                    name=name,
                    form_id=inherited_form_id,
                    form_name=inherited_form_name,
                    variant_id=inherited_variant.variant_id if inherited_variant else "",
                    hair=fallback_hair,
                    clothing=fallback_clothing,
                    clothing_source_text="基础资产当前形态服装/发型" if fallback_clothing == inherited_form.clothing and fallback_hair == inherited_form.hair else "继承上一剧情节拍服装/发型",
                    state_note="",
                )
            )
def match_location_name_for_plan(name: str, locations: list[LocationAsset]) -> str:
    if not name:
        return ""
    exact = find_location_asset(locations, name=name)
    if exact:
        return exact.name
    contained_matches = [
        (len(location.name), location.name)
        for location in locations
        if location.name and location.name in name
    ]
    if contained_matches:
        return sorted(contained_matches, reverse=True)[0][1]
    shorthand_matches = [
        (len(location.name), location.name)
        for location in locations
        if location.name and name in location.name
    ]
    if shorthand_matches:
        return sorted(shorthand_matches)[0][1]
    return name


def fill_missing_beat_location_states(story_plan: ComicStoryPlan, locations: list[LocationAsset]) -> None:
    location_by_name = {location.name: location for location in locations}
    last_state_by_name: dict[str, StoryLocationState] = {}
    for beat in story_plan.must_show_beats:
        beat.location_name = match_location_name_for_plan(beat.location_name, locations)

        normalized_states: list[StoryLocationState] = []
        for state in beat.location_states:
            state.name = match_location_name_for_plan(state.name, locations)
            if state.name not in location_by_name:
                if beat.location_name in location_by_name:
                    state.name = beat.location_name
                else:
                    continue
            previous = last_state_by_name.get(state.name)
            if previous:
                if not state.current_state:
                    state.current_state = previous.current_state
            normalized_states.append(state)
            last_state_by_name[state.name] = state
        beat.location_states = normalized_states

        required_names = [beat.location_name]
        seen = {state.name for state in beat.location_states}
        for name in required_names:
            if not name or name in seen or name not in location_by_name:
                continue
            previous = last_state_by_name.get(name)
            if previous:
                state = StoryLocationState(
                    name=name,
                    current_state=previous.current_state,
                    source_text=previous.source_text,
                )
            else:
                state = StoryLocationState(
                    name=name,
                    current_state="沿用地点基础状态",
                    source_text="基础地点资产",
                )
            beat.location_states.append(state)
            last_state_by_name[name] = state
            seen.add(name)


def story_plan_to_beats(
    story_plan: ComicStoryPlan,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
) -> list[BeatUnit]:
    beats: list[BeatUnit] = []
    for beat in story_plan.must_show_beats:
        source = beat.source_text or beat.summary
        beats.append(
            BeatUnit(
                beat_id=beat.beat_id,
                beat_text=source,
                summary=beat.summary,
                target_panel_count=1,
                included_beat_ids=[beat.beat_id],
                beat_title=beat.beat_id,
                location_name=beat.location_name,
                character_names=beat.character_names,
                beat_goal=beat.visual_reason,
            )
        )
    if not beats:
        raise PipelineHaltError("节拍整理无法继续：漫画主线规划没有有效 must_show_beats")
    return beats


def validate_beat_panel_coverage(beat: ComicStoryBeat, panels: list[PanelUnit], beat_index: int) -> None:
    if not beat.beat_id:
        raise PipelineHaltError(f"分镜拆解节点 B{beat_index:03d} 无法继续：当前 beat 缺少 beat_id")
    covered_beat_ids = {beat_id for panel in panels for beat_id in panel.covered_beat_ids if beat_id == beat.beat_id}
    if beat.beat_id not in covered_beat_ids:
        raise PipelineHaltError(f"分镜拆解节点 {beat.beat_id} 无法继续：当前 beat 没有被任何分镜覆盖")


def local_panels_for_beat(
    beat: ComicStoryBeat,
    beat_index: int,
    snapshot: BeatAssetSnapshot | None,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    style: str,
) -> list[PanelUnit]:
    original_text = beat.source_text or beat.summary or f"剧情节拍 {beat_index}"
    panel_type = "对白推进" if extract_display_text(original_text) else "剧情推进"
    known_names = [state.name for state in snapshot.character_states] if snapshot else [character.name for character in characters]
    display_texts = infer_display_texts(original_text, panel_type)
    visible_characters = unique_names(
        [name for name in beat.character_names if name in known_names]
        + infer_visible_characters(original_text, original_text, known_names, display_texts, panel_type)
    )[:4]
    display_texts = apply_default_dialogue_speakers(display_texts, visible_characters)
    shot_type = refine_shot_type(original_text, panel_type, visible_characters, "")
    location_name = beat.location_name or (snapshot.location_state.name if snapshot and snapshot.location_state else "")
    if not location_name and locations:
        matched_locations = locations_in_text(locations, original_text)
        location_name = (most_specific_location(matched_locations) or locations[0]).name
    location_name = location_name or "未明确地点"
    character_refs = []
    if snapshot:
        visible_set = set(visible_characters)
        for state in snapshot.character_states:
            if state.name in visible_set:
                character_refs.append(
                    {
                        "character_id": state.character_id,
                        "state_id": state.state_id,
                        "form_id": state.form_id,
                        "form_name": state.form_name,
                        "variant_id": state.variant_id,
                        "name": state.name,
                    }
                )
    location_ref = None
    if snapshot and snapshot.location_state:
        location_ref = {
            "location_id": snapshot.location_state.location_id,
            "state_id": snapshot.location_state.state_id,
            "name": snapshot.location_state.name,
        }
    panels = coerce_panels(
        [
            {
                "original_text": original_text,
                "plot_content": beat.summary or short_text(original_text, 72),
                "covered_beat_ids": [beat.beat_id],
                "panel_type": panel_type,
                "shot_type": shot_type,
                "display_texts": [item.model_dump() for item in display_texts],
                "characters": visible_characters,
                "location": location_name,
                "character_refs": character_refs,
                "location_ref": location_ref,
            }
        ],
        characters,
        locations,
        style,
        beat,
        snapshot=snapshot,
    )
    if panels:
        return panels
    return [
        PanelUnit(
            panel_id="P001",
            beat_id=beat.beat_id or f"B{beat_index:03d}",
            covered_beat_ids=[beat.beat_id or f"B{beat_index:03d}"],
            panel_type=panel_type,
            shot_type=shot_type,
            plot_content=beat.summary or short_text(original_text, 72),
            original_text=original_text,
            display_texts=display_texts,
            characters=visible_characters,
            location=location_name,
            image_prompt=default_panel_image_prompt(
                style,
                panel_type,
                short_text(original_text, 72),
                shot_type,
                visible_characters,
                location_name,
            ),
            image_url=svg_data_url(1, original_text, style, panel_type, shot_type),
            location_ref=coerce_location_ref(location_ref, snapshot) if location_ref else None,
        )
    ]


def coerce_display_texts(value: Any, context: str = "") -> list[DisplayText]:
    texts: list[DisplayText] = []
    if isinstance(value, list):
        for item in value[:4]:
            if not isinstance(item, dict):
                continue
            text = clean_display_text_value(as_text(item.get("text")))
            if not text:
                continue
            embedded_speaker, text = split_embedded_speaker(text)
            text_type = as_text(item.get("text_type"), "dialogue")
            if text_type == "emotion":
                text_type = "narration"
            if text_type not in TEXT_TYPES:
                text_type = "dialogue"
            speaker = clean_display_text_value(as_text(item.get("speaker"))) or embedded_speaker
            placement_hint = clean_display_text_value(as_text(item.get("placement_hint"), "对话气泡"))
            texts.append(
                DisplayText(
                    text=text,
                    text_type=text_type,  # type: ignore[arg-type]
                    speaker=speaker,
                    placement_hint=placement_hint,
                )
            )
    return normalize_display_texts(texts, context)


def coerce_character_refs(value: Any, snapshot: BeatAssetSnapshot | None, plot_content: str) -> list[CharacterRef]:
    if not snapshot or not isinstance(value, list):
        return []

    by_state_id = {state.state_id: state for state in snapshot.character_states}
    by_character_id = {state.character_id: state for state in snapshot.character_states}
    by_name = {state.name: state for state in snapshot.character_states}
    refs: list[CharacterRef] = []
    used_state_ids: set[str] = set()

    for item in value[:4]:
        if not isinstance(item, dict):
            continue
        state_id = as_text(item.get("state_id"))
        character_id = as_text(item.get("character_id"))
        form_id = as_text(item.get("form_id"))
        form_name = as_text(item.get("form_name"))
        name = as_text(item.get("name"))
        state = by_state_id.get(state_id) or by_character_id.get(character_id) or by_name.get(name)
        if not state or state.state_id in used_state_ids:
            continue
        refs.append(
            CharacterRef(
                character_id=state.character_id,
                state_id=state.state_id,
                form_id=form_id or state.form_id,
                form_name=form_name or state.form_name,
                variant_id=as_text(item.get("variant_id")) or state.variant_id,
                name=state.name,
                reference_image=state.reference_image,
            )
        )
        used_state_ids.add(state.state_id)
    return refs


def coerce_location_ref(value: Any, snapshot: BeatAssetSnapshot | None) -> LocationRef | None:
    if not snapshot or not snapshot.location_state or not isinstance(value, dict):
        return None

    state = snapshot.location_state
    location_id = as_text(value.get("location_id"))
    state_id = as_text(value.get("state_id"))
    name = as_text(value.get("name"))
    if state_id != state.state_id and location_id != state.location_id and name != state.name:
        return None
    return LocationRef(
        location_id=state.location_id,
        state_id=state.state_id,
        name=state.name,
        reference_image=state.reference_image,
    )


def coerce_panels(
    value: Any,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    style: str,
    beat: ComicStoryBeat,
    snapshot: BeatAssetSnapshot | None = None,
) -> list[PanelUnit]:
    panels: list[PanelUnit] = []
    global_known_names = [character.name for character in characters]
    allowed_asset_names = (
        [state.name for state in snapshot.character_states]
        if snapshot is not None
        else global_known_names
    )
    default_location = locations[0].name if locations else "未明确地点"
    beat_context_text = beat.source_text or beat.summary
    beat_ids = {beat.beat_id}

    if isinstance(value, list):
        for index, item in enumerate(value, start=1):
            if not isinstance(item, dict):
                continue
            original_text = as_text(item.get("original_text"), as_text(item.get("plot_content"), ""))
            if not original_text:
                continue
            plot_content = as_text(item.get("plot_content"), short_text(original_text, 72))
            beat_id = beat.beat_id
            beat_text = beat_context_text
            current_beat_ids = beat_ids
            covered_beat_ids = [
                beat_id for beat_id in as_string_list(item.get("covered_beat_ids") or item.get("beat_ids")) if beat_id in current_beat_ids
            ]
            if not covered_beat_ids and len(current_beat_ids) == 1:
                covered_beat_ids = sorted(current_beat_ids)
            character_refs = coerce_character_refs(item.get("character_refs"), snapshot, plot_content)
            location_ref = coerce_location_ref(item.get("location_ref"), snapshot)
            panel_type = as_text(item.get("panel_type"), "剧情推进")
            shot_type = as_text(item.get("shot_type"), "中景")
            text_context = f"{original_text}{plot_content}{as_text(item.get('image_prompt'))}"
            display_texts = coerce_display_texts(item.get("display_texts"), text_context) or infer_display_texts(original_text, panel_type)
            raw_requested_characters = as_string_list(item.get("characters"))
            asset_requested_characters = [name for name in raw_requested_characters if name in allowed_asset_names]
            non_asset_requested_characters = [name for name in raw_requested_characters if name not in global_known_names]
            if non_asset_requested_characters and not asset_requested_characters and not character_refs:
                visible_characters = non_asset_requested_characters[:4]
            else:
                visible_characters = infer_visible_characters(
                    text_context,
                    beat_text,
                    allowed_asset_names,
                    display_texts,
                    panel_type,
                    asset_requested_characters or [ref.name for ref in character_refs],
                )
                visible_characters = unique_names(visible_characters + non_asset_requested_characters)[:4]
            if display_texts_are_screen_only(display_texts, text_context) and not names_in_context(text_context, allowed_asset_names):
                visible_characters = []
            display_texts = apply_default_dialogue_speakers(display_texts, visible_characters)
            shot_type = refine_shot_type(text_context, panel_type, visible_characters, shot_type)
            location = as_text(item.get("location"), location_ref.name if location_ref else default_location)
            image_prompt = as_text(
                item.get("image_prompt"),
                default_panel_image_prompt(
                    style,
                    panel_type,
                    short_text(original_text, 72),
                    shot_type,
                    visible_characters,
                    location,
                ),
            )
            panels.append(
                PanelUnit(
                    panel_id=f"P{index:03d}",
                    beat_id=beat_id,
                    covered_beat_ids=covered_beat_ids,
                    panel_type=panel_type,
                    shot_type=shot_type,
                    plot_content=plot_content,
                    original_text=original_text,
                    display_texts=display_texts,
                    characters=visible_characters,
                    location=location,
                    image_prompt=image_prompt,
                    image_url=svg_data_url(index, original_text, style, panel_type, shot_type),
                    character_refs=character_refs,
                    location_ref=location_ref,
                )
            )

    return panels


def build_pipeline(request: GenerateRequest, request_id: str) -> BuiltPipeline:
    raise_if_cancelled(request_id)
    settings = get_openai_settings()
    conversation_context = request.conversation_context or ""
    stored_memory_at_read = load_conversation_memory(request.conversation_id or "") if request.conversation_id else None
    stored_memory_payload = conversation_memory_trace_value(stored_memory_at_read)
    asset_conversation_context = asset_recognition_conversation_context(conversation_context, stored_memory_at_read)
    node_traces: list[NodeTrace] = []
    node_traces.append(
        NodeTrace(
            key="conversation_memory_load",
            name="对话记忆读取",
            node_type="local",
            status="done",
            detail=(
                f"读取连续对话：{request.conversation_title or '新漫画对话'}，"
                f"当前第 {request.segment_index or 1} 段"
                if conversation_context
                else "新对话或暂无可用前情记忆"
            ),
            prompt=(
                "本节点不调用大模型。后端读取 data/conversations/{conversation_id}.json，"
                "把前情摘要和上一段结尾状态整理成 conversation_context，"
                "传给指代消解、基础资产识别、漫画主线规划和分镜拆解等需要前情的节点；"
                "基础资产识别会结合前情判断角色、地点、形态和视觉版本是否沿用。"
            ),
            result={
                "conversation_id": request.conversation_id or "",
                "conversation_title": request.conversation_title or "",
                "request_id": request_id,
                "segment_index": request.segment_index or 1,
                "memory_path": conversation_memory_trace_path(request.conversation_id or ""),
                "stored_memory_before": stored_memory_payload,
                "read_input": {
                    "conversation_id": request.conversation_id or "",
                    "conversation_title": request.conversation_title or "",
                    "request_id": request_id,
                    "segment_index": request.segment_index or 1,
                },
                "stored_memory_after": stored_memory_payload,
                "conversation_context": conversation_context or "无",
                "asset_conversation_context": asset_conversation_context or "无",
                "passed_downstream": {
                    "conversation_context": conversation_context or "无",
                    "used_by_nodes": ["llm_resolve", "llm_story_plan", "split_panels"],
                    "asset_conversation_context": asset_conversation_context or "无",
                    "asset_only_extra": (
                        stored_memory_at_read.last_segment_brief
                        if stored_memory_at_read and stored_memory_at_read.last_segment_brief
                        else ""
                    ),
                    "asset_only_used_by_nodes": ["llm_assets"],
                },
            },
        )
    )
    set_progress(request_id, "clean_text", "正在清洗小说正文")
    preprocessed = preprocess_text(request.novel_text)
    raise_if_cancelled(request_id)
    local_cleaned = preprocessed.cleaned_text
    local_resolved = preprocessed.resolved_text
    set_progress(request_id, "clean_text", f"文本清洗完成，正文长度 {len(local_cleaned)} 字")
    node_traces.append(
        NodeTrace(
            key="clean_text",
            name="文本清洗",
            node_type="local",
            status="done",
            detail=f"文本清洗完成，正文长度 {len(local_cleaned)} 字",
            result={
                "cleaned_text": local_cleaned,
                "local_resolved_text": local_resolved,
            },
        )
    )
    set_progress(request_id, "llm_pipeline", "文本结构化改为分节点调用：指代消解 -> 基础资产 -> 漫画主线规划 -> 分镜拆解")

    node_details: list[str] = []
    node_statuses: list[Literal["done", "skipped"]] = []

    def publish_text_partial_result(
        resolved_text: str,
        characters: list[CharacterAsset],
        locations: list[LocationAsset],
        story_plan: ComicStoryPlan | None,
        beats: list[BeatUnit],
        beat_asset_snapshots: list[BeatAssetSnapshot],
        panels: list[PanelUnit],
        detail: str,
    ) -> None:
        display_characters = characters
        display_locations = locations
        with RESULT_LOCK:
            existing_result = RESULT_BY_ID.get(request_id)
        if existing_result:
            if not display_characters and existing_result.characters:
                display_characters = existing_result.characters
            if not display_locations and existing_result.locations:
                display_locations = existing_result.locations
        partial_built = BuiltPipeline(
            cleaned_text=local_cleaned,
            resolved_text=resolved_text,
            style=request.style,
            characters=display_characters,
            locations=display_locations,
            story_plan=story_plan,
            beats=beats,
            beat_asset_snapshots=beat_asset_snapshots,
            panels=panels,
            llm_status="skipped",
            llm_detail=detail,
            node_traces=list(node_traces),
        )
        merge_existing_asset_images_into_built(request_id, partial_built)
        response = make_generate_response(
            request_id,
            request,
            partial_built,
            "skipped",
            "文本节点仍在执行，分镜图片尚未生成",
        )
        set_result_preserving_existing_asset_images(request_id, response)

    publish_text_partial_result(
        local_resolved,
        [],
        [],
        None,
        [],
        [],
        [],
        f"文本清洗完成，正文长度 {len(local_cleaned)} 字；后续文本节点仍在执行",
    )

    raise_if_cancelled(request_id)
    upsert_node_trace(
        node_traces,
        NodeTrace(
            key="llm_resolve",
            name="LLM指代消解",
            node_type="llm",
            status="running",
            detail="正在调用文本模型进行指代消解",
        ),
    )
    publish_text_partial_result(
        local_resolved,
        [],
        [],
        None,
        [],
        [],
        [],
        "指代消解节点正在执行；后续文本节点仍在等待",
    )
    resolved, status, detail, prompt, payload = call_llm_resolve_text(local_cleaned, local_resolved, request_id, conversation_context)
    raise_if_cancelled(request_id)
    node_statuses.append(status)
    node_details.append(detail)
    upsert_node_trace(
        node_traces,
        NodeTrace(
            key="llm_resolve",
            name="LLM指代消解",
            node_type="llm",
            status=status,
            detail=detail,
            prompt=prompt,
            result={
                "llm_payload": payload,
                "resolved_text": resolved,
            },
        ),
    )
    publish_text_partial_result(
        resolved,
        [],
        [],
        None,
        [],
        [],
        [],
        f"指代消解完成；后续文本节点仍在执行",
    )

    raise_if_cancelled(request_id)
    upsert_node_trace(
        node_traces,
        NodeTrace(
            key="llm_assets",
            name="LLM基础资产识别",
            node_type="llm",
            status="running",
            detail="正在调用文本模型识别角色和地点基础资产",
        ),
    )
    publish_text_partial_result(
        resolved,
        [],
        [],
        None,
        [],
        [],
        [],
        "基础资产识别节点正在执行；后续文本节点仍在等待",
    )
    if request.asset_review_source_assets:
        source_characters = request.asset_review_source_assets.get("characters", [])
        source_locations = request.asset_review_source_assets.get("locations", [])
        extracted_characters = [
            CharacterAsset.model_validate(item)
            for item in source_characters
            if isinstance(item, dict)
        ]
        extracted_locations = [
            LocationAsset.model_validate(item)
            for item in source_locations
            if isinstance(item, dict)
        ]
        status = "done"
        detail = "复用资产核验节点保存的基础资产识别结果，未重新调用资产识别模型"
        prompt = ""
        payload = {
            "characters": [character.model_dump() for character in extracted_characters],
            "locations": [location.model_dump() for location in extracted_locations],
            "reused_from_asset_review": True,
        }
    else:
        extracted_characters, extracted_locations, status, detail, prompt, payload = call_llm_assets(
            resolved,
            request_id,
            asset_conversation_context,
        )
    raise_if_cancelled(request_id)
    asset_review_required = request.require_asset_review and not request.asset_review_decisions
    reuse_reviewed_assets = bool(request.asset_review_source_assets) and not request.asset_review_decisions
    if reuse_reviewed_assets:
        characters = extracted_characters
        locations = extracted_locations
        asset_registry_trace = {
            "conversation_id": request.conversation_id or request_id,
            "skipped": True,
            "reason": "资产核验后的后台继续生成：直接复用人工确认后的资产，不再执行自动匹配或合并规则。",
            "input_assets": {
                "characters": [character.model_dump() for character in extracted_characters],
                "locations": [location.model_dump() for location in extracted_locations],
            },
            "write_input": {
                "characters": [character.model_dump() for character in extracted_characters],
                "locations": [location.model_dump() for location in extracted_locations],
                "manual_decisions": {},
                "merge_rules": [
                    "post_asset_review: reuse confirmed stable assets exactly as written by human review; do not run automatic character/location matching",
                ],
            },
            "merge_summary": {
                "characters": [],
                "locations": [],
                "visual_variants": [],
                "temporary_visual_states": [],
                "pending_character_reference_images": [],
            },
            "output_assets": {
                "characters": [character.model_dump() for character in characters],
                "locations": [location.model_dump() for location in locations],
            },
            "passed_downstream": {
                "characters": [character.model_dump() for character in characters],
                "locations": [location.model_dump() for location in locations],
            },
        }
    else:
        characters, locations, asset_registry_trace = merge_assets_into_conversation_registry_with_trace(
            request.conversation_id or request_id,
            extracted_characters,
            extracted_locations,
            decisions=request.asset_review_decisions,
            dry_run=asset_review_required,
            prefer_existing_ids=False,
        )
    refresh_asset_reference_prompts(characters, locations, request.style)
    node_statuses.append(status)
    node_details.append(detail)
    set_progress(request_id, "llm_assets", f"基础资产完成：{len(characters)} 个角色，{len(locations)} 个地点")
    upsert_node_trace(
        node_traces,
        NodeTrace(
            key="llm_assets",
            name="LLM基础资产识别",
            node_type="llm",
            status=status,
            detail=detail,
            prompt=prompt,
            result={
                "llm_payload": payload,
                "backend_normalized_assets": {
                    "note": (
                        "以下为资产核验后复用的人工确认资产，后续节点按这些稳定 ID 传递，不再执行自动匹配或合并规则。"
                        if reuse_reviewed_assets
                        else "以下为后端根据 LLM 输出规范化、合并对话级稳定 ID、补 needs_reference_image/reference_reason、参考图 prompt、地点层级和状态字段后的最终资产对象。"
                    ),
                    "characters": [character.model_dump() for character in characters],
                    "locations": [location.model_dump() for location in locations],
                    "raw_extracted": {
                        "characters": [character.model_dump() for character in extracted_characters],
                        "locations": [location.model_dump() for location in extracted_locations],
                    },
                },
            },
        ),
    )
    upsert_node_trace(
        node_traces,
        NodeTrace(
            key="conversation_asset_registry",
            name=(
                "对话资产库匹配预览"
                if asset_review_required
                else "对话资产库复用"
                if reuse_reviewed_assets
                else "对话资产库合并"
            ),
            node_type="local",
            status="skipped" if asset_review_required else "done",
            detail=(
                (
                    "等待人工核验：预览将合并 "
                    + f"{len(asset_registry_trace.get('merge_summary', {}).get('characters', []))} 个角色线索，"
                    f"{len(asset_registry_trace.get('merge_summary', {}).get('locations', []))} 个地点线索"
                )
                if asset_review_required
                else (
                    f"复用人工核验资产：{len(characters)} 个角色，{len(locations)} 个地点；不再执行自动匹配或合并规则"
                    if reuse_reviewed_assets
                    else (
                        "已合并对话资产库："
                        + f"{len(asset_registry_trace.get('merge_summary', {}).get('characters', []))} 个角色线索，"
                        f"{len(asset_registry_trace.get('merge_summary', {}).get('locations', []))} 个地点线索"
                    )
                )
            ),
            prompt=(
                "本节点不调用大模型。资产核验后的后台继续阶段直接复用人工确认资产，"
                "不再根据名称、视觉锚点或层级关系执行自动匹配/合并。"
                if reuse_reviewed_assets
                else (
                    "本节点不调用大模型。后端读取 data/conversation_assets/{conversation_id}.json，"
                    "按角色 name/aliases、形态 form_name、地点 name 做保守合并，"
                    "为当前段资产替换对话级稳定 ID，并为当前相关角色带回全部已有形态、视觉版本和参考图。"
                )
            ),
            result=asset_registry_trace,
        ),
    )
    if reuse_reviewed_assets:
        asset_review_result = request.asset_review_source_assets.get("_asset_review_result")
        if not isinstance(asset_review_result, dict):
            asset_review_result = asset_registry_trace
        upsert_node_trace(
            node_traces,
            NodeTrace(
                key="asset_review",
                name="资产匹配核验",
                node_type="local",
                status="done",
                detail="人工核验已确认，后续漫画规划直接复用本节点确认后的资产结果",
                prompt="本节点不调用大模型。前端展示资产匹配预览、读前资产库和人工决策控件；用户确认后后端写入对话资产库，后续节点只复用确认后的资产结果。",
                result=asset_review_result,
            ),
        )
    if asset_review_required:
        upsert_node_trace(
            node_traces,
            NodeTrace(
                key="asset_review",
                name="资产匹配核验",
                node_type="local",
                status="skipped",
                detail="等待用户核验本次角色、形态、视觉版本和地点的匹配结果",
                prompt="本节点不调用大模型。前端展示资产匹配预览、读前资产库和人工决策控件；用户确认后后端再写入对话资产库并继续后续节点。",
                result=asset_registry_trace,
            ),
        )
        publish_text_partial_result(
            resolved,
            characters,
            locations,
            None,
            [],
            [],
            [],
            "资产匹配预览已生成，等待人工核验",
        )
        return BuiltPipeline(
            local_cleaned,
            resolved,
            request.style,
            characters,
            locations,
            None,
            [],
            [],
            [],
            "skipped",
            "资产匹配预览已生成，等待人工核验",
            node_traces,
        )
    update_character_reference_node_trace(
        BuiltPipeline(
            cleaned_text=local_cleaned,
            resolved_text=resolved,
            style=request.style,
            characters=characters,
            locations=locations,
            story_plan=None,
            beats=[],
            beat_asset_snapshots=[],
            panels=[],
            llm_status="skipped",
            llm_detail=detail,
            node_traces=node_traces,
        )
    )
    publish_text_partial_result(
        resolved,
        characters,
        locations,
        None,
        [],
        [],
        [],
        f"基础资产完成：{len(characters)} 个角色，{len(locations)} 个地点；后续文本节点仍在执行",
    )

    raise_if_cancelled(request_id)
    upsert_node_trace(
        node_traces,
        NodeTrace(
            key="llm_story_plan",
            name="LLM漫画主线规划",
            node_type="llm",
            status="running",
            detail="正在调用文本模型规划漫画主线节拍和角色状态",
        ),
    )
    publish_text_partial_result(
        resolved,
        characters,
        locations,
        None,
        [],
        [],
        [],
        "漫画主线规划节点正在执行；后续节拍和分镜节点仍在等待",
    )
    story_plan, status, detail, prompt, payload = call_llm_story_plan(resolved, characters, locations, request_id, conversation_context)
    raise_if_cancelled(request_id)
    node_statuses.append(status)
    node_details.append(detail)
    set_progress(request_id, "llm_story_plan", f"漫画主线规划完成：{len(story_plan.must_show_beats)} 个必画节拍")
    upsert_node_trace(
        node_traces,
        NodeTrace(
            key="llm_story_plan",
            name="LLM漫画主线规划",
            node_type="llm",
            status=status,
            detail=detail,
            prompt=prompt,
            result={
                "llm_payload": payload,
                "story_plan": story_plan.model_dump(),
            },
        ),
    )
    publish_text_partial_result(
        resolved,
        characters,
        locations,
        story_plan,
        [],
        [],
        [],
        f"漫画主线规划完成：{len(story_plan.must_show_beats)} 个必画节拍；后续文本节点仍在执行",
    )

    beat_asset_snapshots = build_beat_asset_snapshots(story_plan.must_show_beats, characters, locations)
    snapshots_by_beat = {snapshot.beat_id: snapshot for snapshot in beat_asset_snapshots}
    beats = story_plan_to_beats(story_plan, characters, locations)
    for beat in beats:
        snapshot = snapshots_by_beat.get(beat.beat_id)
        if not snapshot:
            continue
        beat.character_states = [state.model_copy(deep=True) for state in snapshot.character_states]
        beat.location_state = snapshot.location_state.model_copy(deep=True) if snapshot.location_state else None
    publish_text_partial_result(
        resolved,
        characters,
        locations,
        story_plan,
        beats,
        beat_asset_snapshots,
        [],
        f"主线规划已整理出 {len(story_plan.must_show_beats)} 个必画节拍；后续分镜节点仍在执行",
    )

    panels: list[PanelUnit] = []
    panel_budget = max(1, settings.pipeline_max_panels)
    panel_concurrency = max(1, len(story_plan.must_show_beats))
    indexed_beats = list(enumerate(story_plan.must_show_beats, start=1))
    beat_results: dict[str, tuple[int, ComicStoryBeat, list[PanelUnit], str, str, str, dict[str, Any]]] = {}
    for _, beat in indexed_beats:
        upsert_node_trace(
            node_traces,
            NodeTrace(
                key=f"llm_panels:{beat.beat_id}",
                name=f"LLM分镜拆解 {beat.beat_id}",
                node_type="llm",
                status="running",
                detail=f"正在调用文本模型拆解 {beat.beat_id} 分镜",
                result={"beat": beat.model_dump()},
            ),
        )
    publish_text_partial_result(
        resolved,
        characters,
        locations,
        story_plan,
        beats,
        beat_asset_snapshots,
        [],
        f"分镜拆解并发执行中：0/{len(story_plan.must_show_beats)} 个必画节拍完成；并发数 {panel_concurrency}",
    )

    def split_beat_panels(
        beat_index: int,
        beat: ComicStoryBeat,
    ) -> tuple[int, ComicStoryBeat, list[PanelUnit], str, str, str, dict[str, Any]]:
        beat_panels, status, detail, prompt, payload = call_llm_panels_for_beat(
            beat,
            beat_index,
            snapshots_by_beat.get(beat.beat_id),
            characters,
            locations,
            request.style,
            request_id,
        )
        return beat_index, beat, beat_panels, status, detail, prompt, payload

    with ThreadPoolExecutor(max_workers=panel_concurrency) as executor:
        future_to_beat = {
            executor.submit(split_beat_panels, beat_index, beat): beat
            for beat_index, beat in indexed_beats
        }
        for future in as_completed(future_to_beat):
            raise_if_cancelled(request_id)
            beat = future_to_beat[future]
            beat_index, beat, beat_panels, status, detail, prompt, payload = future.result()
            raise_if_cancelled(request_id)
            node_statuses.append(status)
            node_details.append(detail)
            beat_results[beat.beat_id] = (beat_index, beat, beat_panels, status, detail, prompt, payload)
            upsert_node_trace(
                node_traces,
                NodeTrace(
                    key=f"llm_panels:{beat.beat_id}",
                    name=f"LLM分镜拆解 {beat.beat_id}",
                    node_type="llm",
                    status=status,
                    detail=detail,
                    prompt=prompt,
                    result={
                        "beat": beat.model_dump(),
                        "llm_payload": payload,
                        "panels": [panel.model_dump() for panel in beat_panels],
                    },
                ),
            )

            completed_panels: list[PanelUnit] = []
            for _, ordered_beat in indexed_beats:
                result = beat_results.get(ordered_beat.beat_id)
                if result is None:
                    continue
                completed_panels.extend(result[2])
            preview_panels = renumber_panels(
                [panel.model_copy(deep=True) for panel in completed_panels[:panel_budget]],
                1,
                request.style,
            )
            for panel in preview_panels:
                panel.text_render_mode = request.text_render_mode
            preview_panels = apply_asset_refs_to_panels(preview_panels, beat_asset_snapshots, locations)
            publish_text_partial_result(
                resolved,
                characters,
                locations,
                story_plan,
                beats,
                beat_asset_snapshots,
                preview_panels,
                f"分镜拆解 {beat.beat_id} 完成：已完成 {len(beat_results)}/{len(indexed_beats)} 个 beat，当前已有 {len(preview_panels)} 个分镜；后续分镜节点仍在执行",
            )

    for _, beat in indexed_beats:
        result = beat_results.get(beat.beat_id)
        if result is None:
            continue
        panels.extend(result[2])
    panels = panels[:panel_budget]

    if not panels:
        raise PipelineHaltError("分镜拆解无法继续：所有 LLM 分镜节点都未产出有效 panels")

    panels = renumber_panels(panels, 1, request.style)
    for panel in panels:
        panel.text_render_mode = request.text_render_mode
    panels = apply_asset_refs_to_panels(panels, beat_asset_snapshots, locations)
    set_progress(request_id, "parse_llm_payload", f"分节点整理完成：{len(characters)} 个角色，{len(story_plan.must_show_beats)} 个必画节拍，{len(panels)} 个分镜")
    node_traces.append(
        NodeTrace(
            key="split_panels",
            name="分镜后处理",
            node_type="local",
            status="done",
            detail=f"分节点整理完成：{len(characters)} 个角色，{len(story_plan.must_show_beats)} 个必画节拍，{len(panels)} 个分镜",
            result={"panels": [panel.model_dump() for panel in panels]},
        )
    )
    publish_text_partial_result(
        resolved,
        characters,
        locations,
        story_plan,
        beats,
        beat_asset_snapshots,
        panels,
        f"分镜拆解完成：{len(panels)} 个分镜；等待图片生成确认",
    )

    llm_status: Literal["done", "skipped"] = "done" if all(item == "done" for item in node_statuses) else "skipped"
    success_count = sum(1 for item in node_statuses if item == "done")
    llm_detail = f"分节点 LLM 完成：成功 {success_count}/{len(node_statuses)} 个节点。{short_text('；'.join(node_details), 220)}"
    return BuiltPipeline(
        local_cleaned,
        resolved,
        request.style,
        characters,
        locations,
        story_plan,
        beats,
        beat_asset_snapshots,
        panels,
        llm_status,
        llm_detail,
        node_traces,
    )


def apply_generated_images(
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    snapshots: list[BeatAssetSnapshot],
    panels: list[PanelUnit],
    style: str,
    request_id: str,
    on_update: Any | None = None,
) -> tuple[Literal["done", "skipped"], str]:
    raise_if_cancelled(request_id)
    settings = get_openai_settings()
    sync_panel_reference_images_from_assets(panels, characters, locations, snapshots)
    if not panels:
        set_progress(request_id, "image_generation", "没有可生成图片的分镜")
        if on_update:
            on_update("skipped", "没有可生成图片的分镜")
        return "skipped", "没有可生成图片的分镜"
    if not settings.image_api_keys:
        raise PipelineHaltError("分镜图片生成无法调用大模型：未配置 OPENAI_IMAGE_API_KEYS / OPENAI_IMAGE_API_KEY")
    if settings.image_max_panels == 0:
        set_progress(request_id, "image_generation", "图片生成数量配置为 0，跳过图片生成")
        for panel in panels:
            panel.image_status = "skipped"
            panel.image_error = "图片生成数量配置为 0，保留占位图"
        if on_update:
            on_update("skipped", "图片生成数量配置为 0，当前使用占位图和图片 prompt")
        return "skipped", "图片生成数量配置为 0，当前使用占位图和图片 prompt"

    if settings.image_max_panels and settings.image_max_panels > 0:
        target_panels = panels[: min(settings.image_max_panels, len(panels))]
    else:
        target_panels = panels
    for panel in panels:
        if panel not in target_panels:
            panel.image_status = "skipped"
            panel.image_error = "未进入本次图片生成范围，保留占位图"
    pending_target_panels = [panel for panel in target_panels if panel.image_status != "generated"]
    if not pending_target_panels:
        set_progress(request_id, "image_generation", "图片已经全部生成完成，无需继续调用图片模型")
        if on_update:
            on_update("done", "图片已经全部生成完成，无需继续调用图片模型")
        return "done", "图片已经全部生成完成，无需继续调用图片模型"
    if on_update:
        on_update("running", "分镜结构已生成，将引用已生成的角色/地点基础参考图")
    image_concurrency = settings.image_concurrency or len(pending_target_panels)
    image_concurrency = max(1, min(image_concurrency, len(pending_target_panels)))
    set_progress(
        request_id,
        "image_generation",
        f"准备并发调用 {settings.image_model} 生成 {len(pending_target_panels)} 张图片，总分镜 {len(panels)} 个；并发数 {image_concurrency}；图片 key {len(settings.image_api_keys)} 个轮换；单张超时 {settings.image_timeout:g}s；失败后等待前端确认是否重试",
    )
    generated = 0
    errors: list[str] = []
    last_reference_detail = "尚未生成参考图"
    prepared_panels: list[tuple[int, PanelUnit, str]] = []
    for index, panel in enumerate(pending_target_panels, start=1):
        raise_if_cancelled(request_id)
        if panel.image_status == "failed":
            panel.image_status = "pending"
            panel.image_error = ""
        reference_status, reference_detail = ensure_panel_reference_images(
            settings,
            openai_post_json,
            characters,
            locations,
            snapshots,
            panel,
            style,
            request_id,
            set_progress,
        )
        last_reference_detail = reference_detail
        if on_update:
            on_update("running", reference_detail)
        if reference_status == "failed":
            raise ImageRetryConfirmationRequired(f"基础资产参考图处理失败：{reference_detail}。是否重新调用 API 继续生成？")
        prepared_panels.append((index, panel, reference_detail))

    raise_if_cancelled(request_id)
    with ThreadPoolExecutor(max_workers=image_concurrency) as executor:
        future_to_panel = {}
        panel_meta: dict[str, tuple[int, str]] = {}
        for index, panel, reference_detail in prepared_panels:
            raise_if_cancelled(request_id)
            set_progress(
                request_id,
                "image_generation",
                f"已提交 {panel.panel_id} 图片生成任务（{index}/{len(prepared_panels)}）：{settings.image_model}",
            )
            future = executor.submit(generate_panel_image, settings, openai_post_json, panel, style)
            future_to_panel[future] = panel
            panel_meta[panel.panel_id] = (index, reference_detail)

        for future in as_completed(future_to_panel):
            raise_if_cancelled(request_id)
            panel = future_to_panel[future]
            index, reference_detail = panel_meta.get(panel.panel_id, (0, last_reference_detail))
            try:
                image_url = future.result()
                raise_if_cancelled(request_id)
                panel.image_status = "generated"
                panel.image_url = image_url
                panel.image_error = ""
                generated += 1
                set_progress(
                    request_id,
                    "image_generation",
                    f"{panel.panel_id} 图片生成完成（{index}/{len(prepared_panels)}，本轮成功 {generated} 张）",
                )
                if on_update:
                    on_update("running", f"{reference_detail}；本次已生成 {generated}/{len(pending_target_panels)} 张分镜图")
            except RuntimeError as exc:
                last_error = str(exc)
                errors.append(last_error)
                panel.image_status = "failed"
                panel.image_error = short_text(last_error, 220)
                set_progress(
                    request_id,
                    "image_generation",
                    f"{panel.panel_id} 图片生成失败（{index}/{len(prepared_panels)}）：{short_text(last_error, 120)}",
                )
                if on_update:
                    on_update("running", f"{reference_detail}；{panel.panel_id} 图片生成失败：{short_text(last_error, 120)}")
            except Exception as exc:
                last_error = str(exc)
                errors.append(last_error)
                panel.image_status = "failed"
                panel.image_error = short_text(last_error, 220)
                set_progress(
                    request_id,
                    "image_generation",
                    f"{panel.panel_id} 图片生成失败（{index}/{len(prepared_panels)}）：{short_text(last_error, 120)}",
                )
                if on_update:
                    on_update("running", f"{reference_detail}；{panel.panel_id} 图片生成失败：{short_text(last_error, 120)}")

    if errors:
        failed = sum(1 for panel in panels if panel.image_status == "failed")
        raise ImageRetryConfirmationRequired(
            f"分镜图片生成失败 {failed} 张，本轮已成功 {generated} 张：{short_text(errors[0], 180)}。是否重新调用 API 继续生成？"
        )

    unfinished = [panel for panel in target_panels if panel.image_status == "pending"]
    if unfinished:
        unfinished_ids = "、".join(panel.panel_id for panel in unfinished[:6])
        suffix = "等" if len(unfinished) > 6 else ""
        raise ImageRetryConfirmationRequired(
            f"分镜图片生成未完成，剩余 {len(unfinished)} 张待生成：{unfinished_ids}{suffix}。是否重新调用 API 继续生成？"
        )

    if generated:
        failed = sum(1 for panel in panels if panel.image_status == "failed")
        skipped = sum(1 for panel in panels if panel.image_status == "skipped")
        suffix_parts = []
        if failed:
            suffix_parts.append(f"失败 {failed} 张")
        if skipped:
            suffix_parts.append(f"跳过 {skipped} 张")
        suffix = f"，{ '，'.join(suffix_parts) }保留占位图" if suffix_parts else ""
        set_progress(request_id, "image_generation", f"图片生成完成：成功 {generated} 张{suffix}")
        return "done", f"{last_reference_detail}；已调用 {settings.image_model} 生成 {generated} 张分镜图{suffix}"

    reason = short_text(errors[-1] if errors else "未返回图片", 120)
    set_progress(request_id, "image_generation", f"图片生成失败，使用占位图：{reason}")
    return "skipped", f"{last_reference_detail}；调用 {settings.image_model} 失败，当前使用占位图和图片 prompt：{reason}"


def make_generate_response(
    request_id: str,
    request: GenerateRequest,
    built: BuiltPipeline,
    image_status: Literal["running", "done", "skipped"],
    image_detail: str,
    awaiting_asset_confirmation: bool = False,
    awaiting_image_confirmation: bool = False,
    image_confirmation_reason: Literal["initial", "retry"] = "initial",
    image_confirmation_detail: str = "",
) -> GenerateResponse:
    restore_asset_images_from_disk(request_id, built.characters, built.locations)
    restore_panel_images_from_disk(request_id, built.panels)
    sync_panel_reference_images_from_assets(built.panels, built.characters, built.locations, built.beat_asset_snapshots)
    update_character_reference_node_trace(built)
    pages = paginate(built.panels)
    title = request.chapter_title or (short_text(built.cleaned_text, 18) if built.cleaned_text else "新漫画")
    return GenerateResponse(
        request_id=request_id,
        conversation_id=request.conversation_id or request_id,
        conversation_title=request.conversation_title or title,
        segment_index=request.segment_index or 1,
        generated_at=datetime.now(timezone.utc).isoformat(),
        title=title,
        style=request.style,
        text_render_mode=request.text_render_mode,
        skipped_safety_check=True,
        awaiting_asset_confirmation=awaiting_asset_confirmation,
        awaiting_image_confirmation=awaiting_image_confirmation,
        image_confirmation_reason=image_confirmation_reason,
        image_confirmation_detail=image_confirmation_detail,
        pipeline=[
            PipelineStep(key="llm_pipeline", name="LLM结构化解析", status=built.llm_status, detail=built.llm_detail),
            PipelineStep(key="clean_text", name="文本清洗", status="done", detail="已输出清洗后的小说正文"),
            PipelineStep(key="resolve_mentions", name="模糊指代处理", status="done", detail="已输出指代消解后的正文"),
            PipelineStep(key="character_assets", name="角色资产提取", status="done", detail=f"生成 {len(built.characters)} 个角色资产"),
            PipelineStep(key="location_assets", name="地点资产提取", status="done", detail=f"生成 {len(built.locations)} 个地点资产"),
            PipelineStep(
                key="llm_story_plan",
                name="漫画主线规划",
                status="done" if built.story_plan else "skipped",
                detail=f"规划 {len(built.story_plan.must_show_beats) if built.story_plan else 0} 个必画节拍",
            ),
            PipelineStep(
                key="asset_reference_images",
                name="基础资产参考图",
                status=image_status,
                detail="前端可逐个查看角色/地点基础参考图 prompt 并选择是否生成；最终分镜只引用已生成资产图",
            ),
            PipelineStep(key="llm_panels", name="分镜剧情拆解", status="done", detail=f"生成 {len(built.panels)} 个分镜"),
            PipelineStep(key="image_generation", name="分镜图片生成", status=image_status, detail=image_detail),
        ],
        node_traces=built.node_traces,
        cleaned_text=built.cleaned_text,
        resolved_text=built.resolved_text,
        characters=built.characters,
        locations=built.locations,
        story_plan=built.story_plan,
        beats=built.beats,
        beat_asset_snapshots=built.beat_asset_snapshots,
        panels=built.panels,
        pages=pages,
    )


def update_image_node_trace(
    built: BuiltPipeline,
    image_status: Literal["running", "done", "skipped"],
    image_detail: str,
) -> None:
    settings = get_openai_settings()
    sync_panel_reference_images_from_assets(built.panels, built.characters, built.locations, built.beat_asset_snapshots)
    image_trace = NodeTrace(
        key="image_generation",
        name="分镜图片生成",
        node_type="image",
        status=image_status,
        detail=image_detail,
        prompt="\n\n".join(
            panel_image_prompt_debug(settings, panel, built.style) for panel in built.panels
        ),
        result={
            "characters": [
                {
                    "character_id": character.character_id,
                    "name": character.name,
                    "role_type": character.role_type,
                    "needs_reference_image": character.needs_reference_image,
                    "reference_reason": character.reference_reason,
                    "reference_prompt": character.reference_prompt,
                    "reference_status": character.reference_status,
                    "reference_error": character.reference_error,
                    "forms": [form.model_dump() for form in ensure_character_forms(character)],
                }
                for character in built.characters
            ],
            "locations": [
                {
                    "location_id": location.location_id,
                    "name": location.name,
                    "reference_prompt": location.reference_prompt,
                    "reference_status": location.reference_status,
                    "reference_error": location.reference_error,
                }
                for location in built.locations
            ],
            "panels": [
                {
                    "panel_id": panel.panel_id,
                    "beat_id": panel.beat_id,
                    "panel_type": panel.panel_type,
                    "shot_type": panel.shot_type,
                    "covered_beat_ids": panel.covered_beat_ids,
                    "image_prompt": panel.image_prompt,
                    "final_image_prompt": build_panel_image_prompt(settings, panel, built.style),
                    "character_refs": [
                        {
                            "character_id": ref.character_id,
                            "state_id": ref.state_id,
                            "form_id": ref.form_id,
                            "form_name": ref.form_name,
                            "variant_id": ref.variant_id,
                            "name": ref.name,
                            "has_reference_image": bool(ref.reference_image),
                        }
                        for ref in panel.character_refs
                    ],
                    "location_ref": (
                        {
                            "location_id": panel.location_ref.location_id,
                            "state_id": panel.location_ref.state_id,
                            "name": panel.location_ref.name,
                            "has_reference_image": bool(panel.location_ref.reference_image),
                            "location_hierarchy": panel.location_ref.location_hierarchy,
                        }
                        if panel.location_ref
                        else None
                    ),
                    "image_status": panel.image_status,
                    "image_error": panel.image_error,
                    "has_image_url": bool(panel.image_url),
                }
                for panel in built.panels
            ],
        },
    )
    for index, trace in enumerate(built.node_traces):
        if trace.key == "image_generation":
            built.node_traces[index] = image_trace
            break
    else:
        built.node_traces.append(image_trace)


def ensure_result_node_trace_completeness(result: GenerateResponse) -> None:
    if result.characters:
        built = built_pipeline_from_result(result)
        update_character_reference_node_trace(built)
        result.node_traces = built.node_traces
    trace_keys = {trace.key for trace in result.node_traces}
    if result.panels and "split_panels" not in trace_keys:
        result.node_traces.append(
            NodeTrace(
                key="split_panels",
                name="分镜后处理",
                node_type="local",
                status="done",
                detail=f"历史结果补齐：当前结果包含 {len(result.panels)} 个分镜",
                result={"panels": [panel.model_dump() for panel in result.panels]},
            )
        )
        trace_keys.add("split_panels")

    image_activity_exists = result.awaiting_image_confirmation or any(
        panel.image_status in {"generated", "failed", "skipped"} for panel in result.panels
    )
    if image_activity_exists:
        image_step = next((step for step in result.pipeline if step.key == "image_generation"), None)
        existing_trace = next((trace for trace in result.node_traces if trace.key == "image_generation"), None)
        image_status: Literal["done", "skipped"] = (
            image_step.status
            if image_step
            else existing_trace.status
            if existing_trace and existing_trace.status in {"done", "skipped"}
            else "skipped"
        )
        image_detail = (
            image_step.detail
            if image_step
            else existing_trace.detail
            if existing_trace
            else "历史结果补齐：未记录分镜生图节点 trace"
        )
        built = built_pipeline_from_result(result)
        update_image_node_trace(built, image_status, image_detail)
        result.node_traces = built.node_traces


def normalize_stale_running_node_traces(result: GenerateResponse) -> None:
    running_progress = get_progress(result.request_id)
    if running_progress and running_progress.status == "running":
        return
    for trace in result.node_traces:
        if trace.status != "running":
            continue
        trace.status = "skipped"
        trace.detail = f"历史结果中断：{trace.detail or trace.name}；当前没有进行中的后端任务"


def restore_interrupted_text_partial_state(result: GenerateResponse) -> None:
    if result.awaiting_image_confirmation or not result.panels:
        return
    if not all(panel.image_status == "pending" for panel in result.panels):
        return
    image_step = next((step for step in result.pipeline if step.key == "image_generation"), None)
    llm_step = next((step for step in result.pipeline if step.key == "llm_pipeline"), None)
    interrupted_detail = f"{image_step.detail if image_step else ''} {llm_step.detail if llm_step else ''}"
    if "文本节点仍在执行" not in interrupted_detail and "后续分镜节点仍在执行" not in interrupted_detail:
        return
    detail = "历史结果是文本节点执行中的临时保存；当前已有分镜结构，等待确认是否继续生成分镜图片"
    result.awaiting_image_confirmation = True
    result.image_confirmation_reason = "initial"
    result.image_confirmation_detail = detail
    if image_step:
        image_step.detail = detail
    for trace in result.node_traces:
        if trace.key == "image_generation":
            trace.detail = detail
            trace.status = "skipped"
            break


def restore_incomplete_image_generation_state(result: GenerateResponse) -> None:
    if result.awaiting_image_confirmation or not result.panels:
        return
    running_progress = get_progress(result.request_id)
    if running_progress and running_progress.status == "running":
        return
    pending = [panel for panel in result.panels if panel.image_status == "pending"]
    if not pending:
        return
    generated = sum(1 for panel in result.panels if panel.image_status == "generated")
    detail = (
        f"图片生成未完成：已生成 {generated}/{len(result.panels)} 张，"
        f"剩余 {len(pending)} 张待继续生成。是否重新调用 API 继续生成？"
    )
    result.awaiting_image_confirmation = True
    result.image_confirmation_reason = "retry"
    result.image_confirmation_detail = detail
    for step in result.pipeline:
        if step.key == "image_generation":
            step.status = "skipped"
            step.detail = detail
            break
    for trace in result.node_traces:
        if trace.key == "image_generation":
            trace.status = "skipped"
            trace.detail = detail
            break


ASSET_REFERENCE_DETAIL_PREFIXES = (
    "已复用角色视觉版本定妆图",
    "已生成角色视觉版本定妆图",
    "已重新生成角色视觉版本定妆图",
    "角色视觉版本定妆图",
    "已复用地点基础参考图",
    "已生成地点基础参考图",
    "已重新生成地点基础参考图",
    "地点基础参考图",
    "资产参考图",
)


def image_generation_status_detail_from_panels(result: GenerateResponse) -> str:
    total = len(result.panels)
    generated = sum(1 for panel in result.panels if panel.image_status == "generated" and panel.image_url)
    failed = sum(1 for panel in result.panels if panel.image_status == "failed")
    skipped = sum(1 for panel in result.panels if panel.image_status == "skipped")
    pending = max(0, total - generated - failed - skipped)
    if result.awaiting_image_confirmation:
        return result.image_confirmation_detail or f"分镜结构已生成，等待前端确认是否继续生成图片；当前已生成 {generated}/{total} 张"
    if pending:
        return f"分镜图片生成未完成：已生成 {generated}/{total} 张，剩余 {pending} 张待继续生成"
    suffix_parts = []
    if failed:
        suffix_parts.append(f"失败 {failed} 张")
    if skipped:
        suffix_parts.append(f"跳过 {skipped} 张")
    suffix = f"，{'，'.join(suffix_parts)}" if suffix_parts else ""
    return f"分镜图片生成状态已恢复：成功 {generated}/{total} 张{suffix}"


def normalize_asset_reference_detail_leak(result: GenerateResponse) -> None:
    image_step = next((step for step in result.pipeline if step.key == "image_generation"), None)
    image_trace = next((trace for trace in result.node_traces if trace.key == "image_generation"), None)
    leaked = any(
        detail and detail.startswith(ASSET_REFERENCE_DETAIL_PREFIXES)
        for detail in (
            image_step.detail if image_step else "",
            image_trace.detail if image_trace else "",
        )
    )
    if not leaked:
        return
    detail = image_generation_status_detail_from_panels(result)
    if image_step:
        image_step.detail = detail
    if image_trace:
        image_trace.detail = detail


def make_image_retry_confirmation_response(
    request_id: str,
    request: GenerateRequest,
    built: BuiltPipeline,
    detail: str,
) -> GenerateResponse:
    update_image_node_trace(built, "skipped", detail)
    response = make_generate_response(
        request_id,
        request,
        built,
        "skipped",
        detail,
        awaiting_image_confirmation=True,
        image_confirmation_reason="retry",
        image_confirmation_detail=detail,
    )
    response = set_result(request_id, response)
    update_conversation_asset_registry_from_result(response)
    update_conversation_memory_from_result(response)
    set_progress(request_id, "awaiting_image_confirmation", detail, status="done")
    return response


@app.get("/health")
def health() -> dict[str, str]:
    settings = get_openai_settings()
    return {
        "status": "ok",
        "text_model": settings.text_model,
        "image_model": settings.image_model,
        "text_base_url": settings.base_url,
        "image_base_url": settings.image_base_url,
        "text_max_chars": str(settings.text_max_chars),
        "pipeline_max_beats": str(settings.pipeline_max_beats),
        "pipeline_max_panels": str(settings.pipeline_max_panels),
        "image_max_panels": str(settings.image_max_panels) if settings.image_max_panels is not None else "all",
        "image_prompt_max_chars": str(settings.image_prompt_max_chars),
        "image_timeout": str(settings.image_timeout),
        "image_retries": str(settings.image_retries),
        "image_concurrency": str(settings.image_concurrency) if settings.image_concurrency else "all_pending_panels",
        "panel_concurrency": "all_beats",
        "text_timeout": "none" if settings.text_timeout <= 0 else str(settings.text_timeout),
        "api_key": "configured" if settings.api_key else "missing",
        "text_api_keys": str(len(settings.text_api_keys)),
        "image_api_keys": str(len(settings.image_api_keys)),
    }


@app.get("/api/progress/latest", response_model=Optional[JobProgress])
def latest_progress() -> JobProgress | None:
    return get_latest_progress()


@app.get("/api/progress/{request_id}", response_model=JobProgress)
def progress_by_request(request_id: str) -> JobProgress:
    progress = get_progress(request_id)
    if not progress:
        raise HTTPException(status_code=404, detail="progress not found")
    return progress


@app.get("/api/job/{request_id}", response_model=JobSnapshot)
def job_by_request(request_id: str) -> JobSnapshot:
    result = get_result(request_id)
    progress = get_progress(request_id)
    if not result and not progress:
        raise HTTPException(status_code=404, detail="job not found")
    return build_job_snapshot(request_id, result, progress)


@app.get("/api/jobs/{job_id}", response_model=JobSnapshot)
def job_by_id(job_id: str) -> JobSnapshot:
    job_record = get_job(job_id)
    if not job_record:
        raise HTTPException(status_code=404, detail="job not found")
    result_id = str(job_record.get("result_id") or "")
    result = get_result(result_id) if result_id else None
    progress = get_progress(result_id) if result_id else None
    return build_job_snapshot(result_id, result, progress, job_record)


@app.get("/api/results", response_model=list[ResultSummary])
def result_history() -> list[ResultSummary]:
    summaries: list[ResultSummary] = []
    for summary in list_saved_results():
        result = get_result(summary.request_id)
        if not result:
            summaries.append(summary)
            continue
        if result.conversation_id:
            memory = load_conversation_memory(result.conversation_id)
            if memory and result.request_id not in memory.result_ids:
                continue
        generated_count = sum(1 for panel in result.panels if panel.image_status == "generated")
        failed_count = sum(1 for panel in result.panels if panel.image_status == "failed")
        skipped_count = sum(1 for panel in result.panels if panel.image_status == "skipped")
        summaries.append(
            ResultSummary(
                request_id=result.request_id,
                conversation_id=result.conversation_id or result.request_id,
                conversation_title=result.conversation_title or result.title,
                segment_index=result.segment_index or 1,
                generated_at=result.generated_at,
                updated_at=result.updated_at or result.generated_at,
                revision=result.revision or 1,
                title=result.title,
                awaiting_image_confirmation=result.awaiting_image_confirmation,
                panel_count=len(result.panels),
                generated_count=generated_count,
                failed_count=failed_count,
                skipped_count=skipped_count,
            )
        )
    return summaries


@app.get("/api/result/{request_id}", response_model=GenerateResponse)
def result_by_request(request_id: str) -> GenerateResponse:
    result = get_result(request_id)
    if not result:
        raise HTTPException(status_code=404, detail="result not found")
    refresh_asset_reference_prompts(result.characters, result.locations, result.style)
    return result


@app.get("/api/result/{request_id}/download-panels")
def download_result_panels(request_id: str) -> StreamingResponse:
    result = get_result(request_id)
    if not result:
        raise HTTPException(status_code=404, detail="result not found")

    route_prefix = f"/api/result-assets/{request_id}/"
    asset_root = (RESULT_ASSETS_DIR / request_id).resolve()
    zip_buffer = BytesIO()
    added = 0
    used_names: set[str] = set()

    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for panel in result.panels:
            if panel.image_status != "generated" or not panel.image_url.startswith(route_prefix):
                continue
            relative = unquote(panel.image_url[len(route_prefix) :])
            image_path = (asset_root / relative).resolve()
            if not image_path.is_relative_to(asset_root) or not image_path.is_file():
                continue

            suffix = image_path.suffix.lower() or ".png"
            archive_name = f"{panel.panel_id}{suffix}"
            if archive_name in used_names:
                archive_name = f"{panel.panel_id}-{added + 1:03d}{suffix}"
            used_names.add(archive_name)
            archive.write(image_path, archive_name)
            added += 1

    if added == 0:
        raise HTTPException(status_code=404, detail="no generated panel images found for this result")

    zip_buffer.seek(0)
    filename = f"comic-panels-{request_id}.zip"
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={quote(filename)}"},
    )


@app.delete("/api/result/{request_id}")
def delete_result_by_request(request_id: str) -> dict[str, bool]:
    deleted = delete_result(request_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="result not found")
    return {"deleted": True}


@app.post("/api/generate/{request_id}/cancel")
def cancel_generate_request(request_id: str) -> dict[str, bool]:
    cancel_request(request_id)
    set_progress(request_id, "failed", "用户已请求终止漫画生成；当前外部模型调用返回后将停止后续流程", status="failed")
    return {"cancelled": True}


def complete_backend_job(job_id: str, response: GenerateResponse | None, message: str = "") -> None:
    if job_id and response:
        complete_job(job_id, message=message or "任务完成", result_revision=response.revision or 0)


def fail_backend_job(job_id: str, message: str, response: GenerateResponse | None = None) -> None:
    if job_id:
        fail_job(job_id, message=message, result_revision=response.revision if response else 0)


def run_generate_pipeline(request: GenerateRequest, request_id: str, job_id: str = "") -> None:
    built: BuiltPipeline | None = None
    try:
        built = build_pipeline(request, request_id)
        merge_existing_asset_images_into_built(request_id, built)
        if request.require_asset_review and not request.asset_review_decisions and any(trace.key == "asset_review" for trace in built.node_traces):
            pending_detail = "资产匹配预览已生成，等待人工核验"
            response = make_generate_response(
                request_id,
                request,
                built,
                "skipped",
                pending_detail,
                awaiting_asset_confirmation=True,
            )
            response = set_result_preserving_existing_asset_images(request_id, response)
            set_progress(request_id, "awaiting_asset_confirmation", pending_detail, status="done")
            complete_backend_job(job_id, response, pending_detail)
            clear_cancel_request(request_id)
            return
        if request.defer_image_generation:
            pending_detail = "分镜结构已生成，等待前端确认是否继续生成图片"
            update_image_node_trace(built, "skipped", "等待前端确认是否继续生成图片")
            response = make_generate_response(
                request_id,
                request,
                built,
                "skipped",
                pending_detail,
                awaiting_image_confirmation=True,
                image_confirmation_reason="initial",
                image_confirmation_detail=pending_detail,
            )
            response = set_result_preserving_existing_asset_images(request_id, response)
            update_conversation_asset_registry_from_result(response)
            update_conversation_memory_from_result(response)
            set_progress(request_id, "awaiting_image_confirmation", "分镜结构已生成，等待前端确认是否继续生成图片", status="done")
            complete_backend_job(job_id, response, pending_detail)
            clear_cancel_request(request_id)
            return

        initial_detail = "分镜结构已生成，正在生成分镜图片并引用已生成资产图"
        set_result_preserving_existing_asset_images(
            request_id,
            make_generate_response(request_id, request, built, "running", initial_detail),
        )

        def publish_partial(image_status: Literal["running", "done", "skipped"], image_detail: str) -> None:
            update_image_node_trace(built, image_status, image_detail)
            set_result_preserving_existing_asset_images(
                request_id,
                make_generate_response(request_id, request, built, image_status, image_detail),
            )

        image_status, image_detail = apply_generated_images(
            built.characters,
            built.locations,
            built.beat_asset_snapshots,
            built.panels,
            request.style,
            request_id,
            publish_partial,
        )
        update_image_node_trace(built, image_status, image_detail)
        set_progress(request_id, "paginate", f"正在整理漫画页，分镜数量 {len(built.panels)}")
    except ImageRetryConfirmationRequired as exc:
        if built is None:
            set_progress(request_id, "failed", f"图片生成确认失败：{short_text(str(exc), 180)}", status="failed")
            fail_backend_job(job_id, f"图片生成确认失败：{short_text(str(exc), 180)}")
        else:
            response = make_image_retry_confirmation_response(request_id, request, built, short_text(str(exc), 260))
            complete_backend_job(job_id, response, short_text(str(exc), 260))
        clear_cancel_request(request_id)
        return
    except PipelineCancelled as exc:
        set_progress(request_id, "failed", str(exc), status="failed")
        fail_backend_job(job_id, str(exc))
        clear_cancel_request(request_id)
        return
    except PipelineHaltError as exc:
        set_progress(request_id, "failed", f"生成已停止：{short_text(str(exc), 180)}", status="failed")
        fail_backend_job(job_id, f"生成已停止：{short_text(str(exc), 180)}")
        clear_cancel_request(request_id)
        return
    except Exception as exc:
        detail = f"生成失败：{short_text(str(exc) or exc.__class__.__name__, 140)}"
        set_progress(request_id, "failed", detail, status="failed")
        fail_backend_job(job_id, detail)
        clear_cancel_request(request_id)
        return

    if built is None:
        set_progress(request_id, "failed", "生成失败：流水线没有返回有效结果", status="failed")
        fail_backend_job(job_id, "生成失败：流水线没有返回有效结果")
        clear_cancel_request(request_id)
        return
    response = make_generate_response(request_id, request, built, image_status, image_detail)
    response = set_result_preserving_existing_asset_images(request_id, response)
    update_conversation_asset_registry_from_result(response)
    update_conversation_memory_from_result(response)
    set_progress(request_id, "completed", f"生成完成：{len(built.panels)} 个分镜，{len(response.pages)} 页", status="done")
    complete_backend_job(job_id, response, f"生成完成：{len(built.panels)} 个分镜，{len(response.pages)} 页")
    clear_cancel_request(request_id)


@app.post("/api/generate", response_model=JobSnapshot, status_code=202)
def generate(request: GenerateRequest, background_tasks: BackgroundTasks) -> JobSnapshot:
    request.text_render_mode = "model_direct"
    request_id = request.request_id or uuid4().hex
    clear_cancel_request(request_id)
    prepare_conversation_request(request, request_id)
    progress = set_progress(
        request_id,
        "received",
        f"收到第 {request.segment_index or 1} 段生成请求，正文长度 {len(request.novel_text)} 字，风格：{request.style}",
    )
    job_record = start_job(result_id=request_id, kind="generate", message=progress.detail)
    background_tasks.add_task(run_generate_pipeline, request.model_copy(deep=True), request_id, job_record["job_id"])
    return build_job_snapshot(request_id, get_result(request_id), progress, job_record)


def request_from_result(result: GenerateResponse) -> GenerateRequest:
    return GenerateRequest(
        novel_text=result.cleaned_text,
        style=result.style,
        chapter_title=result.title,
        request_id=result.request_id,
        conversation_id=result.conversation_id,
        conversation_title=result.conversation_title,
        segment_index=result.segment_index,
        defer_image_generation=False,
        require_asset_review=False,
        text_render_mode="model_direct",
    )


def asset_review_source_assets_from_result(result: GenerateResponse) -> dict[str, Any]:
    review_trace = next((trace for trace in result.node_traces if trace.key == "asset_review"), None)
    if review_trace and isinstance(review_trace.result, dict):
        input_assets = review_trace.result.get("input_assets")
        if isinstance(input_assets, dict):
            source_assets = dict(input_assets)
            source_assets["_asset_review_result"] = review_trace.result
            return source_assets
    return {
        "characters": [character.model_dump() for character in result.characters],
        "locations": [location.model_dump() for location in result.locations],
    }


def parse_asset_review_source_assets(source_assets: dict[str, Any]) -> tuple[list[CharacterAsset], list[LocationAsset]]:
    source_characters = source_assets.get("characters", [])
    source_locations = source_assets.get("locations", [])
    characters = [
        CharacterAsset.model_validate(item)
        for item in source_characters
        if isinstance(item, dict)
    ]
    locations = [
        LocationAsset.model_validate(item)
        for item in source_locations
        if isinstance(item, dict)
    ]
    return characters, locations


def continue_after_asset_review(request: GenerateRequest, job_id: str = "") -> None:
    request_id = request.request_id or uuid4().hex
    request.request_id = request_id
    run_generate_pipeline(request, request_id, job_id)


def apply_asset_review_decisions(
    request_id: str,
    result: GenerateResponse,
    review_request: AssetReviewRequest,
) -> tuple[GenerateResponse, GenerateRequest]:
    request = request_from_result(result)
    request.request_id = request_id
    request.defer_image_generation = True
    request.require_asset_review = False
    request.asset_review_decisions = review_request.decisions
    request.asset_review_source_assets = asset_review_source_assets_from_result(result)
    if review_request.text_render_mode:
        request.text_render_mode = review_request.text_render_mode

    source_characters, source_locations = parse_asset_review_source_assets(request.asset_review_source_assets)
    characters, locations, asset_registry_trace = merge_assets_into_conversation_registry_with_trace(
        request.conversation_id or request_id,
        source_characters,
        source_locations,
        decisions=review_request.decisions,
        dry_run=False,
    )
    refresh_asset_reference_prompts(characters, locations, request.style)

    node_traces = [
        trace.model_copy(deep=True) if hasattr(trace, "model_copy") else trace.copy(deep=True)
        for trace in result.node_traces
    ]
    upsert_node_trace(
        node_traces,
        NodeTrace(
            key="conversation_asset_registry",
            name="对话资产库合并",
            node_type="local",
            status="done",
            detail=(
                "已按人工核验写入对话资产库："
                f"{len(asset_registry_trace.get('merge_summary', {}).get('characters', []))} 个角色线索，"
                f"{len(asset_registry_trace.get('merge_summary', {}).get('locations', []))} 个地点线索"
            ),
            prompt=(
                "本节点不调用大模型。后端读取 data/conversation_assets/{conversation_id}.json，"
                "按人工核验决策写入角色、形态、视觉版本和地点，并为当前段资产替换对话级稳定 ID。"
            ),
            result=asset_registry_trace,
        ),
    )
    upsert_node_trace(
        node_traces,
        NodeTrace(
            key="asset_review",
            name="资产匹配核验",
            node_type="local",
            status="done",
            detail="人工核验已确认，资产已写入对话资产库；后续漫画规划正在后台继续",
            prompt="本节点不调用大模型。前端展示资产匹配预览和人工决策控件；用户确认后后端写入对话资产库。",
            result=asset_registry_trace,
        ),
    )

    built = BuiltPipeline(
        cleaned_text=result.cleaned_text,
        resolved_text=result.resolved_text,
        style=request.style,
        characters=characters,
        locations=locations,
        story_plan=None,
        beats=[],
        beat_asset_snapshots=[],
        panels=[],
        llm_status="skipped",
        llm_detail="资产核验已应用，后续漫画规划正在后台继续",
        node_traces=node_traces,
    )
    merge_existing_asset_images_into_built(request_id, built)
    update_character_reference_node_trace(built)
    detail = "资产核验已应用，角色/地点参考图可生成；后续漫画规划正在后台继续"
    response = make_generate_response(request_id, request, built, "skipped", detail)
    response = set_result_preserving_existing_asset_images(request_id, response)
    update_conversation_asset_registry_from_result(response)
    request.asset_review_decisions = {}
    request.asset_review_source_assets = {
        "characters": [character.model_dump() for character in response.characters],
        "locations": [location.model_dump() for location in response.locations],
        "_asset_review_result": asset_registry_trace,
    }
    set_progress(request_id, "llm_story_plan", detail)
    return response, request


def restore_built_pipeline(result: GenerateResponse) -> BuiltPipeline:
    built = built_pipeline_from_result(result)
    built.node_traces = list(result.node_traces)
    return built


def update_asset_reference_generation_metadata(
    result: GenerateResponse,
    detail: str,
    generation_failed: bool = False,
) -> None:
    status: Literal["done", "skipped"] = "skipped" if generation_failed else "done"
    for step in result.pipeline:
        if step.key == "asset_reference_images":
            step.status = status
            step.detail = detail
            break
    else:
        result.pipeline.append(
            PipelineStep(
                key="asset_reference_images",
                name="基础资产参考图",
                status=status,
                detail=detail,
            )
        )

    refresh_assets_trace_from_result(result)
    built = restore_built_pipeline(result)
    update_character_reference_node_trace(built)
    result.node_traces = built.node_traces


def clone_generate_response(result: GenerateResponse) -> GenerateResponse:
    model_copy = getattr(result, "model_copy", None)
    if callable(model_copy):
        return model_copy(deep=True)
    return result.copy(deep=True)


def merge_asset_generation_response(
    request_id: str,
    asset_request: AssetImageRequest,
    base_result: GenerateResponse,
    built: BuiltPipeline,
    detail: str,
    generation_failed: bool = False,
) -> GenerateResponse:
    with asset_save_lock(request_id):
        latest = get_result(request_id)
        merged = clone_generate_response(latest or base_result)

        if asset_request.asset_type == "character":
            source = next(
                (item for item in built.characters if item.character_id == asset_request.asset_id),
                None,
            )
            target = next((item for item in merged.characters if item.character_id == asset_request.asset_id), None)
            if source and target:
                target.needs_reference_image = source.needs_reference_image
                target.reference_reason = source.reference_reason
                copy_character_form_images(source, target)
                sync_character_primary_form(target)

        elif asset_request.asset_type == "location":
            source = next(
                (item for item in built.locations if item.location_id == asset_request.asset_id),
                None,
            )
            target = next((item for item in merged.locations if item.location_id == asset_request.asset_id), None)
            if source and target:
                target.reference_image = source.reference_image
                target.reference_prompt = source.reference_prompt
                target.reference_status = source.reference_status
                target.reference_error = source.reference_error

        update_asset_reference_generation_metadata(merged, detail, generation_failed)
        sync_panel_reference_images_from_assets(
            merged.panels,
            merged.characters,
            merged.locations,
            merged.beat_asset_snapshots,
        )
        return set_result(request_id, merged)


def generated_panel_uses_asset(result: GenerateResponse, asset_request: AssetImageRequest) -> bool:
    for panel in result.panels:
        if panel.image_status != "generated" or not panel.image_url:
            continue
        if asset_request.asset_type == "character":
            for ref in panel.character_refs:
                if ref.character_id != asset_request.asset_id:
                    continue
                if asset_request.form_id and ref.form_id != asset_request.form_id:
                    continue
                if asset_request.variant_id and ref.variant_id != asset_request.variant_id:
                    continue
                return True
        elif asset_request.asset_type == "location":
            if panel.location_ref and panel.location_ref.location_id == asset_request.asset_id:
                return True
    return False


@app.post("/api/generate/{request_id}/confirm-assets", response_model=JobSnapshot, status_code=202)
def confirm_asset_review(
    request_id: str,
    review_request: AssetReviewRequest,
    background_tasks: BackgroundTasks,
) -> JobSnapshot:
    result = get_result_or_404(request_id)
    if not result.awaiting_asset_confirmation:
        progress = get_progress(request_id)
        if progress and progress.status == "running":
            raise HTTPException(status_code=409, detail=api_error_detail("ASSET_REVIEW_ALREADY_SUBMITTED", "资产核验确认已提交，正在继续生成，请勿重复点击", "asset_review", True))
        raise HTTPException(status_code=409, detail=api_error_detail("ASSET_REVIEW_NOT_WAITING", "当前结果不在资产核验等待状态", "asset_review", False))
    response, continuation_request = apply_asset_review_decisions(request_id, result, review_request)
    progress = get_progress(request_id)
    job_record = start_job(
        result_id=request_id,
        kind="confirm_assets",
        message=progress.detail if progress else "资产核验已应用，后台继续生成",
    )
    background_tasks.add_task(continue_after_asset_review, continuation_request, job_record["job_id"])
    return build_job_snapshot(request_id, response, progress, job_record)


@app.post("/api/generate/{request_id}/asset-image", response_model=JobSnapshot, status_code=202)
def generate_asset_image(
    request_id: str,
    asset_request: AssetImageRequest,
    background_tasks: BackgroundTasks,
) -> JobSnapshot:
    result = get_result(request_id)
    if not result:
        raise HTTPException(status_code=404, detail=api_error_detail("RESULT_NOT_FOUND", "结果不存在", "asset_reference_images"))
    if result.awaiting_asset_confirmation:
        raise HTTPException(status_code=409, detail=api_error_detail("ASSET_REVIEW_REQUIRED", "请先完成人工资产核验，再生成资产参考图", "asset_reference_images", True))

    settings = get_openai_settings()
    if not settings.image_api_keys:
        raise HTTPException(status_code=502, detail=api_error_detail("IMAGE_API_KEY_MISSING", "未配置 OPENAI_IMAGE_API_KEYS / OPENAI_IMAGE_API_KEY", "asset_reference_images", False))

    progress = set_progress(request_id, "asset_reference_images", "收到资产参考图生成请求，后台开始处理")
    job_record = start_job(
        result_id=request_id,
        kind="generate_asset_image",
        target_asset_key=asset_target_key(asset_request),
        message=progress.detail,
    )
    background_tasks.add_task(run_asset_image_generation, request_id, asset_request.model_copy(deep=True), job_record["job_id"])
    return build_job_snapshot(request_id, result, progress, job_record)


def run_asset_image_generation(request_id: str, asset_request: AssetImageRequest, job_id: str = "") -> GenerateResponse:
    result = get_result(request_id)
    if not result:
        fail_backend_job(job_id, "结果不存在，无法生成资产参考图")
        raise HTTPException(status_code=404, detail=api_error_detail("RESULT_NOT_FOUND", "结果不存在", "asset_reference_images"))
    if result.awaiting_asset_confirmation:
        fail_backend_job(job_id, "请先完成人工资产核验，再生成资产参考图", result)
        raise HTTPException(status_code=409, detail=api_error_detail("ASSET_REVIEW_REQUIRED", "请先完成人工资产核验，再生成资产参考图", "asset_reference_images", True))

    settings = get_openai_settings()
    if not settings.image_api_keys:
        fail_backend_job(job_id, "未配置 OPENAI_IMAGE_API_KEYS / OPENAI_IMAGE_API_KEY", result)
        raise HTTPException(status_code=502, detail=api_error_detail("IMAGE_API_KEY_MISSING", "未配置 OPENAI_IMAGE_API_KEYS / OPENAI_IMAGE_API_KEY", "asset_reference_images", False))

    working_result = clone_generate_response(result)
    copy_conversation_asset_images_by_id(
        working_result.conversation_id or request_id,
        working_result.characters,
        working_result.locations,
    )
    request = request_from_result(working_result)
    built = restore_built_pipeline(working_result)
    refresh_asset_reference_prompts(built.characters, built.locations, request.style)
    detail = ""
    generation_failed = False

    def mark_requested_asset_failed(error: str) -> str:
        if asset_request.asset_type == "character":
            character = next((item for item in built.characters if item.character_id == asset_request.asset_id), None)
            form = find_character_form(character, asset_request.form_id) if character else None
            if character:
                if form:
                    variant = find_character_visual_variant(form, asset_request.variant_id)
                    variant.reference_status = "failed"
                    variant.reference_error = error
                    if variant.variant_id == ensure_form_visual_variants(form)[0].variant_id:
                        form.reference_status = "failed"
                        form.reference_error = error
                    sync_character_primary_form(character)
                return f"角色视觉版本定妆图 {character.character_id} 生成失败：{error}"
        elif asset_request.asset_type == "location":
            location = next((item for item in built.locations if item.location_id == asset_request.asset_id), None)
            if location:
                location.reference_status = "failed"
                location.reference_error = error
                return f"地点基础参考图 {location.location_id} 生成失败：{error}"
        return f"资产参考图生成失败：{error}"

    try:
        if asset_request.asset_type == "character":
            character = next((item for item in built.characters if item.character_id == asset_request.asset_id), None)
            if not character:
                raise HTTPException(status_code=404, detail=api_error_detail("CHARACTER_ASSET_NOT_FOUND", "character asset not found", "asset_reference_images"))
            ensure_character_forms(character)
            form = find_character_form(character, asset_request.form_id)
            variant = find_character_visual_variant(form, asset_request.variant_id)
            base_variant = base_variant_for_generation(form, variant)
            character.needs_reference_image = True
            if not character.reference_reason:
                character.reference_reason = "前端手动选择生成角色参考图"

            if variant.reference_image and variant.reference_status == "generated" and not asset_request.force_regenerate:
                detail = f"已复用角色视觉版本定妆图 {character.character_id}/{form.form_id}/{variant.variant_id}，无需重新生成"
                sync_form_from_primary_variant(form)
                sync_character_primary_form(character)
                response = merge_asset_generation_response(request_id, asset_request, working_result, built, detail)
                update_conversation_asset_registry_from_result(response)
                set_progress(request_id, "asset_reference_images", detail, status="done")
                complete_backend_job(job_id, response, detail)
                return response

            set_progress(
                request_id,
                "asset_reference_images",
                (
                    f"正在重新生成角色视觉版本定妆图 {character.character_id}/{form.form_id}/{variant.variant_id}"
                    if asset_request.force_regenerate and variant.reference_image
                    else f"正在生成角色视觉版本定妆图 {character.character_id}/{form.form_id}/{variant.variant_id}"
                ),
            )
            variant.reference_status = "pending"
            variant.reference_error = ""
            variant.reference_prompt = character_reference_prompt(character, request.style, form, variant, base_variant)
            references = variant_reference_images(form, variant)
            require_reference = bool(base_variant and references)
            variant.reference_image = generate_reference_image(
                settings,
                variant.reference_prompt,
                references,
                require_reference=require_reference,
            )
            variant.reference_status = "generated"
            variant.reference_error = ""
            if variant.variant_id == ensure_form_visual_variants(form)[0].variant_id:
                form.reference_image = variant.reference_image
                form.reference_prompt = variant.reference_prompt
                form.reference_status = variant.reference_status
                form.reference_error = variant.reference_error
            detail = (
                f"已重新生成角色视觉版本定妆图 {character.character_id}/{form.form_id}/{variant.variant_id}"
                if asset_request.force_regenerate
                else f"已生成角色视觉版本定妆图 {character.character_id}/{form.form_id}/{variant.variant_id}"
            )
            sync_character_primary_form(character)

        elif asset_request.asset_type == "location":
            location = next((item for item in built.locations if item.location_id == asset_request.asset_id), None)
            if not location:
                raise HTTPException(status_code=404, detail=api_error_detail("LOCATION_ASSET_NOT_FOUND", "location asset not found", "asset_reference_images"))
            if location.reference_image and location.reference_status == "generated" and not asset_request.force_regenerate:
                detail = f"已复用地点基础参考图 {location.location_id}，无需重新生成"
                response = merge_asset_generation_response(request_id, asset_request, working_result, built, detail)
                update_conversation_asset_registry_from_result(response)
                set_progress(request_id, "asset_reference_images", detail, status="done")
                complete_backend_job(job_id, response, detail)
                return response
            set_progress(
                request_id,
                "asset_reference_images",
                (
                    f"正在重新生成地点基础参考图 {location.location_id}"
                    if asset_request.force_regenerate and location.reference_image
                    else f"正在生成地点基础参考图 {location.location_id}"
                ),
            )
            location.reference_status = "pending"
            location.reference_error = ""
            location.reference_prompt = location_reference_prompt(location, request.style, built.locations)
            location.reference_image = generate_image_from_text(
                settings,
                openai_post_json,
                location.reference_prompt,
            )
            location.reference_status = "generated"
            detail = (
                f"已重新生成地点基础参考图 {location.location_id}"
                if asset_request.force_regenerate
                else f"已生成地点基础参考图 {location.location_id}"
            )
        else:
            raise HTTPException(status_code=400, detail=api_error_detail("UNSUPPORTED_ASSET_TYPE", "unsupported asset type", "asset_reference_images"))

    except HTTPException:
        fail_backend_job(job_id, "资产参考图生成请求无效", working_result)
        raise
    except PipelineCancelled as exc:
        set_progress(request_id, "asset_reference_images", str(exc), status="failed")
        fail_backend_job(job_id, str(exc), working_result)
        raise HTTPException(status_code=499, detail=api_error_detail("PIPELINE_CANCELLED", str(exc), "asset_reference_images", True)) from exc
    except RuntimeError as exc:
        generation_failed = True
        error = short_text(str(exc), 220)
        detail = mark_requested_asset_failed(error)
    except Exception as exc:
        generation_failed = True
        raw_error = str(exc) or exc.__class__.__name__
        error = f"后端处理异常：{short_text(raw_error, 180)}"
        detail = mark_requested_asset_failed(error)

    try:
        response = merge_asset_generation_response(
            request_id,
            asset_request,
            working_result,
            built,
            detail,
            generation_failed,
        )
        update_conversation_asset_registry_from_result(response)
        set_progress(request_id, "asset_reference_images", detail, status="failed" if generation_failed else "done")
        if generation_failed:
            fail_backend_job(job_id, detail, response)
        else:
            complete_backend_job(job_id, response, detail)
        return response
    except PipelineCancelled as exc:
        set_progress(request_id, "asset_reference_images", str(exc), status="failed")
        fail_backend_job(job_id, str(exc), working_result)
        raise HTTPException(status_code=499, detail=api_error_detail("PIPELINE_CANCELLED", str(exc), "asset_reference_images", True)) from exc
    except Exception as exc:
        error = short_text(str(exc) or exc.__class__.__name__, 180)
        detail = f"资产参考图结果保存失败：{error}"
        set_progress(request_id, "asset_reference_images", detail, status="failed")
        fail_backend_job(job_id, detail, working_result)
        raise HTTPException(status_code=502, detail=api_error_detail("ASSET_IMAGE_SAVE_FAILED", detail, "asset_reference_images", True)) from exc


@app.post("/api/generate/{request_id}/continue-images", response_model=JobSnapshot, status_code=202)
def continue_images(
    request_id: str,
    background_tasks: BackgroundTasks,
    continue_request: ContinueImagesRequest | None = None,
) -> JobSnapshot:
    result = get_result(request_id)
    if not result:
        raise HTTPException(status_code=404, detail=api_error_detail("RESULT_NOT_FOUND", "结果不存在", "image_generation"))
    if not result.awaiting_image_confirmation:
        raise HTTPException(status_code=400, detail=api_error_detail("IMAGE_CONFIRMATION_NOT_WAITING", "当前结果不在分镜图片等待确认状态", "image_generation"))

    clear_cancel_request(request_id)
    progress = set_progress(request_id, "image_generation", "收到继续生成图片请求，后台开始处理")
    job_record = start_job(result_id=request_id, kind="continue_images", message=progress.detail)
    background_tasks.add_task(
        run_continue_images,
        request_id,
        continue_request.model_copy(deep=True) if continue_request else None,
        job_record["job_id"],
    )
    return build_job_snapshot(request_id, result, progress, job_record)


def run_continue_images(
    request_id: str,
    continue_request: ContinueImagesRequest | None = None,
    job_id: str = "",
) -> GenerateResponse:
    result = get_result(request_id)
    if not result:
        set_progress(request_id, "failed", "结果不存在，无法继续生成图片", status="failed")
        fail_backend_job(job_id, "结果不存在，无法继续生成图片")
        raise HTTPException(status_code=404, detail=api_error_detail("RESULT_NOT_FOUND", "结果不存在", "image_generation"))
    if not result.awaiting_image_confirmation:
        set_progress(request_id, "failed", "当前结果不在分镜图片等待确认状态", status="failed")
        fail_backend_job(job_id, "当前结果不在分镜图片等待确认状态", result)
        raise HTTPException(status_code=400, detail=api_error_detail("IMAGE_CONFIRMATION_NOT_WAITING", "当前结果不在分镜图片等待确认状态", "image_generation"))

    clear_cancel_request(request_id)
    request = request_from_result(result)
    built = restore_built_pipeline(result)
    for panel in built.panels:
        panel.text_render_mode = request.text_render_mode
    set_progress(request_id, "image_generation", "收到继续生成图片请求，开始生成参考图和分镜图片")

    try:
        def publish_partial(image_status: Literal["running", "done", "skipped"], image_detail: str) -> None:
            update_image_node_trace(built, image_status, image_detail)
            set_result_preserving_existing_asset_images(
                request_id,
                make_generate_response(
                    request_id,
                    request,
                    built,
                    image_status,
                    image_detail,
                ),
            )

        image_status, image_detail = apply_generated_images(
            built.characters,
            built.locations,
            built.beat_asset_snapshots,
            built.panels,
            request.style,
            request_id,
            publish_partial,
        )
        update_image_node_trace(built, image_status, image_detail)
        response = make_generate_response(request_id, request, built, image_status, image_detail)
        response = set_result_preserving_existing_asset_images(request_id, response)
        update_conversation_asset_registry_from_result(response)
        set_progress(request_id, "completed", f"生成完成：{len(built.panels)} 个分镜，{len(response.pages)} 页", status="done")
        complete_backend_job(job_id, response, f"生成完成：{len(built.panels)} 个分镜，{len(response.pages)} 页")
        clear_cancel_request(request_id)
        return response
    except ImageRetryConfirmationRequired as exc:
        response = make_image_retry_confirmation_response(request_id, request, built, short_text(str(exc), 260))
        complete_backend_job(job_id, response, short_text(str(exc), 260))
        return response
    except PipelineCancelled as exc:
        set_progress(request_id, "failed", str(exc), status="failed")
        fail_backend_job(job_id, str(exc), result)
        clear_cancel_request(request_id)
        raise HTTPException(status_code=499, detail=api_error_detail("PIPELINE_CANCELLED", str(exc), "image_generation", True)) from exc
    except PipelineHaltError as exc:
        set_progress(request_id, "failed", f"生成已停止：{short_text(str(exc), 180)}", status="failed")
        fail_backend_job(job_id, f"生成已停止：{short_text(str(exc), 180)}", result)
        clear_cancel_request(request_id)
        raise HTTPException(status_code=502, detail=api_error_detail("PIPELINE_HALTED", str(exc), "image_generation", True)) from exc
    except Exception as exc:
        detail = f"分镜图片生成后端异常：{short_text(str(exc) or exc.__class__.__name__, 180)}"
        set_progress(request_id, "failed", detail, status="failed")
        fail_backend_job(job_id, detail, result)
        clear_cancel_request(request_id)
        raise HTTPException(status_code=502, detail=api_error_detail("PANEL_IMAGE_BACKEND_ERROR", detail, "image_generation", True)) from exc


@app.post("/api/generate/{request_id}/cancel-images", response_model=GenerateResponse)
def cancel_images(request_id: str) -> GenerateResponse:
    result = get_result(request_id)
    if not result:
        raise HTTPException(status_code=404, detail=api_error_detail("RESULT_NOT_FOUND", "结果不存在", "image_generation"))
    if not result.awaiting_image_confirmation:
        raise HTTPException(status_code=400, detail=api_error_detail("IMAGE_CONFIRMATION_NOT_WAITING", "当前结果不在分镜图片等待确认状态", "image_generation"))

    request = request_from_result(result)
    built = restore_built_pipeline(result)
    retry_confirmation = result.image_confirmation_reason == "retry"
    for panel in built.panels:
        if panel.image_status == "pending":
            panel.image_status = "skipped"
            panel.image_error = "已取消图片生成"
    detail = "前端选择不重新调用图片模型，图片生成流程已停止" if retry_confirmation else "前端选择不继续生成图片，未调用图片模型"
    update_image_node_trace(built, "skipped", detail)
    response = make_generate_response(
        request_id,
        request,
        built,
        "skipped",
        detail,
        awaiting_image_confirmation=False,
    )
    response = set_result(request_id, response)
    update_conversation_asset_registry_from_result(response)
    set_progress(request_id, "completed", f"生成完成：{len(built.panels)} 个分镜，{len(response.pages)} 页", status="done")
    return response
