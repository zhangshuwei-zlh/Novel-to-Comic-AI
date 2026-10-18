from __future__ import annotations

import base64
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock, Semaphore
from typing import Any, Callable, Literal
from urllib.parse import unquote

import httpx

from .prompts import panel_image_generation_prompt
from .conversation_asset_store import CONVERSATION_ASSET_IMAGES_DIR, CONVERSATION_ASSET_IMAGES_ROUTE
from .result_store import RESULT_ASSETS_DIR, RESULT_ASSETS_ROUTE
from .schemas import CharacterAsset, LocationAsset, PanelUnit, BeatAssetSnapshot, BeatCharacterState, BeatLocationState


ProgressCallback = Callable[[str, str, str], Any]
IMAGE_KEY_LOCK = Lock()
IMAGE_KEY_CURSOR = 0
IMAGE_REQUEST_LIMIT_LOCK = Lock()
IMAGE_REQUEST_LIMIT = 0
IMAGE_REQUEST_SEMAPHORE: Semaphore | None = None
SCREEN_SOURCE_WORDS = ("广告屏", "广告牌", "屏幕", "手机", "短信", "消息", "通知", "电量", "系统", "电视", "广播", "招牌", "公告", "弹窗")
PHONE_CONTEXT_WORDS = ("手机", "短信", "消息", "通知", "电量")
PANEL_BACKEND_SNAPSHOT_HEADING = "【后端 beat 资产快照】"
PANEL_BEAT_PEOPLE_HEADING = "【beat 人物要求】"
PANEL_BEAT_CHARACTER_ASSETS_HEADING = "【beat 角色资产引用】"
PANEL_BEAT_LOCATION_HEADING = "【beat 地点状态】"
PANEL_BACKEND_TEXT_HEADING = "【后端文字绘制摘要】"


@dataclass(frozen=True)
class PanelReferenceImage:
    image: str
    filename: str
    label: str
    usage: str


def short_text(text: str, max_len: int = 120) -> str:
    compact = re.sub(r"\s+", "", text)
    if len(compact) <= max_len:
        return compact
    return compact[:max_len] + "..."


def b64_or_url_to_data_url(value: str) -> str:
    if value.startswith("data:image/") or value.startswith("http://") or value.startswith("https://"):
        return value
    return f"data:image/png;base64,{value}"


def extract_image_url(response: dict[str, Any]) -> str:
    data = response.get("data")
    if not isinstance(data, list) or not data:
        raise RuntimeError("image response missing data")
    first = data[0]
    if not isinstance(first, dict):
        raise RuntimeError("image response malformed")
    b64_json = first.get("b64_json")
    if isinstance(b64_json, str) and b64_json:
        return f"data:image/png;base64,{b64_json}"
    image_url = first.get("url")
    if isinstance(image_url, str) and image_url:
        return image_url
    raise RuntimeError("image response missing url or b64_json")


def parse_image_json_response(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        body = short_text(response.text or "<empty response>", 180)
        raise RuntimeError(f"image api returned invalid JSON: {body}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"image api returned non-object JSON: {short_text(str(payload), 180)}")
    return payload


def image_api_keys(settings: Any) -> list[str]:
    keys = list(getattr(settings, "image_api_keys", ()) or ())
    if not keys and getattr(settings, "api_key", ""):
        keys = [settings.api_key]
    return keys


def image_key_sequence(settings: Any) -> list[tuple[int, str]]:
    global IMAGE_KEY_CURSOR

    providers = list(getattr(settings, "image_providers", ()) or ())
    if not providers:
        keys = image_api_keys(settings)
        providers = [
            type("ImageProvider", (), {"api_key": key, "base_url": image_base_url(settings)})()
            for key in keys
        ]
    if not providers:
        return []
    with IMAGE_KEY_LOCK:
        start = IMAGE_KEY_CURSOR % len(providers)
        IMAGE_KEY_CURSOR = (IMAGE_KEY_CURSOR + 1) % len(providers)
    return [((start + offset) % len(providers), providers[(start + offset) % len(providers)]) for offset in range(len(providers))]


def image_key_label(index: int) -> str:
    return f"image-key-{index + 1}"


def image_attempt_count(settings: Any) -> int:
    return max(1, int(getattr(settings, "image_retries", 0) or 0) + 1)


def image_attempt_label(index: int, attempt: int, total_attempts: int) -> str:
    label = image_key_label(index)
    if total_attempts <= 1:
        return label
    return f"{label}/attempt-{attempt}"


def sleep_before_next_image_attempt(attempt: int, total_attempts: int) -> None:
    if attempt >= total_attempts:
        return
    time.sleep(min(2.0 * attempt, 6.0))


def image_base_url(settings: Any) -> str:
    return getattr(settings, "image_base_url", "") or settings.base_url


def image_request_concurrency(settings: Any) -> int:
    return max(0, int(getattr(settings, "image_concurrency", 0) or 0))


def image_request_semaphore(limit: int) -> Semaphore:
    global IMAGE_REQUEST_LIMIT, IMAGE_REQUEST_SEMAPHORE

    with IMAGE_REQUEST_LIMIT_LOCK:
        if IMAGE_REQUEST_SEMAPHORE is None or IMAGE_REQUEST_LIMIT != limit:
            IMAGE_REQUEST_LIMIT = limit
            IMAGE_REQUEST_SEMAPHORE = Semaphore(limit)
        return IMAGE_REQUEST_SEMAPHORE


@contextmanager
def image_request_slot(settings: Any):
    limit = image_request_concurrency(settings)
    if limit <= 0:
        yield
        return

    semaphore = image_request_semaphore(limit)
    semaphore.acquire()
    try:
        yield
    finally:
        semaphore.release()


def image_json_post_with_key(settings: Any, api_key: str, base_url: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    with image_request_slot(settings):
        with httpx.Client(
            trust_env=False,
            timeout=settings.image_timeout,
            headers={"User-Agent": "curl/8.0"},
        ) as client:
            response = client.post(
                f"{base_url.rstrip('/')}/{path.lstrip('/')}",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()
            return parse_image_json_response(response)


def image_multipart_post_with_key(
    settings: Any,
    api_key: str,
    base_url: str,
    path: str,
    data: dict[str, str],
    files: list[tuple[str, tuple[str, bytes, str]]],
) -> dict[str, Any]:
    with image_request_slot(settings):
        with httpx.Client(trust_env=False, timeout=settings.image_timeout, headers={"User-Agent": "curl/8.0"}) as client:
            response = client.post(
                f"{base_url.rstrip('/')}/{path.lstrip('/')}",
                headers={"Authorization": f"Bearer {api_key}"},
                data=data,
                files=files,
            )
            response.raise_for_status()
            return parse_image_json_response(response)


def format_image_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}: {short_text(exc.response.text, 140)}"
    if isinstance(exc, httpx.RequestError):
        return f"network error: {exc}"
    return str(exc)


def generate_image_from_text(settings: Any, openai_post_json: Callable[..., dict[str, Any]], prompt: str) -> str:
    errors: list[str] = []
    payload = {
        "model": settings.image_model,
        "prompt": prompt,
        "size": settings.image_size,
    }
    total_attempts = image_attempt_count(settings)
    for attempt in range(1, total_attempts + 1):
        sequence = image_key_sequence(settings)
        if not sequence:
            raise RuntimeError("missing image api key")
        for index, provider in sequence:
            try:
                response = image_json_post_with_key(settings, provider.api_key, provider.base_url, "images/generations", payload)
                return extract_image_url(response)
            except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError) as exc:
                errors.append(f"{image_attempt_label(index, attempt, total_attempts)} {format_image_error(exc)}")
        sleep_before_next_image_attempt(attempt, total_attempts)
    raise RuntimeError("；".join(errors) or "image generation failed")


def data_url_to_file(data_url: str, filename: str) -> tuple[str, bytes, str]:
    if "," not in data_url:
        raise RuntimeError("reference image must be a data URL")
    header, payload = data_url.split(",", 1)
    media_type = "image/png"
    if ":" in header and ";" in header:
        media_type = header.split(":", 1)[1].split(";", 1)[0] or "image/png"
    return filename, base64.b64decode(payload), media_type


def remote_url_to_file(settings: Any, image_url: str, filename: str) -> tuple[str, bytes, str]:
    with httpx.Client(trust_env=False, timeout=settings.image_timeout, headers={"User-Agent": "curl/8.0"}) as client:
        response = client.get(image_url)
        response.raise_for_status()
        media_type = response.headers.get("content-type", "image/png").split(";", 1)[0] or "image/png"
        return filename, response.content, media_type


def image_media_type_from_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    if suffix == ".svg":
        return "image/svg+xml"
    return "image/png"


def media_type_extension(media_type: str) -> str:
    if media_type == "image/jpeg":
        return "jpg"
    if media_type == "image/webp":
        return "webp"
    if media_type == "image/svg+xml":
        return "svg"
    return "png"


def filename_with_media_extension(filename: str, media_type: str) -> str:
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    return f"{stem}.{media_type_extension(media_type)}"


def local_result_asset_to_file(image: str, filename: str) -> tuple[str, bytes, str]:
    prefix = f"{RESULT_ASSETS_ROUTE}/"
    if not image.startswith(prefix):
        raise RuntimeError("unsupported local reference image")
    relative = unquote(image[len(prefix) :])
    path = (RESULT_ASSETS_DIR / relative).resolve()
    root = RESULT_ASSETS_DIR.resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise RuntimeError("local reference image not found")
    media_type = image_media_type_from_path(path)
    return filename_with_media_extension(filename, media_type), path.read_bytes(), media_type


def local_conversation_asset_to_file(image: str, filename: str) -> tuple[str, bytes, str]:
    prefix = f"{CONVERSATION_ASSET_IMAGES_ROUTE}/"
    if not image.startswith(prefix):
        raise RuntimeError("unsupported conversation asset image")
    relative = unquote(image[len(prefix) :])
    path = (CONVERSATION_ASSET_IMAGES_DIR / relative).resolve()
    root = CONVERSATION_ASSET_IMAGES_DIR.resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise RuntimeError("conversation asset image not found")
    media_type = image_media_type_from_path(path)
    return filename_with_media_extension(filename, media_type), path.read_bytes(), media_type


def reference_image_to_file(settings: Any, image: str, filename: str) -> tuple[str, bytes, str]:
    if image.startswith("data:image/"):
        data_filename, data, media_type = data_url_to_file(image, filename)
        return filename_with_media_extension(data_filename, media_type), data, media_type
    if image.startswith(f"{CONVERSATION_ASSET_IMAGES_ROUTE}/"):
        return local_conversation_asset_to_file(image, filename)
    if image.startswith(f"{RESULT_ASSETS_ROUTE}/"):
        return local_result_asset_to_file(image, filename)
    if image.startswith(("http://", "https://")):
        remote_filename, data, media_type = remote_url_to_file(settings, image, filename)
        return filename_with_media_extension(remote_filename, media_type), data, media_type
    raise RuntimeError("unsupported reference image")


def generate_image_with_references(settings: Any, prompt: str, reference_images: list[str]) -> str:
    files = []
    for index, image in enumerate(reference_images[:8], start=1):
        try:
            files.append(("image[]", reference_image_to_file(settings, image, f"reference-{index}.png")))
        except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError):
            continue
    if not files:
        raise RuntimeError("no usable reference images")

    errors: list[str] = []
    data = {
        "model": settings.image_model,
        "prompt": prompt,
        "size": settings.image_size,
    }
    total_attempts = image_attempt_count(settings)
    for attempt in range(1, total_attempts + 1):
        sequence = image_key_sequence(settings)
        if not sequence:
            raise RuntimeError("missing image api key")
        for index, provider in sequence:
            try:
                response = image_multipart_post_with_key(settings, provider.api_key, provider.base_url, "images/edits", data, files)
                return extract_image_url(response)
            except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError) as exc:
                errors.append(f"{image_attempt_label(index, attempt, total_attempts)} {format_image_error(exc)}")
        sleep_before_next_image_attempt(attempt, total_attempts)
    raise RuntimeError("；".join(errors) or "image edit failed")


def generate_reference_image(
    settings: Any,
    prompt: str,
    reference_images: list[str] | None = None,
    require_reference: bool = False,
) -> str:
    if reference_images:
        try:
            return generate_image_with_references(settings, prompt, reference_images)
        except RuntimeError:
            if require_reference:
                raise
    return generate_image_from_text(settings, None, prompt)


def apply_reference_images_to_snapshots(
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    snapshots: list[BeatAssetSnapshot],
) -> None:
    for snapshot in snapshots:
        for state in snapshot.character_states:
            state.reference_image = ""
            state.reference_status = "skipped"
            state.reference_error = "状态参考图已关闭，角色当前状态由最终图片 prompt 描述"
        if snapshot.location_state:
            snapshot.location_state.reference_image = ""
            snapshot.location_state.reference_status = "skipped"
            snapshot.location_state.reference_error = "状态参考图已关闭，地点时间/天气/光线由最终图片 prompt 描述"


def find_character(characters: list[CharacterAsset], character_id: str) -> CharacterAsset | None:
    return next((character for character in characters if character.character_id == character_id), None)


def find_character_form(character: CharacterAsset, form_id: str = "", form_name: str = "") -> Any:
    forms = character.forms
    if not forms:
        return None
    if form_id:
        found = next((form for form in forms if form.form_id == form_id), None)
        if found:
            return found
    if form_name:
        found = next((form for form in forms if form.form_name == form_name), None)
        if found:
            return found
    return forms[0]


def find_character_visual_variant(form: Any, variant_id: str = "") -> Any | None:
    variants = getattr(form, "visual_variants", None) or []
    if not variants:
        return None
    if variant_id:
        found = next((variant for variant in variants if getattr(variant, "variant_id", "") == variant_id), None)
        if found:
            return found
    return variants[0]


def find_location(locations: list[LocationAsset], location_id: str) -> LocationAsset | None:
    return next((location for location in locations if location.location_id == location_id), None)


def sync_location_ref_environment_fields(panel: PanelUnit, location: LocationAsset) -> None:
    if not panel.location_ref:
        return
    panel.location_ref.location_hierarchy = location.location_hierarchy


def location_hierarchy_prompt_instruction(panel: PanelUnit) -> str:
    ref = panel.location_ref
    if not ref or not ref.location_hierarchy:
        return ""
    return f"地点层级关系：{ref.location_hierarchy}。该关系只作为空间语境，当前画面主体仍是当前地点 {ref.name}。"


def snapshot_for_panel(snapshots: list[BeatAssetSnapshot], panel: PanelUnit) -> BeatAssetSnapshot | None:
    return next((snapshot for snapshot in snapshots if snapshot.beat_id == panel.beat_id), None)


def find_character_state(snapshot: BeatAssetSnapshot | None, character_id: str, state_id: str) -> BeatCharacterState | None:
    if not snapshot:
        return None
    return next(
        (
            state
            for state in snapshot.character_states
            if state.state_id == state_id or state.character_id == character_id
        ),
        None,
    )


def find_location_state(snapshot: BeatAssetSnapshot | None, location_id: str, state_id: str) -> BeatLocationState | None:
    if not snapshot or not snapshot.location_state:
        return None
    state = snapshot.location_state
    if state.state_id == state_id or state.location_id == location_id:
        return state
    return None


def ensure_panel_reference_images(
    settings: Any,
    openai_post_json: Callable[..., dict[str, Any]],
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    snapshots: list[BeatAssetSnapshot],
    panel: PanelUnit,
    style: str,
    request_id: str,
    set_progress: ProgressCallback,
) -> tuple[Literal["done", "skipped", "failed"], str]:
    if not image_api_keys(settings):
        return "skipped", "未配置 API key，跳过当前分镜参考图生成"

    available = 0
    missing = 0
    skipped_reference_characters = 0
    snapshot = snapshot_for_panel(snapshots, panel)
    for character_ref in panel.character_refs:
        character = find_character(characters, character_ref.character_id)
        if not character:
            continue
        if not character.needs_reference_image:
            reason = character.reference_reason or "基础资产识别判定该角色无需生成定妆参考图"
            character.reference_status = "skipped"
            character.reference_error = reason
            character_ref.reference_image = ""
            state = find_character_state(snapshot, character_ref.character_id, character_ref.state_id)
            if state:
                state.reference_image = ""
                state.reference_status = "skipped"
                state.reference_error = reason
            skipped_reference_characters += 1
            continue

        state = find_character_state(snapshot, character_ref.character_id, character_ref.state_id)
        if state:
            state.reference_image = ""
            state.reference_status = "skipped"
            state.reference_error = "状态参考图已关闭，角色当前状态由最终图片 prompt 描述"
        form = find_character_form(character, character_ref.form_id, character_ref.form_name)
        if form:
            character_ref.form_id = form.form_id
            character_ref.form_name = form.form_name
            variant = find_character_visual_variant(form, getattr(character_ref, "variant_id", ""))
            if variant and getattr(variant, "reference_image", "") and getattr(variant, "reference_status", "") == "generated":
                character_ref.variant_id = variant.variant_id
                character_ref.reference_image = variant.reference_image
            elif not character_ref.reference_image:
                character_ref.reference_image = form.reference_image
        else:
            character_ref.reference_image = character.reference_image
        if character_ref.reference_image:
            available += 1
        else:
            missing += 1

    if panel.location_ref:
        location = find_location(locations, panel.location_ref.location_id)
    else:
        location = None
    if location and panel.location_ref:
        sync_location_ref_environment_fields(panel, location)
    if location and panel.location_ref:
        state = find_location_state(snapshot, panel.location_ref.location_id, panel.location_ref.state_id)
        if state:
            state.reference_image = ""
            state.reference_status = "skipped"
            state.reference_error = "状态参考图已关闭，地点时间/天气/光线由最终图片 prompt 描述"
        panel.location_ref.reference_image = location.reference_image
        if location.reference_image:
            available += 1
        else:
            missing += 1

    if available or missing:
        suffix_parts = []
        if available:
            suffix_parts.append(f"引用已生成参考图 {available} 张")
        if missing:
            suffix_parts.append(f"缺少未生成资产图 {missing} 张")
        if skipped_reference_characters:
            suffix_parts.append(f"跳过无需定妆角色 {skipped_reference_characters} 个")
        return "skipped", f"{panel.panel_id} {'，'.join(suffix_parts)}"
    if skipped_reference_characters:
        return "skipped", f"{panel.panel_id} 跳过无需定妆角色 {skipped_reference_characters} 个，参考图已复用或无须生成"
    return "skipped", f"{panel.panel_id} 参考图已复用或无须生成"


def safe_reference_filename_part(value: str) -> str:
    compact = re.sub(r"\s+", "-", value.strip())
    compact = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "", compact)
    return compact.strip("-_")


def reference_filename(prefix: str, asset_id: str, name: str, variant: str) -> str:
    parts = [safe_reference_filename_part(part) for part in (prefix, asset_id, name, variant)]
    return "-".join(part for part in parts if part) + ".png"


def image_value_extension(image: str) -> str:
    if image.startswith("data:image/"):
        header = image.split(",", 1)[0]
        if ":" in header and ";" in header:
            return media_type_extension(header.split(":", 1)[1].split(";", 1)[0] or "image/png")
    path = image.split("?", 1)[0].split("#", 1)[0]
    suffix = Path(path).suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "jpg"
    if suffix in {".png", ".webp", ".svg"}:
        return suffix.lstrip(".")
    return "png"


def reference_filename_for_image(filename: str, image: str) -> str:
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    return f"{stem}.{image_value_extension(image)}"


def panel_reference_images(panel: PanelUnit) -> list[PanelReferenceImage]:
    references: list[PanelReferenceImage] = []
    seen = set()

    def append_reference(image: str, filename: str, label: str, usage: str) -> None:
        if image and image not in seen:
            seen.add(image)
            references.append(PanelReferenceImage(image=image, filename=reference_filename_for_image(filename, image), label=label, usage=usage))

    for character_ref in panel.character_refs:
        form_label = character_ref.form_name or "基础形态"
        variant_id = getattr(character_ref, "variant_id", "")
        variant_label = variant_id
        ref_label = f"{form_label} / {variant_label}" if variant_label else form_label
        form_filename_name = (
            f"{character_ref.form_id}-{variant_id}-{character_ref.name}-{form_label}-{variant_label}"
            if character_ref.form_id and variant_id
            else f"{character_ref.form_id}-{character_ref.name}-{form_label}"
            if character_ref.form_id
            else character_ref.name
        )
        append_reference(
            character_ref.reference_image,
            reference_filename("character", character_ref.character_id, form_filename_name, "fullbody"),
            f"{character_ref.name}，{ref_label}，全身定妆图",
            f"绘制{character_ref.name}的{ref_label}时参考这张图的脸部、五官比例、体型比例、肤色/肌肤色调、服装款式和整体气质。",
        )
    if panel.location_ref:
        append_reference(
            panel.location_ref.reference_image,
            reference_filename("location", panel.location_ref.location_id, panel.location_ref.name, "base"),
            f"{panel.location_ref.name}，地点参考图",
            "只用于环境、空间布局、光线和主要道具，不用于人物外貌。",
        )
    return references


def panel_reference_image_map(references: list[PanelReferenceImage]) -> str:
    if not references:
        return "无"
    return "\n".join(f"- {reference.filename}：{reference.label}。{reference.usage}" for reference in references)


def panel_reference_upload_files(
    settings: Any,
    references: list[PanelReferenceImage],
) -> tuple[list[tuple[str, tuple[str, bytes, str]]], list[PanelReferenceImage]]:
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    usable_references: list[PanelReferenceImage] = []
    for reference in references[:8]:
        try:
            filename, data, media_type = reference_image_to_file(settings, reference.image, reference.filename)
        except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError, OSError):
            continue
        files.append(("image[]", (filename, data, media_type)))
        usable_references.append(replace(reference, filename=filename))
    return files, usable_references


def panel_people_instruction(panel: PanelUnit) -> str:
    names = panel_visible_names(panel)
    if not names:
        return "画面人物要求：本格可以是环境空镜，不要额外添加主角。"
    if len(names) == 1:
        return f"画面人物要求：必须清楚出现 1 个角色：{names[0]}。"
    return (
        f"画面人物要求：必须同时清楚出现 {len(names)} 个角色：{'、'.join(names)}。"
        "每个人都要可见可辨，可以前后景错位，但不要漏人，不要合并成一个人，不要只画其中一个。"
    )


def clean_overlay_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = cleaned.strip(" “”“\"")
    cleaned = re.sub(r"^[【\[]\s*", "", cleaned)
    cleaned = re.sub(r"\s*[】\]]$", "", cleaned)
    match = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]{1,10})[：:]\s*(.+)$", cleaned)
    if match:
        cleaned = match.group(2).strip()
    return cleaned


def overlay_source_text(panel: PanelUnit, item: Any) -> str:
    return f"{getattr(item, 'speaker', '')}{getattr(item, 'placement_hint', '')}{getattr(item, 'text', '')}{panel.original_text}{panel.plot_content}"


def overlay_kind(panel: PanelUnit, item: Any) -> str:
    source = overlay_source_text(panel, item)
    if item.text_type == "sfx":
        return "sfx"
    if item.text_type == "screen_text":
        return "screen"
    if any(word in source for word in SCREEN_SOURCE_WORDS):
        return "screen"
    if item.text_type in {"narration", "emotion"}:
        return "caption"
    return "bubble"


def overlay_label(panel: PanelUnit, item: Any) -> str:
    kind = overlay_kind(panel, item)
    if kind == "sfx":
        return "音效字"
    if kind == "screen":
        source = overlay_source_text(panel, item)
        return "手机消息框" if any(word in source for word in PHONE_CONTEXT_WORDS) else "屏幕文字框"
    if kind == "caption":
        return "旁白框"
    return "对白气泡"


def direct_text_style_instruction(panel: PanelUnit, item: Any, index: int) -> str:
    safe_areas = ("右上角", "左下角", "画面上方或边角")
    text = clean_overlay_text(getattr(item, "text", ""))
    speaker = clean_overlay_text(getattr(item, "speaker", ""))
    placement = clean_overlay_text(getattr(item, "placement_hint", ""))
    text_type = getattr(item, "text_type", "")
    kind = overlay_kind(panel, item)
    base = (
        f"{index}. 文字内容必须只写「{text}」，不要写“{speaker}说”或“{speaker}：”这类说明性前缀；"
        if speaker and text_type in {"dialogue", "monologue"}
        else f"{index}. 文字内容必须只写「{text}」；"
    )
    avoid_rule = (
        "不得覆盖主要人物脸部、眼睛、嘴、手部动作、关键道具和角色身体主体；"
        "与人物边缘保持清晰间距，文字层级在画面上方但不能压住人物。"
    )
    font_rule = "字体大小按画面比例控制，清晰可读但不过大，单个文字元素不超过画面宽度的三分之一，优先 1-3 行短句换行。"

    if text_type in {"dialogue", "monologue"}:
        target = f"放在说话人 {speaker} 附近，气泡尾巴指向 {speaker}，" if speaker else "放在对应说话角色附近，气泡尾巴指向说话者，"
        if text_type == "monologue":
            target = f"放在角色 {speaker} 附近，用内心独白/思考气泡表现，" if speaker else "放在对应角色附近，用内心独白/思考气泡表现，"
        return (
            base
            + target
            + f"参考区域：{placement or safe_areas[(index - 1) % len(safe_areas)]}。"
            "使用漫画气泡/内心独白框：透明或半透明背景，黑色边界线，黑色或深色清晰字体；"
            + font_rule
            + avoid_rule
        )

    if kind == "sfx":
        return (
            base
            + f"作为音效字放在动作发生处附近，参考区域：{placement or safe_areas[(index - 1) % len(safe_areas)]}。"
            "只画文字本身，不要气泡、不要旁白框、不要矩形底框；可用加粗、倾斜、描边或动态排版增强冲击力。"
            + font_rule
            + avoid_rule
        )

    if kind == "screen":
        return (
            base
            + "作为屏幕/手机/广告牌/招牌上的文字，必须贴合对应物体表面透视，不能另加对白气泡或旁白框；"
            + font_rule
            + avoid_rule
        )

    return (
        base
        + f"作为环境交代/旁白文字放在画面边缘或环境空白区，参考区域：{placement or safe_areas[(index - 1) % len(safe_areas)]}。"
        "只画文字本身，不要气泡、不要旁白框、不要矩形底框；"
        + font_rule
        + avoid_rule
    )


def model_direct_text_plan(panel: PanelUnit) -> str:
    if not panel.display_texts:
        return "本格没有文字内容，不要添加任何文字、气泡、旁白框、音效字、水印或签名。"
    item_instructions = " ".join(
        direct_text_style_instruction(panel, item, index)
        for index, item in enumerate(panel.display_texts, start=1)
    )
    return (
        f"本格必须直接绘制 {len(panel.display_texts)} 个漫画文字元素。"
        "文字必须完全按引号内内容绘制，中文要准确可读，不得错字、漏字、乱码、镜像文字、额外文字或水印。"
        "阅读顺序从上到下、从左到右；多个文字元素不能互相重叠。"
        f"{item_instructions}"
    )


def environment_visual_lock(panel: PanelUnit) -> str:
    source = f"{panel.original_text}{panel.plot_content}{panel.image_prompt}"
    rules = []
    if any(word in source for word in ("晚上", "夜晚", "夜里", "夜色", "深夜", "凌晨", "十一点", "十二点", "23:", "23：")):
        rules.append("环境时间硬约束：必须是夜晚/深夜低照度，不得出现黄昏、日落、夕阳、橙色天空、白天或傍晚感")
    elif any(word in source for word in ("黄昏", "傍晚", "日落", "夕阳")):
        rules.append("环境时间硬约束：必须是黄昏/傍晚，不得画成深夜或白天")
    if any(word in source for word in ("下雨", "下起了雨", "雨不是很大", "雨夜", "暴雨", "雨幕")):
        rules.append("天气硬约束：必须有雨幕、湿润地面、水面反光和雨夜空气感")
    if any(word in source for word in ("街灯", "路灯", "车尾灯", "霓虹", "广告屏")):
        rules.append("光线硬约束：以街灯、车尾灯、霓虹或屏幕冷光为主，不要用夕阳主光")
    return "。".join(rules) + ("。" if rules else "")


def panel_display_texts_context(panel: PanelUnit) -> str:
    if not panel.display_texts:
        return "无"
    lines = []
    for index, item in enumerate(panel.display_texts, start=1):
        text_type = getattr(item, "text_type", "") or "unknown"
        if text_type == "emotion":
            text_type = "narration"
        lines.append(
            "\n".join(
                [
                    f"{index}. text: {clean_overlay_text(getattr(item, 'text', ''))}",
                    f"   text_type: {text_type}",
                    f"   speaker: {clean_overlay_text(getattr(item, 'speaker', '')) or '无'}",
                    f"   placement_hint: {clean_overlay_text(getattr(item, 'placement_hint', '')) or '无'}",
                ]
            )
        )
    return "\n".join(lines)


def split_panel_prompt_sections(panel: PanelUnit) -> tuple[str, str]:
    prompt = panel.image_prompt or ""
    if PANEL_BACKEND_SNAPSHOT_HEADING in prompt:
        visual_prompt, backend_context = prompt.split(PANEL_BACKEND_SNAPSHOT_HEADING, 1)
        if PANEL_BACKEND_TEXT_HEADING in backend_context:
            backend_context = backend_context.split(PANEL_BACKEND_TEXT_HEADING, 1)[0]
        return visual_prompt.strip(), backend_context.strip()

    legacy_match = re.search(r"\s画面人物要求：(?=[\s\S]*资产引用：)", prompt)
    if legacy_match:
        visual_prompt = prompt[: legacy_match.start()].strip()
        backend_context = prompt[legacy_match.start():].strip()
        legacy_text_plan = re.search(r"文字.{0,4}计划[：:]", backend_context)
        if legacy_text_plan:
            backend_context = backend_context[: legacy_text_plan.start()].strip()
        return visual_prompt, backend_context

    return prompt.strip(), ""


def image_prompt_without_exact_text(panel: PanelUnit) -> str:
    prompt, _backend_context = split_panel_prompt_sections(panel)
    legacy_text_plan = re.search(r"文字.{0,4}计划[：:]", prompt)
    if legacy_text_plan:
        prompt = prompt[: legacy_text_plan.start()]
    legacy_later_text_plan = re.search(r"后期.{0,8}文字.{0,4}计划[：:]", prompt)
    if legacy_later_text_plan:
        prompt = prompt[: legacy_later_text_plan.start()]
    prompt = prompt.replace("无需绘制任何文字", "需要直接绘制指定漫画文字")
    prompt = prompt.replace("不要让图片模型直接画字", "需要让图片模型直接画出指定文字")
    prompt = prompt.replace("不要要求图片模型绘制文字", "需要图片模型绘制指定文字")
    prompt = prompt.replace("底图保持无字", "画面包含指定漫画文字")
    prompt = re.sub(r"(后端|后期)会[^。；]{0,40}(叠加|添加)[^。；]*", "图片模型直接绘制", prompt)
    prompt = prompt.replace("后期会叠加", "图片模型直接绘制")
    prompt = re.sub(r"具体文字由[^。；]{0,20}(叠加|添加)", "具体文字按本提示的文字绘制计划直接绘制", prompt)
    prompt = prompt.replace("构图留出干净区域用于后期旁白框", "为指定漫画文字安排清晰阅读区域")
    prompt = prompt.replace("预留干净区域用于后期旁白框", "为指定漫画文字安排清晰阅读区域")
    prompt = prompt.replace("不要在画面中绘制文字", "只能绘制本格指定漫画文字")
    prompt = prompt.replace("不要绘制文字", "只能绘制本格指定漫画文字")
    prompt = prompt.replace("不要在画面中直接绘制文字", "只能绘制本格指定漫画文字")
    prompt = prompt.replace("为后期气泡/旁白/音效预留干净空白区域", "为指定漫画文字安排清晰阅读区域")
    prompt = prompt.replace("为后期对话气泡和内心独白框预留干净空白区域", "为指定漫画文字安排清晰阅读区域")
    prompt = prompt.replace("为后期旁白框预留干净空白区域", "为指定漫画文字安排清晰阅读区域")
    prompt = prompt.replace("图片模型只需要预留干净空白区域，严禁直接绘制文字、气泡、旁白框、音效字", "图片模型必须直接绘制指定文字、气泡、旁白框或音效字")
    prompt = sanitize_visual_prompt_modesty_conflicts(prompt)
    return sanitize_visual_prompt_people_conflicts(panel, prompt)


def panel_beat_asset_snapshot_context(panel: PanelUnit) -> str:
    _visual_prompt, backend_context = split_panel_prompt_sections(panel)
    return backend_context


def text_between_markers(text: str, start_marker: str, end_markers: tuple[str, ...]) -> str:
    if start_marker not in text:
        return ""
    value = text.split(start_marker, 1)[1]
    end_indexes = [value.find(marker) for marker in end_markers if marker in value]
    if end_indexes:
        value = value[: min(index for index in end_indexes if index >= 0)]
    return value.strip()


def panel_beat_asset_snapshot_variables(panel: PanelUnit) -> tuple[str, str, str]:
    context = panel_beat_asset_snapshot_context(panel)
    if not context:
        return "", "", ""

    if PANEL_BEAT_PEOPLE_HEADING in context:
        people = text_between_markers(
            context,
            PANEL_BEAT_PEOPLE_HEADING,
            (PANEL_BEAT_CHARACTER_ASSETS_HEADING, PANEL_BEAT_LOCATION_HEADING),
        )
        character_assets = text_between_markers(
            context,
            PANEL_BEAT_CHARACTER_ASSETS_HEADING,
            (PANEL_BEAT_LOCATION_HEADING,),
        )
        location = text_between_markers(context, PANEL_BEAT_LOCATION_HEADING, ())
        return people, character_assets, location

    location_start = context.find("地点[")
    location = context[location_start:].strip() if location_start >= 0 else ""
    people_and_assets = context[:location_start].strip() if location_start >= 0 else context.strip()
    asset_marker = "资产引用："
    if asset_marker in people_and_assets:
        people, character_assets = people_and_assets.split(asset_marker, 1)
        character_assets = f"{asset_marker}{character_assets}".strip()
    else:
        people = people_and_assets
        character_assets = ""
    return people.strip(), character_assets.strip(), location.strip()


def panel_character_asset_constraints(panel: PanelUnit) -> str:
    _people, character_assets, _location = panel_beat_asset_snapshot_variables(panel)
    if not character_assets:
        return ""
    compact = re.sub(r"\s+", " ", character_assets).strip()
    compact = re.sub(r"当前状态:", " 当前状态:", compact)
    if len(compact) > 900:
        compact = compact[:900].rstrip() + "..."
    return compact


def panel_skin_tone_constraints(panel: PanelUnit) -> str:
    constraints = panel_character_asset_constraints(panel)
    if not constraints:
        return ""
    skin_words = ("肌肤", "肤色", "皮肤", "雪白", "苍白", "白皙", "牛奶般", "白玉", "瓷白")
    parts: list[str] = []
    for ref in panel.character_refs:
        if not ref.name:
            continue
        pattern = rf"{re.escape(ref.name)}\[[^\]]+\]\s*外观:(.*?)(?:；[^；]*\[[^\]]+\]\s*外观:|$)"
        match = re.search(pattern, constraints)
        source = match.group(1) if match else constraints
        if not any(word in source for word in skin_words):
            continue
        snippets = [
            snippet.strip()
            for snippet in re.split(r"[；。,.，]", source)
            if any(word in snippet for word in skin_words)
        ]
        if snippets:
            parts.append(
                f"{ref.name}：{'；'.join(snippets[:2])}。这是角色固有肤色/肌肤色调，必须按参考图和资产约束保持，不得被环境光、阴影、森林绿调或服装颜色改成偏黄、偏棕、小麦色、古铜色或晒黑质感。"
            )
    return " ".join(parts)


def panel_visible_names(panel: PanelUnit) -> list[str]:
    names = []
    for ref in panel.character_refs:
        if ref.name and ref.name not in names:
            names.append(ref.name)
    for name in panel.characters:
        if name and name not in names:
            names.append(name)
    return names


def sanitize_visual_prompt_people_conflicts(panel: PanelUnit, prompt: str) -> str:
    names = panel_visible_names(panel)
    if not names:
        remove_patterns = [
            r"画面必须出现的人物名单[：:][^。；]*[。；]?",
            r"画面必须出现人物名单[：:][^。；]*[。；]?",
            r"画面必须出现人物[：:][^。；]*[。；]?",
            r"画面人物要求：必须[^。；]*[。；]?",
            r"必须清楚出现[^。；]*[。；]?",
            r"必须同时清楚出现[^。；]*[。；]?",
            r"角色一致性[：:][^。；]*[。；]?",
            r"资产引用：[^。]*。",
        ]
        for pattern in remove_patterns:
            prompt = re.sub(pattern, "", prompt)
        return re.sub(r"\s+", " ", prompt).strip()

    prompt = re.sub(r"画面必须出现的人物名单[：:]无[^。；]*[。；]?", "", prompt)
    prompt = re.sub(r"画面必须出现人物名单[：:]无[^。；]*[。；]?", "", prompt)
    prompt = re.sub(r"无可见人物[，,、；;]?人数0[；，,]?", "", prompt)
    prompt = re.sub(r"无人物[，,、；;]?人数0[；，,]?", "", prompt)
    prompt = re.sub(r"人数0[；，,]?", "", prompt)
    for name in names:
        prompt = re.sub(rf"不要画出{re.escape(name)}[^。；]*[。；]?", "", prompt)
    return re.sub(r"\s+", " ", prompt).strip()


def sanitize_visual_prompt_modesty_conflicts(prompt: str) -> str:
    negative_replacements = {
        "禁止低机位仰拍": "平视安全构图",
        "禁止低角度仰拍": "平视安全构图",
        "禁止仰拍裙底": "平视构图，衣物自然覆盖",
        "禁止裙底暴露": "衣物自然覆盖私密区域",
        "禁止裙底": "衣物自然覆盖私密区域",
        "禁止走光": "衣物完整覆盖私密区域",
        "不得走光": "衣物完整覆盖私密区域",
        "避免裙底暴露": "衣物自然覆盖私密区域",
    }
    for source, target in negative_replacements.items():
        prompt = prompt.replace(source, target)

    replacements = {
        "低机位仰拍": "平视安全构图",
        "低角度仰拍": "平视安全构图",
        "仰拍裙底": "平视构图，衣物自然覆盖",
        "裙底": "衣物自然覆盖私密区域",
        "走光": "衣物完整覆盖私密区域",
        "大腿根部": "下半身衣物自然覆盖",
        "露出大腿根": "下半身衣物自然覆盖",
        "露到大腿根": "下半身衣物自然覆盖",
        "内裤": "不可见的安全内搭",
        "若隐若现": "完全遮挡",
        "湿身透视": "不透明湿雨效果",
        "薄纱透视": "不透明轻薄布料",
        "贴着身体": "非贴身自然垂落",
        "勾勒曲线": "服装自然覆盖",
        "透出轮廓": "不显示身体轮廓",
    }
    for source, target in replacements.items():
        prompt = prompt.replace(source, target)

    risky_patterns = [
        r"从(?:下方|低处|地面)[^。；]{0,32}(?:裙|腿|胯|臀)[^。；]*[。；]?",
        r"(?:镜头|视线|画面)[^。；]{0,24}(?:对准|聚焦|靠近)[^。；]{0,24}(?:胯|臀|大腿根|裙底)[^。；]*[。；]?",
        r"(?:裙摆|衣摆)[^。；]{0,24}(?:掀起|飞起|撩起|卷起)[^。；]*[。；]?",
        r"(?:破损|凌乱|湿透)[^。；]{0,28}(?:露出|显出|透出)[^。；]{0,24}(?:身体|肌肤|胸|臀|胯|大腿根)[^。；]*[。；]?",
    ]
    for pattern in risky_patterns:
        prompt = re.sub(pattern, "平视安全构图，衣物不透明、非贴身，并完整覆盖私密区域。", prompt)

    return re.sub(r"\s+", " ", prompt).strip()


def build_panel_image_prompt(
    settings: Any,
    panel: PanelUnit,
    style: str,
    reference_image_map: str | None = None,
) -> str:
    visual_prompt = image_prompt_without_exact_text(panel)
    environment_lock = environment_visual_lock(panel)
    if reference_image_map is None:
        reference_image_map = panel_reference_image_map(panel_reference_images(panel))
    prompt = panel_image_generation_prompt(
        style=style,
        panel_id=panel.panel_id,
        beat_id=panel.beat_id,
        shot_type=panel.shot_type,
        location=panel.location,
        environment_constraints=environment_lock,
        people_instruction=panel_people_instruction(panel),
        character_asset_constraints=panel_character_asset_constraints(panel),
        skin_tone_constraints=panel_skin_tone_constraints(panel),
        panel_display_texts=panel_display_texts_context(panel),
        reference_image_map=reference_image_map,
        visual_prompt=visual_prompt,
    )
    return prompt


def generate_panel_image(
    settings: Any,
    openai_post_json: Callable[..., dict[str, Any]],
    panel: PanelUnit,
    style: str,
) -> str:
    references = panel_reference_images(panel)
    files, usable_references = panel_reference_upload_files(settings, references)
    image_url: str
    if files:
        prompt = build_panel_image_prompt(
            settings,
            panel,
            style,
            reference_image_map=panel_reference_image_map(usable_references),
        )
        try:
            errors: list[str] = []
            data = {
                "model": settings.image_model,
                "prompt": prompt,
                "size": settings.image_size,
            }
            total_attempts = image_attempt_count(settings)
            for attempt in range(1, total_attempts + 1):
                sequence = image_key_sequence(settings)
                if not sequence:
                    raise RuntimeError("missing image api key")
                for index, provider in sequence:
                    try:
                        response = image_multipart_post_with_key(settings, provider.api_key, provider.base_url, "images/edits", data, files)
                        return extract_image_url(response)
                    except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError) as exc:
                        errors.append(f"{image_attempt_label(index, attempt, total_attempts)} {format_image_error(exc)}")
                sleep_before_next_image_attempt(attempt, total_attempts)
            raise RuntimeError("；".join(errors) or "image edit failed")
        except RuntimeError:
            prompt = build_panel_image_prompt(settings, panel, style, reference_image_map="")
            image_url = generate_image_from_text(settings, openai_post_json, prompt)
    else:
        prompt = build_panel_image_prompt(settings, panel, style, reference_image_map="")
        image_url = generate_image_from_text(settings, openai_post_json, prompt)
    return image_url
