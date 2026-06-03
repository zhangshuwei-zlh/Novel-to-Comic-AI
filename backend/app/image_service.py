from __future__ import annotations

import base64
import html
import re
from threading import Lock
from typing import Any, Callable, Literal
from urllib.parse import quote

import httpx

from .schemas import CharacterAsset, LocationAsset, PanelUnit, SceneAssetSnapshot, SceneCharacterState, SceneLocationState


ProgressCallback = Callable[[str, str, str], Any]
IMAGE_KEY_LOCK = Lock()
IMAGE_KEY_CURSOR = 0
SVG_FONT_FAMILY = "PingFang SC, Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif"
SCREEN_SOURCE_WORDS = ("广告屏", "广告牌", "屏幕", "手机", "短信", "消息", "通知", "电量", "系统", "电视", "广播", "招牌", "公告", "弹窗")
PHONE_CONTEXT_WORDS = ("手机", "短信", "消息", "通知", "电量")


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


def image_api_keys(settings: Any) -> list[str]:
    keys = list(getattr(settings, "image_api_keys", ()) or ())
    if not keys and getattr(settings, "api_key", ""):
        keys = [settings.api_key]
    return keys


def image_key_sequence(settings: Any) -> list[tuple[int, str]]:
    global IMAGE_KEY_CURSOR

    keys = image_api_keys(settings)
    if not keys:
        return []
    with IMAGE_KEY_LOCK:
        start = IMAGE_KEY_CURSOR % len(keys)
        IMAGE_KEY_CURSOR = (IMAGE_KEY_CURSOR + 1) % len(keys)
    return [((start + offset) % len(keys), keys[(start + offset) % len(keys)]) for offset in range(len(keys))]


def image_key_label(index: int) -> str:
    return f"image-key-{index + 1}"


def image_base_url(settings: Any) -> str:
    return getattr(settings, "image_base_url", "") or settings.base_url


def image_json_post_with_key(settings: Any, api_key: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(
        trust_env=False,
        timeout=settings.image_timeout,
        headers={"User-Agent": "curl/8.0"},
    ) as client:
        response = client.post(
            f"{image_base_url(settings)}/{path.lstrip('/')}",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        response.raise_for_status()
        return response.json()


def image_multipart_post_with_key(
    settings: Any,
    api_key: str,
    path: str,
    data: dict[str, str],
    files: list[tuple[str, tuple[str, bytes, str]]],
) -> dict[str, Any]:
    with httpx.Client(trust_env=False, timeout=settings.image_timeout, headers={"User-Agent": "curl/8.0"}) as client:
        response = client.post(
            f"{image_base_url(settings)}/{path.lstrip('/')}",
            headers={"Authorization": f"Bearer {api_key}"},
            data=data,
            files=files,
        )
        response.raise_for_status()
        return response.json()


def format_image_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}: {short_text(exc.response.text, 140)}"
    if isinstance(exc, httpx.RequestError):
        return f"network error: {exc}"
    return str(exc)


def generate_image_from_text(settings: Any, openai_post_json: Callable[..., dict[str, Any]], prompt: str) -> str:
    sequence = image_key_sequence(settings)
    if not sequence:
        raise RuntimeError("missing image api key")

    errors: list[str] = []
    payload = {
        "model": settings.image_model,
        "prompt": prompt,
        "size": settings.image_size,
    }
    for index, api_key in sequence:
        try:
            response = image_json_post_with_key(settings, api_key, "images/generations", payload)
            return extract_image_url(response)
        except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError) as exc:
            errors.append(f"{image_key_label(index)} {format_image_error(exc)}")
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


def reference_image_to_file(settings: Any, image: str, filename: str) -> tuple[str, bytes, str]:
    if image.startswith("data:image/"):
        return data_url_to_file(image, filename)
    if image.startswith(("http://", "https://")):
        return remote_url_to_file(settings, image, filename)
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

    sequence = image_key_sequence(settings)
    if not sequence:
        raise RuntimeError("missing image api key")

    errors: list[str] = []
    data = {
        "model": settings.image_model,
        "prompt": prompt,
        "size": settings.image_size,
    }
    for index, api_key in sequence:
        try:
            response = image_multipart_post_with_key(settings, api_key, "images/edits", data, files)
            return extract_image_url(response)
        except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError) as exc:
            errors.append(f"{image_key_label(index)} {format_image_error(exc)}")
    raise RuntimeError("；".join(errors) or "image edit failed")


def character_reference_prompt(character: CharacterAsset, style: str) -> str:
    return (
        f"生成角色定妆参考图，竖向半身像，单人，无对白文字。风格：{style}。"
        f"角色ID：{character.character_id}。姓名：{character.name}。角色类型：{character.role_type}。"
        f"稳定外观：{character.appearance}。基础状态：{character.state}。"
        "重点保持脸型、五官、发型、体型、年龄感清晰稳定，背景简单。"
    )


def location_reference_prompt(location: LocationAsset, style: str) -> str:
    return (
        f"生成漫画地点背景参考图，竖向构图，无人物，无对白文字。风格：{style}。"
        f"地点ID：{location.location_id}。地点：{location.name}。"
        f"视觉锚点：{location.visual_anchor}。可变化因素：{'、'.join(location.mutable_factors)}。"
        "重点保持空间布局、主色调、核心道具和背景结构清晰稳定。"
    )


def character_state_reference_prompt(character: CharacterAsset, state: SceneCharacterState, style: str) -> str:
    props = "、".join(state.props) if state.props else "无明确道具"
    return (
        f"基于角色基础参考生成当前场景状态参考图，竖向半身像，单人，无对白文字、无气泡。风格：{style}。"
        f"角色ID：{character.character_id}。状态ID：{state.state_id}。姓名：{state.name}。"
        f"保持基础脸型、五官、发型识别度和体型一致。当前外观：{state.appearance}。"
        f"服装：{state.clothing}。发型：{state.hair}。道具：{props}。状态说明：{state.state_note}。"
    )


def location_state_reference_prompt(location: LocationAsset, state: SceneLocationState, style: str) -> str:
    return (
        f"基于地点基础参考生成当前场景状态背景图，竖向构图，无人物，无对白文字、无气泡。风格：{style}。"
        f"地点ID：{location.location_id}。状态ID：{state.state_id}。地点：{state.name}。"
        f"保持基础空间布局、主色调、核心道具一致。视觉锚点：{state.visual_anchor}。"
        f"固定布局锚点：{state.layout_anchor or state.visual_anchor}。"
        f"环境锚点：{state.environment_anchor or '沿用当前地点环境'}。"
        f"当前时间：{state.time}。光线：{state.lighting}。天气：{state.weather}。状态说明：{state.state_note}。"
        "必须严格服从时间、天气和光线锚点；如果时间是晚上/夜晚/深夜/凌晨/十一点后，严禁画成黄昏、日落、夕阳、白天或傍晚。"
    )


def generate_reference_image(settings: Any, prompt: str, reference_images: list[str] | None = None) -> str:
    if reference_images:
        try:
            return generate_image_with_references(settings, prompt, reference_images)
        except RuntimeError:
            pass
    return generate_image_from_text(settings, None, prompt)


def apply_reference_images_to_snapshots(
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    snapshots: list[SceneAssetSnapshot],
) -> None:
    character_images = {character.character_id: character.reference_image for character in characters}
    location_images = {location.location_id: location.reference_image for location in locations}
    for snapshot in snapshots:
        for state in snapshot.character_states:
            state.reference_image = character_images.get(state.character_id, "")
            state.reference_status = "generated" if state.reference_image else "skipped"
            state.reference_error = "" if state.reference_image else "未生成角色参考图"
        if snapshot.location_state:
            snapshot.location_state.reference_image = location_images.get(snapshot.location_state.location_id, "")
            snapshot.location_state.reference_status = "generated" if snapshot.location_state.reference_image else "skipped"
            snapshot.location_state.reference_error = "" if snapshot.location_state.reference_image else "未生成地点参考图"


def is_primary_character(character: CharacterAsset) -> bool:
    text = f"{character.role_type}{character.state}".lower()
    primary_words = ("主角", "主要", "男主", "女主", "主线", "核心", "protagonist", "lead", "main")
    if any(word in text for word in primary_words):
        return True
    try:
        return int(character.character_id.lstrip("C")) <= 2
    except ValueError:
        return False


def find_character(characters: list[CharacterAsset], character_id: str) -> CharacterAsset | None:
    return next((character for character in characters if character.character_id == character_id), None)


def find_location(locations: list[LocationAsset], location_id: str) -> LocationAsset | None:
    return next((location for location in locations if location.location_id == location_id), None)


def snapshot_for_panel(snapshots: list[SceneAssetSnapshot], panel: PanelUnit) -> SceneAssetSnapshot | None:
    return next((snapshot for snapshot in snapshots if snapshot.scene_id == panel.scene_id), None)


def find_character_state(snapshot: SceneAssetSnapshot | None, character_id: str, state_id: str) -> SceneCharacterState | None:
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


def find_location_state(snapshot: SceneAssetSnapshot | None, location_id: str, state_id: str) -> SceneLocationState | None:
    if not snapshot or not snapshot.location_state:
        return None
    state = snapshot.location_state
    if state.state_id == state_id or state.location_id == location_id:
        return state
    return None


def existing_character_state_image(snapshots: list[SceneAssetSnapshot], state_id: str) -> str:
    for snapshot in snapshots:
        for state in snapshot.character_states:
            if state.state_id == state_id and state.reference_image:
                return state.reference_image
    return ""


def existing_location_state_image(snapshots: list[SceneAssetSnapshot], state_id: str) -> str:
    for snapshot in snapshots:
        state = snapshot.location_state
        if state and state.state_id == state_id and state.reference_image:
            return state.reference_image
    return ""


def propagate_character_state_image(
    snapshots: list[SceneAssetSnapshot],
    state_id: str,
    image: str,
    status: Literal["pending", "generated", "failed", "skipped"],
    error: str = "",
) -> None:
    for snapshot in snapshots:
        for state in snapshot.character_states:
            if state.state_id == state_id:
                state.reference_image = image
                state.reference_status = status
                state.reference_error = error


def propagate_location_state_image(
    snapshots: list[SceneAssetSnapshot],
    state_id: str,
    image: str,
    status: Literal["pending", "generated", "failed", "skipped"],
    error: str = "",
) -> None:
    for snapshot in snapshots:
        state = snapshot.location_state
        if state and state.state_id == state_id:
            state.reference_image = image
            state.reference_status = status
            state.reference_error = error


def useful_state_value(value: str) -> bool:
    if not value:
        return False
    ignored = ("不明确", "原文未明确", "沿用基础", "待生成")
    return not any(word in value for word in ignored)


def character_state_needs_reference(state: SceneCharacterState) -> bool:
    if state.reference_image:
        return False
    return bool(state.props) or useful_state_value(state.clothing) or useful_state_value(state.hair) or any(
        word in state.state_note for word in ("伤", "道具", "服装", "发型", "身体状态")
    )


def location_state_needs_reference(state: SceneLocationState) -> bool:
    if state.reference_image:
        return False
    return useful_state_value(state.time) or useful_state_value(state.lighting) or useful_state_value(state.weather)


def ensure_panel_reference_images(
    settings: Any,
    openai_post_json: Callable[..., dict[str, Any]],
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    snapshots: list[SceneAssetSnapshot],
    panel: PanelUnit,
    style: str,
    request_id: str,
    set_progress: ProgressCallback,
) -> tuple[Literal["done", "skipped"], str]:
    if not image_api_keys(settings):
        return "skipped", "未配置 API key，跳过当前分镜参考图生成"

    generated = 0
    skipped_non_primary = 0
    failed: list[str] = []
    snapshot = snapshot_for_panel(snapshots, panel)
    for character_ref in panel.character_refs:
        character = find_character(characters, character_ref.character_id)
        if not character:
            continue
        if not is_primary_character(character):
            if character.reference_image:
                character_ref.reference_image = character.reference_image
            state = find_character_state(snapshot, character_ref.character_id, character_ref.state_id)
            if state and state.reference_image:
                character_ref.reference_image = state.reference_image
            character.reference_status = "skipped"
            character.reference_error = "非主要角色，跳过参考图生成"
            skipped_non_primary += 1
            continue

        if not character.reference_image:
            try:
                set_progress(request_id, "asset_reference_images", f"正在为 {panel.panel_id} 生成主要角色基础参考图 {character.character_id}")
                character.reference_image = generate_image_from_text(settings, openai_post_json, character_reference_prompt(character, style))
                character.reference_status = "generated"
                character.reference_error = ""
                generated += 1
            except RuntimeError as exc:
                character.reference_status = "failed"
                character.reference_error = short_text(str(exc), 220)
                failed.append(character.character_id)

        state = find_character_state(snapshot, character_ref.character_id, character_ref.state_id)
        if state:
            reused_state_image = existing_character_state_image(snapshots, state.state_id)
            if reused_state_image:
                state.reference_image = reused_state_image
                state.reference_status = "generated"
                state.reference_error = ""
            elif character_state_needs_reference(state):
                try:
                    set_progress(request_id, "asset_reference_images", f"正在为 {panel.panel_id} 生成角色状态参考图 {state.state_id}")
                    state_image = generate_reference_image(
                        settings,
                        character_state_reference_prompt(character, state, style),
                        [character.reference_image] if character.reference_image else [],
                    )
                    propagate_character_state_image(snapshots, state.state_id, state_image, "generated")
                    generated += 1
                except RuntimeError as exc:
                    error = short_text(str(exc), 220)
                    propagate_character_state_image(snapshots, state.state_id, "", "failed", error)
                    failed.append(state.state_id)
            character_ref.reference_image = state.reference_image or character.reference_image
        else:
            character_ref.reference_image = character.reference_image

    if panel.location_ref:
        location = find_location(locations, panel.location_ref.location_id)
    else:
        location = None
    if location and not location.reference_image:
        try:
            set_progress(request_id, "asset_reference_images", f"正在为 {panel.panel_id} 生成地点参考图 {location.location_id}")
            location.reference_image = generate_image_from_text(settings, openai_post_json, location_reference_prompt(location, style))
            location.reference_status = "generated"
            location.reference_error = ""
            generated += 1
        except RuntimeError as exc:
            location.reference_status = "failed"
            location.reference_error = short_text(str(exc), 220)
            failed.append(location.location_id)
    if location and panel.location_ref:
        state = find_location_state(snapshot, panel.location_ref.location_id, panel.location_ref.state_id)
        if state:
            reused_location_state_image = existing_location_state_image(snapshots, state.state_id)
            if reused_location_state_image:
                state.reference_image = reused_location_state_image
                state.reference_status = "generated"
                state.reference_error = ""
            elif location_state_needs_reference(state):
                try:
                    set_progress(request_id, "asset_reference_images", f"正在为 {panel.panel_id} 生成地点状态参考图 {state.state_id}")
                    state_image = generate_reference_image(
                        settings,
                        location_state_reference_prompt(location, state, style),
                        [location.reference_image] if location.reference_image else [],
                    )
                    propagate_location_state_image(snapshots, state.state_id, state_image, "generated")
                    generated += 1
                except RuntimeError as exc:
                    error = short_text(str(exc), 220)
                    propagate_location_state_image(snapshots, state.state_id, "", "failed", error)
                    failed.append(state.state_id)
            panel.location_ref.reference_image = state.reference_image or location.reference_image
        else:
            panel.location_ref.reference_image = location.reference_image

    if generated:
        suffix_parts = []
        if failed:
            suffix_parts.append(f"失败 {'、'.join(failed)}")
        if skipped_non_primary:
            suffix_parts.append(f"跳过非主要角色 {skipped_non_primary} 个")
        suffix = "，" + "，".join(suffix_parts) if suffix_parts else ""
        return "done", f"{panel.panel_id} 已按需生成 {generated} 张参考图{suffix}"
    if skipped_non_primary:
        return "skipped", f"{panel.panel_id} 跳过非主要角色参考图 {skipped_non_primary} 个"
    if failed:
        return "skipped", f"{panel.panel_id} 参考图生成失败：{'、'.join(failed)}"
    return "skipped", f"{panel.panel_id} 参考图已复用或无须生成"


def panel_reference_images(panel: PanelUnit) -> list[str]:
    images = []
    for character_ref in panel.character_refs:
        if character_ref.reference_image:
            images.append(character_ref.reference_image)
    if panel.location_ref and panel.location_ref.reference_image:
        images.append(panel.location_ref.reference_image)
    return images


def panel_people_instruction(panel: PanelUnit) -> str:
    names = []
    for ref in panel.character_refs:
        if ref.name and ref.name not in names:
            names.append(ref.name)
    for name in panel.characters:
        if name and name not in names:
            names.append(name)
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
    if any(word in source for word in SCREEN_SOURCE_WORDS):
        return "screen"
    if item.text_type == "narration":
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


def text_overlay_plan(panel: PanelUnit, include_text: bool = False) -> str:
    if not panel.display_texts:
        return "本格没有后期文字框，底图保持无字。"
    safe_areas = ("右上角", "左下角", "画面上方或边角")
    parts = []
    for index, item in enumerate(panel.display_texts[:3], start=1):
        label = overlay_label(panel, item)
        if include_text:
            speaker = f"{item.speaker}：" if item.speaker else ""
            text_part = f"「{speaker}{clean_overlay_text(item.text)}」"
        else:
            text_part = "，具体文字由后端叠加"
        parts.append(f"{index}. {label}{text_part}，预留在{safe_areas[(index - 1) % len(safe_areas)]}")
    return "后期文字框计划：" + "；".join(parts) + "。"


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


def panel_text_instruction(panel: PanelUnit) -> str:
    if not panel.display_texts:
        return "底图不要绘制任何文字、对白气泡、旁白框或音效字。"
    return (
        f"底图不要绘制任何文字、对白气泡、旁白框或音效字；后期会叠加 {len(panel.display_texts[:3])} 个漫画文字框。"
        f"{text_overlay_plan(panel, include_text=False)}"
        "构图时给这些位置保留干净空白，不要遮挡人物脸部、手部动作和关键道具。"
    )


def image_prompt_without_exact_text(panel: PanelUnit) -> str:
    prompt = panel.image_prompt
    if "文字叠加计划：" in prompt:
        prompt = prompt.split("文字叠加计划：", 1)[0] + "文字叠加计划：后期会叠加文字框，底图保持无字。"
    for item in panel.display_texts:
        speaker = clean_overlay_text(getattr(item, "speaker", ""))
        text = clean_overlay_text(getattr(item, "text", ""))
        candidates = [text]
        if speaker and text:
            candidates.extend([f"{speaker}：{text}", f"{speaker}:{text}"])
        for candidate in candidates:
            if candidate:
                prompt = prompt.replace(candidate, "后期文字内容")
    prompt = re.sub(r"「[^」]{1,160}」", "后期文字内容", prompt)
    prompt = re.sub(r"【[^】]{1,160}】", "后期文字内容", prompt)
    prompt = re.sub(r"[“\"][^”\"]{1,160}[”\"]", "对白内容", prompt)
    return prompt


def build_panel_image_prompt(settings: Any, panel: PanelUnit, style: str) -> str:
    visual_prompt = image_prompt_without_exact_text(panel)
    environment_lock = environment_visual_lock(panel)
    prompt = (
        f"生成一张单格漫画画面，画幅 3:4，只有一个完整镜头。风格：{style}。"
        "严禁生成漫画页、拼贴页、连续横条、多分镜、多宫格、分隔线、黑色格线或多个重复镜头。"
        f"必须执行景别：{panel.shot_type}。"
        f"{environment_lock}"
        f"{panel_people_instruction(panel)}"
        f"{panel_text_instruction(panel)}"
        f"以下画面提示只用于视觉动作、构图和连续性，具体文字内容已省略，不得绘制成文字：{visual_prompt}。"
        "如果提供了参考图，必须严格参考角色脸型、五官、发型、体型、服装和地点布局。"
        "允许镜头角度、景别、人物站位变化；但必须保持同一地点的核心环境元素、空间关系、时间天气和光线连续。"
        "只生成无字漫画底图，禁止在画面中写入中文、英文、符号文字、水印、签名。"
    )
    if settings.image_prompt_max_chars > 0 and len(prompt) > settings.image_prompt_max_chars:
        prompt = prompt[: settings.image_prompt_max_chars] + "。"
    return prompt


def wrap_text(text: str, max_chars: int = 9, max_lines: int = 4, ellipsis: bool = True) -> list[str]:
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return []
    chunks = [compact[index : index + max_chars] for index in range(0, len(compact), max_chars)]
    if len(chunks) <= max_lines:
        return chunks
    lines = chunks[:max_lines]
    if not ellipsis:
        return lines
    tail = lines[-1]
    lines[-1] = (tail[: max(1, max_chars - 3)] + "...") if len(tail) >= max_chars - 2 else tail + "..."
    return lines


def speech_bubble_svg(item: Any, index: int) -> str:
    positions = [
        (420, 72, 330, 160),
        (34, 780, 330, 150),
        (246, 604, 360, 154),
    ]
    x, y, width, height = positions[index % len(positions)]
    speaker = clean_overlay_text(getattr(item, "speaker", ""))
    text_value = clean_overlay_text(getattr(item, "text", ""))
    text = f"{speaker}：{text_value}" if speaker else text_value
    lines = wrap_text(text, 9, 3)
    if not lines:
        return ""
    line_height = 36
    font_size = 30
    height = max(height, len(lines) * line_height + 66)
    if y + height > 1030:
        y = 1030 - height
    start_y = y + (height - len(lines) * line_height) / 2 + 24
    text_lines = "\n".join(
        f'<text x="{x + width / 2}" y="{start_y + line_index * line_height:.0f}" text-anchor="middle" font-family="{SVG_FONT_FAMILY}" font-size="{font_size}" font-weight="800" fill="#111">{html.escape(line)}</text>'
        for line_index, line in enumerate(lines)
    )
    tail_x = x + width * (0.42 if index == 0 else 0.58)
    tail_y = y + height - 8
    return f"""
<g>
  <ellipse cx="{x + width / 2}" cy="{y + height / 2}" rx="{width / 2}" ry="{height / 2}" fill="#fff" stroke="#1f1f1f" stroke-width="4"/>
  <path d="M {tail_x:.0f} {tail_y:.0f} L {tail_x + 34:.0f} {tail_y + 78:.0f} L {tail_x + 74:.0f} {tail_y + 12:.0f} Z" fill="#fff" stroke="#1f1f1f" stroke-width="4" stroke-linejoin="round"/>
  {text_lines}
</g>"""


def sfx_svg(item: Any, index: int) -> str:
    positions = [(96, 178), (590, 528), (128, 702)]
    x, y = positions[index % len(positions)]
    text = clean_overlay_text(getattr(item, "text", ""))
    return f"""
<text x="{x}" y="{y}" font-family="{SVG_FONT_FAMILY}" font-size="62" font-weight="900" fill="#fff" stroke="#111" stroke-width="5" paint-order="stroke" transform="rotate(-10 {x} {y})">{html.escape(text)}</text>"""


def caption_box_svg(item: Any, index: int) -> str:
    positions = [
        (44, 42, 650, 112),
        (54, 900, 650, 100),
        (128, 54, 650, 112),
    ]
    x, y, width, height = positions[index % len(positions)]
    lines = wrap_text(clean_overlay_text(getattr(item, "text", "")), 16, 3)
    if not lines:
        return ""
    line_height = 34
    font_size = 28
    height = max(height, len(lines) * line_height + 48)
    if y + height > 1030:
        y = 1030 - height
    start_y = y + (height - len(lines) * line_height) / 2 + 22
    text_lines = "\n".join(
        f'<text x="{x + 24}" y="{start_y + line_index * line_height:.0f}" font-family="{SVG_FONT_FAMILY}" font-size="{font_size}" font-weight="800" fill="#111">{html.escape(line)}</text>'
        for line_index, line in enumerate(lines)
    )
    return f"""
<g>
  <rect x="{x}" y="{y}" width="{width}" height="{height}" rx="10" fill="#fff" stroke="#1f1f1f" stroke-width="4"/>
  {text_lines}
</g>"""


def screen_text_svg(panel: PanelUnit, item: Any, index: int) -> str:
    source = overlay_source_text(panel, item)
    phone_like = any(word in source for word in PHONE_CONTEXT_WORDS)
    if phone_like:
        positions = [(54, 772, 520), (54, 96, 520), (54, 618, 520)]
        fill = "#f8fafc"
        stroke = "#1f2937"
        title_fill = "#475569"
        body_fill = "#111827"
    else:
        positions = [(58, 74, 460), (58, 820, 520), (58, 210, 460)]
        fill = "rgba(10, 24, 38, 0.84)"
        stroke = "#8bd7ff"
        title_fill = "#bfe8ff"
        body_fill = "#ffffff"
    x, y, width = positions[index % len(positions)]
    speaker = clean_overlay_text(getattr(item, "speaker", ""))
    text = clean_overlay_text(getattr(item, "text", ""))
    title = speaker or ("手机消息" if phone_like else "屏幕文字")
    text_lines = wrap_text(text, 15 if phone_like else 13, 3)
    title_lines = wrap_text(title, 14, 1)
    line_height = 32
    title_height = 32 if title_lines else 0
    height = max(92, title_height + len(text_lines) * line_height + 38)
    if y + height > 1030:
        y = 1030 - height
    title_svg = ""
    if title_lines:
        title_svg = f'<text x="{x + 24}" y="{y + 36}" font-family="{SVG_FONT_FAMILY}" font-size="23" font-weight="800" fill="{title_fill}">{html.escape(title_lines[0])}</text>'
    body_start = y + 34 + title_height
    body_svg = "\n".join(
        f'<text x="{x + 24}" y="{body_start + line_index * line_height:.0f}" font-family="{SVG_FONT_FAMILY}" font-size="26" font-weight="850" fill="{body_fill}">{html.escape(line)}</text>'
        for line_index, line in enumerate(text_lines)
    )
    return f"""
<g>
  <rect x="{x}" y="{y}" width="{width}" height="{height}" rx="14" fill="{fill}" stroke="{stroke}" stroke-width="4"/>
  {title_svg}
  {body_svg}
</g>"""


def inline_remote_image(settings: Any, image_url: str) -> str:
    if image_url.startswith("data:image/") or not image_url.startswith(("http://", "https://")):
        return image_url
    try:
        with httpx.Client(trust_env=False, timeout=settings.image_timeout, headers={"User-Agent": "curl/8.0"}) as client:
            response = client.get(image_url)
            response.raise_for_status()
            media_type = response.headers.get("content-type", "image/png").split(";", 1)[0] or "image/png"
            encoded = base64.b64encode(response.content).decode("ascii")
            return f"data:{media_type};base64,{encoded}"
    except (httpx.HTTPStatusError, httpx.RequestError):
        return image_url


def compose_panel_with_text(image_url: str, panel: PanelUnit) -> str:
    if not panel.display_texts:
        return image_url

    overlays = []
    for index, item in enumerate(panel.display_texts[:3]):
        kind = overlay_kind(panel, item)
        if kind == "sfx":
            overlays.append(sfx_svg(item, index))
        elif kind == "screen":
            overlays.append(screen_text_svg(panel, item, index))
        elif kind == "caption":
            overlays.append(caption_box_svg(item, index))
        else:
            overlays.append(speech_bubble_svg(item, index))

    overlay_svg = "\n".join(part for part in overlays if part)
    if not overlay_svg:
        return image_url

    safe_image = html.escape(image_url, quote=True)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="810" height="1074" viewBox="0 0 810 1074">
<image href="{safe_image}" x="0" y="0" width="810" height="1074" preserveAspectRatio="xMidYMid slice"/>
{overlay_svg}
</svg>"""
    return "data:image/svg+xml;charset=utf-8," + quote(svg)


def generate_panel_image(
    settings: Any,
    openai_post_json: Callable[..., dict[str, Any]],
    panel: PanelUnit,
    style: str,
) -> str:
    prompt = build_panel_image_prompt(settings, panel, style)
    references = panel_reference_images(panel)
    image_url: str
    if references:
        try:
            image_url = generate_image_with_references(settings, prompt, references)
        except RuntimeError:
            image_url = generate_image_from_text(settings, openai_post_json, prompt)
    else:
        image_url = generate_image_from_text(settings, openai_post_json, prompt)
    if panel.display_texts:
        image_url = inline_remote_image(settings, image_url)
    return compose_panel_with_text(image_url, panel)
