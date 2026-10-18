from __future__ import annotations

import base64
import json
import re
import shutil
from pathlib import Path
from threading import Lock
from urllib.parse import unquote_to_bytes

import httpx

from .schemas import ComicPage, GenerateResponse, PanelUnit, ResultSummary


ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "data" / "results"
RESULT_ASSETS_DIR = ROOT_DIR / "data" / "result_assets"
RESULT_ASSETS_ROUTE = "/api/result-assets"
STORE_LOCK = Lock()
REMOTE_IMAGE_PATTERN = re.compile(r'href="(https?://[^"]+)"')


def safe_request_id(request_id: str) -> str:
    return "".join(character for character in request_id if character.isalnum() or character in {"-", "_"})[:80]


def result_path(request_id: str) -> Path:
    safe_id = safe_request_id(request_id)
    if not safe_id:
        safe_id = "unknown"
    return RESULTS_DIR / f"{safe_id}.json"


def result_assets_path(request_id: str) -> Path:
    safe_id = safe_request_id(request_id)
    if not safe_id:
        safe_id = "unknown"
    return RESULT_ASSETS_DIR / safe_id


def result_summary(result: GenerateResponse) -> ResultSummary:
    generated_count = sum(1 for panel in result.panels if panel.image_status == "generated")
    failed_count = sum(1 for panel in result.panels if panel.image_status == "failed")
    skipped_count = sum(1 for panel in result.panels if panel.image_status == "skipped")
    return ResultSummary(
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


def image_extension(header: str) -> str:
    if "image/jpeg" in header:
        return "jpg"
    if "image/webp" in header:
        return "webp"
    if "image/svg+xml" in header:
        return "svg"
    return "png"


def asset_route(request_id: str, filename: str) -> str:
    return f"{RESULT_ASSETS_ROUTE}/{safe_request_id(request_id)}/{filename}"


def safe_asset_filename_part(value: str) -> str:
    compact = re.sub(r"\s+", "-", value.strip())
    compact = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "", compact)
    return compact.strip("-_")


def semantic_asset_stem(prefix: str, asset_id: str, name: str, variant: str = "") -> str:
    parts = [safe_asset_filename_part(part) for part in (prefix, asset_id, name, variant)]
    return "-".join(part for part in parts if part)


def write_asset_bytes(request_id: str, filename: str, data: bytes) -> str:
    assets_dir = result_assets_path(request_id)
    assets_dir.mkdir(parents=True, exist_ok=True)
    path = assets_dir / filename
    path.write_bytes(data)
    return asset_route(request_id, filename)


def externalize_data_url(value: str, request_id: str, stem: str) -> str:
    if not value.startswith("data:image/") or "," not in value:
        return value

    header, payload = value.split(",", 1)
    extension = image_extension(header)
    try:
        if ";base64" in header:
            data = base64.b64decode(payload)
        else:
            data = unquote_to_bytes(payload)
        return write_asset_bytes(request_id, f"{stem}.{extension}", data)
    except Exception:
        return value


def externalize_remote_image_url(value: str, request_id: str, stem: str) -> str:
    if not value.startswith(("http://", "https://")):
        return value

    try:
        with httpx.Client(trust_env=False, timeout=60, headers={"User-Agent": "curl/8.0"}) as client:
            response = client.get(value)
            response.raise_for_status()
            media_type = response.headers.get("content-type", "image/png").split(";", 1)[0] or "image/png"
            if not media_type.startswith("image/"):
                return value
            extension = image_extension(media_type)
            data = response.content
            if extension == "svg":
                try:
                    svg_text = data.decode("utf-8")
                    data = inline_svg_remote_images(svg_text).encode("utf-8")
                except UnicodeDecodeError:
                    pass
            return write_asset_bytes(request_id, f"{stem}.{extension}", data)
    except (httpx.HTTPStatusError, httpx.RequestError, OSError):
        return value


def externalize_image_value(value: str, request_id: str, stem: str, download_remote: bool) -> str:
    if not value:
        return value
    if value.startswith(RESULT_ASSETS_ROUTE):
        return value
    if value.startswith("data:image/"):
        return externalize_data_url(value, request_id, stem)
    if download_remote:
        return externalize_remote_image_url(value, request_id, stem)
    return value


def remote_image_data_url(url: str) -> str:
    try:
        with httpx.Client(trust_env=False, timeout=30, headers={"User-Agent": "curl/8.0"}) as client:
            response = client.get(url)
            response.raise_for_status()
            media_type = response.headers.get("content-type", "image/png").split(";", 1)[0] or "image/png"
            encoded = base64.b64encode(response.content).decode("ascii")
            return f"data:{media_type};base64,{encoded}"
    except (httpx.HTTPStatusError, httpx.RequestError):
        return url


def inline_svg_remote_images(svg_text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        return f'href="{remote_image_data_url(match.group(1))}"'

    return REMOTE_IMAGE_PATTERN.sub(replace, svg_text)


def repair_encoded_svg_assets(request_id: str) -> None:
    assets_dir = result_assets_path(request_id)
    if not assets_dir.exists():
        return
    for path in assets_dir.glob("*.svg"):
        try:
            raw = path.read_bytes()
            if raw.startswith(b"%3Csvg") or raw.startswith(b"%3csvg"):
                raw = unquote_to_bytes(raw.decode("utf-8"))
            text = raw.decode("utf-8")
            repaired = inline_svg_remote_images(text)
            if repaired != text or raw != path.read_bytes():
                path.write_text(repaired, encoding="utf-8")
        except Exception:
            continue


def externalize_panel_images(panel: PanelUnit, request_id: str, prefix: str, download_remote: bool) -> None:
    panel.image_url = externalize_image_value(panel.image_url, request_id, f"{prefix}-image", download_remote)
    for index, character_ref in enumerate(panel.character_refs, start=1):
        form_asset_id = character_ref.character_id or str(index)
        form_name = character_ref.name
        if character_ref.form_id:
            form_asset_id = f"{form_asset_id}-{character_ref.form_id}"
            form_name = f"{character_ref.name}-{character_ref.form_name or '基础形态'}"
        character_ref.reference_image = externalize_image_value(
            character_ref.reference_image,
            request_id,
            semantic_asset_stem("character", form_asset_id, form_name, "fullbody"),
            download_remote,
        )
    if panel.location_ref:
        panel.location_ref.reference_image = externalize_image_value(
            panel.location_ref.reference_image,
            request_id,
            semantic_asset_stem("location", panel.location_ref.location_id, panel.location_ref.name, "base"),
            download_remote,
        )


def externalize_result_images(result: GenerateResponse, download_remote: bool = True) -> GenerateResponse:
    stored = result.model_copy(deep=True)
    request_id = stored.request_id

    for character in stored.characters:
        for form in character.forms:
            form.reference_image = externalize_image_value(
                form.reference_image,
                request_id,
                semantic_asset_stem("character", f"{character.character_id}-{form.form_id}", f"{character.name}-{form.form_name}", "fullbody"),
                download_remote,
            )
        character.reference_image = externalize_image_value(
            character.reference_image,
            request_id,
            semantic_asset_stem("character", character.character_id, character.name, "fullbody"),
            download_remote,
        )
    for location in stored.locations:
        location.reference_image = externalize_image_value(
            location.reference_image,
            request_id,
            semantic_asset_stem("location", location.location_id, location.name, "base"),
            download_remote,
        )
    for snapshot in stored.beat_asset_snapshots:
        for state in snapshot.character_states:
            state.reference_image = externalize_image_value(
                state.reference_image,
                request_id,
                f"beat-{snapshot.beat_id}-character-{state.character_id}-{state.state_id}",
                download_remote,
            )
        if snapshot.location_state:
            snapshot.location_state.reference_image = externalize_image_value(
                snapshot.location_state.reference_image,
                request_id,
                f"beat-{snapshot.beat_id}-location-{snapshot.location_state.location_id}-{snapshot.location_state.state_id}",
                download_remote,
            )
    for panel in stored.panels:
        externalize_panel_images(panel, request_id, f"panel-{panel.panel_id}", download_remote)
    stored.pages = [
        ComicPage(
            page_id=f"PAGE-{page_index + 1:03d}",
            page_size="1024x1536",
            panels=stored.panels[start : start + 4],
        )
        for page_index, start in enumerate(range(0, len(stored.panels), 4))
    ]
    return stored


def save_result_to_disk(result: GenerateResponse) -> GenerateResponse:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = result_path(result.request_id)
    tmp_path = path.with_suffix(".tmp")
    stored = externalize_result_images(result, download_remote=True)
    payload = stored.model_dump_json()
    with STORE_LOCK:
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(path)
    return stored


def normalize_text_render_mode_payload(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: ("model_direct" if key == "text_render_mode" else normalize_text_render_mode_payload(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [normalize_text_render_mode_payload(item) for item in value]
    return value


def load_result_from_disk(request_id: str) -> GenerateResponse | None:
    path = result_path(request_id)
    if not path.exists():
        return None
    repair_encoded_svg_assets(request_id)
    try:
        raw = path.read_text(encoding="utf-8")
        payload = normalize_text_render_mode_payload(json.loads(raw))
        result = GenerateResponse.model_validate(payload)
    except Exception:
        return None
    stored = externalize_result_images(result, download_remote=False)
    if "data:image/" in raw:
        try:
            path.write_text(stored.model_dump_json(), encoding="utf-8")
        except Exception:
            pass
    return stored


def list_saved_results(limit: int = 30) -> list[ResultSummary]:
    if not RESULTS_DIR.exists():
        return []

    summaries: list[ResultSummary] = []
    paths = sorted(RESULTS_DIR.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in paths:
        try:
            payload = normalize_text_render_mode_payload(json.loads(path.read_text(encoding="utf-8")))
            result = GenerateResponse.model_validate(payload)
        except Exception:
            continue
        summaries.append(result_summary(result))
    return sorted(summaries, key=lambda summary: summary.generated_at, reverse=True)[:limit]


def delete_saved_result(request_id: str) -> bool:
    deleted = False
    path = result_path(request_id)
    assets_path = result_assets_path(request_id)
    with STORE_LOCK:
        if path.exists():
            path.unlink()
            deleted = True
        if assets_path.exists():
            shutil.rmtree(assets_path)
            deleted = True
    return deleted
