from __future__ import annotations

import base64
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import TypeVar
from urllib.parse import unquote, unquote_to_bytes

import httpx

from .conversation_store import load_conversation_memory, safe_conversation_id, utc_now_iso
from .result_store import RESULT_ASSETS_DIR, RESULT_ASSETS_ROUTE, image_extension, load_result_from_disk, semantic_asset_stem
from .schemas import CharacterAsset, CharacterForm, CharacterVisualVariant, ConversationAssetRegistry, GenerateResponse, LocationAsset


ROOT_DIR = Path(__file__).resolve().parents[2]
CONVERSATION_ASSETS_DIR = ROOT_DIR / "data" / "conversation_assets"
CONVERSATION_ASSET_IMAGES_DIR = ROOT_DIR / "data" / "conversation_asset_images"
CONVERSATION_ASSET_IMAGES_ROUTE = "/api/conversation-asset-images"
CONVERSATION_ASSET_LOCK = Lock()
DEFAULT_FORM_ID = "F001"
DEFAULT_FORM_NAME = "基础形态"
DEFAULT_VARIANT_ID = "V001"
DEFAULT_VARIANT_NAME = "基础视觉版本"
UNKNOWN_VALUES = {"", "unknown", "原文未明确", "未明确", "无明确", "无", "none", "null"}
LOCATION_CORE_SUBJECT_TERMS = (
    "地下拍卖场",
    "温泉池",
    "实验室",
    "控制室",
    "办公室",
    "拍卖场",
    "训练场",
    "观众席",
    "展示台",
    "温泉",
    "水池",
    "池塘",
    "湖泊",
    "河流",
    "海边",
    "森林",
    "雪域",
    "雪山",
    "山谷",
    "峡谷",
    "洞穴",
    "荒原",
    "禁区",
    "基地",
    "领域",
    "世界",
    "城市",
    "街道",
    "广场",
    "庭院",
    "花园",
    "宫殿",
    "城堡",
    "高塔",
    "学校",
    "医院",
    "病房",
    "教室",
    "宿舍",
    "餐厅",
    "厨房",
    "浴室",
    "卧室",
    "房间",
    "大厅",
    "走廊",
    "入口",
    "门口",
    "电梯",
    "楼梯",
    "天台",
    "屋顶",
    "车辆",
    "车厢",
    "公交",
    "地铁",
    "车站",
)
LOCATION_CONTAINER_TERMS = {
    "森林",
    "禁区",
    "基地",
    "领域",
    "世界",
    "城市",
    "街道",
    "广场",
    "庭院",
    "学校",
    "医院",
    "宫殿",
    "城堡",
    "山谷",
    "荒原",
}
LOCATION_SPECIFIC_PLACE_TERMS = {
    "小院",
    "院子",
    "庭院",
    "厨房",
    "树洞",
    "灶台",
    "实验室",
    "控制室",
    "办公室",
    "房间",
    "大厅",
    "走廊",
    "入口",
    "门口",
}
LOCATION_GENERIC_TERMS = {
    "地点",
    "空间",
    "区域",
    "场景",
    "画面",
    "背景",
    "主体",
    "视觉",
    "锚点",
    "布局",
    "主色调",
    "核心",
    "道具",
    "保持",
    "稳定",
    "当前",
    "周围",
    "位于",
    "内部",
    "外部",
    "附近",
    "中心",
    "范围",
    "地方",
    "明确",
    "原文",
    "未明确",
    "环境",
    "继承",
    "时间",
    "天气",
    "光线",
    "镜头",
    "角度",
    "关系",
    "上级",
    "下级",
    "可见",
    "影响",
    "触发",
    "条件",
    "自己",
    "真正",
    "参考",
    "独立",
    "生成",
}
TEMPORARY_VISUAL_WORDS = (
    "染血",
    "血迹",
    "鲜血",
    "沾血",
    "血污",
    "受伤",
    "伤口",
    "疲惫",
    "虚弱",
    "湿透",
    "淋湿",
    "沾灰",
    "灰尘",
    "泥污",
    "污渍",
    "凌乱",
    "破损",
    "撕裂",
    "临时",
)
VISUAL_STABLE_TERMS = (
    "树叶裹衣",
    "树叶",
    "叶片",
    "藤蔓",
    "软藤",
    "野花",
    "短裙",
    "长裙",
    "白裙",
    "浅色",
    "裙子",
    "黑衣",
    "黑色衣装",
    "制服",
    "正装",
    "长袍",
    "衣袍",
    "龙鳞",
    "金色流光",
)
VISUAL_GENERIC_TOKENS = {
    "原文",
    "明确",
    "未明",
    "未明确",
    "服装",
    "衣物",
    "覆盖",
    "覆盖物",
    "发型",
    "发色",
    "鞋履",
    "视觉",
    "版本",
    "基础",
    "当前",
    "状态",
    "沿用",
    "没有",
    "一件",
    "身穿",
    "穿着",
}
HAIR_PART_KEYS = ("头发形态", "发色", "头部装饰")
T = TypeVar("T")


@dataclass
class MatchDecision:
    matched: object | None
    score: int = 0
    evidence: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)

    def trace(self) -> dict[str, object]:
        return {
            "score": self.score,
            "evidence": self.evidence,
            "rejected": self.rejected,
        }


def conversation_asset_registry_path(conversation_id: str) -> Path:
    safe_id = safe_conversation_id(conversation_id)
    if not safe_id:
        safe_id = "unknown"
    return CONVERSATION_ASSETS_DIR / f"{safe_id}.json"


def conversation_asset_images_path(conversation_id: str) -> Path:
    safe_id = safe_conversation_id(conversation_id)
    if not safe_id:
        safe_id = "unknown"
    return CONVERSATION_ASSET_IMAGES_DIR / safe_id


def conversation_asset_image_route(conversation_id: str, filename: str) -> str:
    safe_id = safe_conversation_id(conversation_id) or "unknown"
    return f"{CONVERSATION_ASSET_IMAGES_ROUTE}/{safe_id}/{filename}"


def media_type_extension(media_type: str) -> str:
    if media_type == "image/jpeg":
        return "jpg"
    if media_type == "image/webp":
        return "webp"
    if media_type == "image/svg+xml":
        return "svg"
    return "png"


def write_conversation_asset_bytes(conversation_id: str, filename: str, data: bytes) -> str:
    images_dir = conversation_asset_images_path(conversation_id)
    images_dir.mkdir(parents=True, exist_ok=True)
    path = images_dir / filename
    path.write_bytes(data)
    return conversation_asset_image_route(conversation_id, filename)


def externalize_data_url_to_conversation_asset(value: str, conversation_id: str, stem: str) -> str:
    if not value.startswith("data:image/") or "," not in value:
        return value
    header, payload = value.split(",", 1)
    extension = image_extension(header)
    try:
        if ";base64" in header:
            data = base64.b64decode(payload)
        else:
            data = unquote_to_bytes(payload)
        return write_conversation_asset_bytes(conversation_id, f"{stem}.{extension}", data)
    except Exception:
        return value


def externalize_local_result_asset_to_conversation_asset(value: str, conversation_id: str, stem: str) -> str:
    prefix = f"{RESULT_ASSETS_ROUTE}/"
    if not value.startswith(prefix):
        return value
    relative = unquote(value[len(prefix) :])
    path = (RESULT_ASSETS_DIR / relative).resolve()
    root = RESULT_ASSETS_DIR.resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return value
    extension = path.suffix.lower().lstrip(".") or "png"
    return write_conversation_asset_bytes(conversation_id, f"{stem}.{extension}", path.read_bytes())


def externalize_remote_image_to_conversation_asset(value: str, conversation_id: str, stem: str) -> str:
    if not value.startswith(("http://", "https://")):
        return value
    try:
        with httpx.Client(trust_env=False, timeout=60, headers={"User-Agent": "curl/8.0"}) as client:
            response = client.get(value)
            response.raise_for_status()
            media_type = response.headers.get("content-type", "image/png").split(";", 1)[0] or "image/png"
            if not media_type.startswith("image/"):
                return value
            extension = media_type_extension(media_type)
            return write_conversation_asset_bytes(conversation_id, f"{stem}.{extension}", response.content)
    except (httpx.HTTPStatusError, httpx.RequestError, OSError):
        return value


def externalize_image_to_conversation_asset(value: str, conversation_id: str, stem: str) -> str:
    if not value:
        return value
    if value.startswith(CONVERSATION_ASSET_IMAGES_ROUTE):
        return value
    if value.startswith("data:image/"):
        return externalize_data_url_to_conversation_asset(value, conversation_id, stem)
    if value.startswith(f"{RESULT_ASSETS_ROUTE}/"):
        return externalize_local_result_asset_to_conversation_asset(value, conversation_id, stem)
    if value.startswith(("http://", "https://")):
        return externalize_remote_image_to_conversation_asset(value, conversation_id, stem)
    return value


def externalize_assets_to_conversation_images(
    conversation_id: str,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
) -> None:
    safe_id = safe_conversation_id(conversation_id)
    if not safe_id:
        return
    for character in characters:
        ensure_character_forms(character)
        for form in character.forms:
            form_label = form.form_name or DEFAULT_FORM_NAME
            form_stem = semantic_asset_stem("character", f"{character.character_id}-{form.form_id}", f"{character.name}-{form_label}", "fullbody")
            form.reference_image = externalize_image_to_conversation_asset(form.reference_image, safe_id, form_stem)
            for variant in ensure_form_visual_variants(form):
                variant_stem = semantic_asset_stem(
                    "character",
                    f"{character.character_id}-{form.form_id}-{variant.variant_id}",
                    f"{character.name}-{form_label}-{visual_variant_label(variant.outfit, variant.hairstyle)}",
                    "visual",
                )
                variant.reference_image = externalize_image_to_conversation_asset(variant.reference_image, safe_id, variant_stem)
            if form.visual_variants:
                primary = form.visual_variants[0]
                primary.reference_image = primary.reference_image or form.reference_image
                form.reference_image = form.reference_image or primary.reference_image
        sync_character_primary_form(character)
    for location in locations:
        location_stem = semantic_asset_stem("location", location.location_id, location.name, "base")
        location.reference_image = externalize_image_to_conversation_asset(location.reference_image, safe_id, location_stem)


def clone_model(value: T) -> T:
    model_copy = getattr(value, "model_copy", None)
    if callable(model_copy):
        return model_copy(deep=True)
    return value.copy(deep=True)


def normalized_key(value: str) -> str:
    return re.sub(r"\s+", "", value or "").strip().lower()


def has_value(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() not in UNKNOWN_VALUES


def merge_text(existing: str, incoming: str) -> str:
    return existing if has_value(existing) else incoming


def merge_string_list(existing: list[str], incoming: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in existing + incoming:
        compact = item.strip()
        key = normalized_key(compact)
        if not compact or key in seen:
            continue
        merged.append(compact)
        seen.add(key)
    return merged


def compact_visual_text(value: str) -> str:
    return re.sub(r"[\s；;，,。.!！、：:（）()《》\"'“”\-_/]+", "", value or "").strip().lower()


def compact_texts(*values: str) -> str:
    return compact_visual_text("".join(value or "" for value in values))


def text_token_set(*values: str, min_len: int = 2, max_len: int = 14) -> set[str]:
    tokens: set[str] = set()
    for value in values:
        for part in re.split(r"[\s；;，,。.!！、：:（）()《》\"'“”\-_/]+", value or ""):
            compact = compact_visual_text(part)
            if min_len <= len(compact) <= max_len and compact not in UNKNOWN_VALUES:
                tokens.add(compact)
        compact_value = compact_visual_text(value or "")
        for match in re.findall(r"[\u4e00-\u9fff]{2,}", compact_value):
            for size in (2, 3, 4):
                if len(match) < size:
                    continue
                for index in range(0, len(match) - size + 1):
                    token = match[index : index + size]
                    if token not in UNKNOWN_VALUES:
                        tokens.add(token)
    return tokens


def field_values_conflict(left: str, right: str) -> bool:
    left_compact = compact_visual_text(left)
    right_compact = compact_visual_text(right)
    if not left_compact or not right_compact:
        return False
    if left_compact in UNKNOWN_VALUES or right_compact in UNKNOWN_VALUES:
        return False
    if left_compact == right_compact:
        return False
    min_len = min(len(left_compact), len(right_compact))
    return not (min_len >= 2 and (left_compact in right_compact or right_compact in left_compact))


def gender_category(value: str) -> str:
    compact = compact_visual_text(value)
    if not compact or compact in UNKNOWN_VALUES:
        return ""
    if any(term in compact for term in ("女", "女性", "雌性", "女人", "女子", "少女")):
        return "female"
    if any(term in compact for term in ("男", "男性", "雄性", "男人", "男子", "少年", "青年")):
        return "male"
    return compact


def gender_values_conflict(left: str, right: str) -> bool:
    left_category = gender_category(left)
    right_category = gender_category(right)
    if not left_category or not right_category:
        return False
    if left_category in {"male", "female"} and right_category in {"male", "female"}:
        return left_category != right_category
    return field_values_conflict(left_category, right_category)


def shared_token_score(left_values: list[str], right_values: list[str], label: str, weight: int = 1, limit: int = 5) -> tuple[int, list[str]]:
    left_tokens = text_token_set(*left_values)
    right_tokens = text_token_set(*right_values)
    shared = sorted(left_tokens & right_tokens, key=lambda item: (-len(item), item))
    if not shared:
        return 0, []
    selected = shared[:limit]
    return len(selected) * weight, [f"{label}:{'/'.join(selected)}"]


def visual_text_matches(existing: str, incoming: str) -> bool:
    existing_compact = compact_visual_text(existing)
    incoming_compact = compact_visual_text(incoming)
    if incoming_compact.startswith("沿用") or incoming_compact in {"无变化", "保持不变"}:
        return True
    if not incoming_compact:
        return True
    if not existing_compact:
        return False
    if existing_compact == incoming_compact:
        return True
    min_len = min(len(existing_compact), len(incoming_compact))
    return min_len >= 4 and (existing_compact in incoming_compact or incoming_compact in existing_compact)


def location_primary_text(location: LocationAsset) -> str:
    parts = [
        location.name,
        location.visual_anchor,
        location.source_text,
        *location.stable_elements,
    ]
    return " ".join(part for part in parts if part)


def location_context_text(location: LocationAsset) -> str:
    parts = [location.location_hierarchy]
    return " ".join(part for part in parts if part)


def location_full_text(location: LocationAsset) -> str:
    return f"{location_primary_text(location)} {location_context_text(location)}".strip()


def location_core_terms_from_text(text: str) -> set[str]:
    compact = compact_visual_text(text)
    return {term for term in LOCATION_CORE_SUBJECT_TERMS if term in compact}


def location_name_core_terms(location: LocationAsset) -> set[str]:
    return location_core_terms_from_text(location.name)


def location_primary_core_terms(location: LocationAsset) -> set[str]:
    return location_core_terms_from_text(f"{location.name} {location.visual_anchor}")


def location_all_core_terms(location: LocationAsset) -> set[str]:
    return location_core_terms_from_text(location_full_text(location))


def is_generic_location_term(term: str) -> bool:
    if term in LOCATION_GENERIC_TERMS:
        return True
    return len(term) < 2 or term.isdigit()


def descriptive_location_terms(location: LocationAsset) -> set[str]:
    text = location_primary_text(location)
    terms = location_core_terms_from_text(text)
    for part in re.split(r"[\s；;，,。.!！、：:（）()《》\"'“”\-_/]+", text):
        compact = compact_visual_text(part)
        if 2 <= len(compact) <= 12 and not is_generic_location_term(compact):
            terms.add(compact)
        for match in re.findall(r"[\u4e00-\u9fff]{2,}", compact):
            for size in (2, 3, 4):
                if len(match) < size:
                    continue
                for index in range(0, len(match) - size + 1):
                    gram = match[index : index + size]
                    if not is_generic_location_term(gram):
                        terms.add(gram)
    return terms


def is_distinct_nested_location_name(left: LocationAsset, right: LocationAsset) -> bool:
    left_name = normalized_key(left.name)
    right_name = normalized_key(right.name)
    if not left_name or not right_name:
        return False
    if left_name == right_name:
        return False

    def contained_distinct_place(short_name: str, short_location: LocationAsset, long_name: str, long_location: LocationAsset) -> bool:
        if short_name not in long_name:
            return False
        short_core = location_primary_core_terms(short_location) or location_all_core_terms(short_location)
        long_core = location_primary_core_terms(long_location) or location_all_core_terms(long_location)
        if not short_core:
            return False
        return bool(short_core & LOCATION_CONTAINER_TERMS and (long_core - short_core))

    return contained_distinct_place(left_name, left, right_name, right) or contained_distinct_place(
        right_name,
        right,
        left_name,
        left,
    )


def location_hierarchy_marks_distinct(left: LocationAsset, right: LocationAsset) -> bool:
    left_name = normalized_key(left.name)
    right_name = normalized_key(right.name)
    if not left_name or not right_name or left_name == right_name:
        return False

    same_place_words = ("同一地点", "同一空间", "同一处", "同名地点", "别称", "又称", "也称")
    relation_words = (
        "位于",
        "包含",
        "内部",
        "外部",
        "外围",
        "周边",
        "相邻",
        "同属",
        "上级",
        "下级",
        "核心",
        "区域",
        "范围",
        "内外",
        "前后",
        "上下",
        "过渡",
    )

    def hierarchy_mentions_other(source: LocationAsset, other_name: str) -> bool:
        hierarchy = compact_visual_text(source.location_hierarchy)
        if not hierarchy or other_name not in hierarchy:
            return False
        if any(word in hierarchy for word in same_place_words):
            return False
        return any(word in hierarchy for word in relation_words)

    return hierarchy_mentions_other(left, right_name) or hierarchy_mentions_other(right, left_name)


def location_specific_place_terms(location: LocationAsset) -> set[str]:
    name = normalized_key(location.name)
    return {term for term in LOCATION_SPECIFIC_PLACE_TERMS if term in name}


def location_names_mark_distinct_place_type(left: LocationAsset, right: LocationAsset) -> bool:
    left_name = normalized_key(left.name)
    right_name = normalized_key(right.name)
    if not left_name or not right_name or left_name == right_name:
        return False
    if left_name in right_name or right_name in left_name:
        return False

    left_specific = location_specific_place_terms(left)
    right_specific = location_specific_place_terms(right)
    if left_specific == right_specific:
        return False
    if not left_specific and not right_specific:
        return False
    return bool(location_name_core_terms(left) & location_name_core_terms(right))


def forest_subareas_mark_distinct(left: LocationAsset, right: LocationAsset) -> bool:
    left_text = compact_visual_text(location_primary_text(left))
    right_text = compact_visual_text(location_primary_text(right))
    if "森林" not in left_text or "森林" not in right_text:
        return False

    hot_spring_terms = ("温泉", "硫磺", "泉水", "水汽")
    forest_interior_terms = ("林间", "矮树林", "采集区", "林中", "树林", "果实", "超大号植物")

    left_hot_spring = any(term in left_text for term in hot_spring_terms)
    right_hot_spring = any(term in right_text for term in hot_spring_terms)
    left_forest_interior = any(term in left_text for term in forest_interior_terms)
    right_forest_interior = any(term in right_text for term in forest_interior_terms)

    return (left_hot_spring and right_forest_interior and not right_hot_spring) or (
        right_hot_spring and left_forest_interior and not left_hot_spring
    )


def locations_are_same_place(left: LocationAsset, right: LocationAsset) -> bool:
    left_name = normalized_key(left.name)
    right_name = normalized_key(right.name)
    if not left_name or not right_name:
        return False
    if left_name == right_name:
        return True
    if location_hierarchy_marks_distinct(left, right):
        return False
    if is_distinct_nested_location_name(left, right):
        return False
    if location_names_mark_distinct_place_type(left, right):
        return False
    if forest_subareas_mark_distinct(left, right):
        return False

    left_name_core = location_name_core_terms(left)
    right_name_core = location_name_core_terms(right)
    if left_name_core and right_name_core and not (left_name_core & right_name_core):
        return False

    left_primary_core = location_primary_core_terms(left)
    right_primary_core = location_primary_core_terms(right)
    if left_primary_core and right_primary_core and not (left_primary_core & right_primary_core):
        return False

    left_core = left_primary_core or location_all_core_terms(left)
    right_core = right_primary_core or location_all_core_terms(right)
    if left_core and right_core and not (left_core & right_core):
        return False

    shared_terms = descriptive_location_terms(left) & descriptive_location_terms(right)
    strong_shared = shared_terms & (left_core | right_core | {"硫磺", "水汽", "泉水", "绿意", "古树", "灌木", "浆果"})
    if len(shared_terms) >= 4:
        return True
    if left_core & right_core and len(shared_terms) >= 2:
        return True
    return bool(strong_shared and left_core & right_core)


def short_visual_label(value: str, max_len: int = 16) -> str:
    compact = re.sub(r"\s+", "", value or "").strip()
    return compact[:max_len]


def outfit_core(value: str) -> str:
    parts = re.split(r"[；;，,。.!！、]", value or "")
    for part in parts:
        if not has_value(part):
            continue
        if "鞋履" in part:
            continue
        return compact_visual_text(part)
    return compact_visual_text(value)


def visual_stable_terms(*values: str) -> set[str]:
    compact = compact_visual_text(" ".join(value or "" for value in values))
    return {term for term in VISUAL_STABLE_TERMS if compact_visual_text(term) in compact}


def visual_meaningful_tokens(*values: str) -> set[str]:
    tokens = text_token_set(*values, min_len=2, max_len=8)
    return {token for token in tokens if token not in VISUAL_GENERIC_TOKENS and token not in UNKNOWN_VALUES}


def visual_value_is_inherited(value: str) -> bool:
    compact = compact_visual_text(value)
    return not compact or compact in UNKNOWN_VALUES or compact.startswith("沿用") or compact in {"无变化", "保持不变", "同上一视觉版本"}


def parse_hair_parts(value: str) -> dict[str, str]:
    parts = {key: "" for key in HAIR_PART_KEYS}
    raw = (value or "").strip()
    if not raw:
        return parts
    found_structured = False
    for fragment in re.split(r"[；;\n]+", raw):
        match = re.match(r"\s*(头发形态|发色|头部装饰)\s*[：:]\s*(.*?)\s*$", fragment)
        if not match:
            continue
        parts[match.group(1)] = match.group(2).strip()
        found_structured = True
    if not found_structured:
        parts["头发形态"] = raw
    return parts


def hair_color_category(value: str) -> str:
    compact = compact_visual_text(value)
    if not compact or compact in UNKNOWN_VALUES:
        return ""
    color_terms = (
        ("black", ("黑发", "乌发", "乌黑", "墨发", "黑色")),
        ("white", ("白发", "银发", "雪发", "银白")),
        ("red", ("红发", "赤发", "红色")),
        ("blonde", ("金发", "金色")),
    )
    for name, terms in color_terms:
        if any(term in compact for term in terms):
            return name
    return compact if len(compact) <= 4 else ""


def hair_shape_categories(value: str) -> set[str]:
    compact = compact_visual_text(value)
    categories: set[str] = set()
    if any(term in compact for term in ("短发", "短髮")):
        categories.add("short")
    if any(term in compact for term in ("长发", "長髮", "披肩", "披散", "散落", "垂落")):
        categories.add("long_loose")
    if any(term in compact for term in ("盘发", "发髻", "髻", "挽发")):
        categories.add("updo")
    if any(term in compact for term in ("马尾", "束发", "扎起", "扎成")):
        categories.add("tied")
    return categories


def hair_part_values_conflict(existing: str, incoming: str, part_key: str) -> bool:
    if visual_value_is_inherited(incoming):
        return False
    existing_compact = compact_visual_text(existing)
    incoming_compact = compact_visual_text(incoming)
    if not existing_compact or not incoming_compact:
        return False
    if existing_compact == incoming_compact or existing_compact in incoming_compact or incoming_compact in existing_compact:
        return False
    if part_key == "发色":
        existing_color = hair_color_category(existing)
        incoming_color = hair_color_category(incoming)
        return bool(existing_color and incoming_color and existing_color != incoming_color)
    if part_key == "头发形态":
        existing_shapes = hair_shape_categories(existing)
        incoming_shapes = hair_shape_categories(incoming)
        return bool(existing_shapes and incoming_shapes and not (existing_shapes & incoming_shapes))
    if part_key == "头部装饰":
        existing_none = existing_compact in {"无", "没有", "无头部装饰", "无发饰"}
        incoming_none = incoming_compact in {"无", "没有", "无头部装饰", "无发饰"}
        if existing_none != incoming_none:
            return True
        existing_tokens = visual_meaningful_tokens(existing)
        incoming_tokens = visual_meaningful_tokens(incoming)
        return bool(existing_tokens and incoming_tokens and not (existing_tokens & incoming_tokens))
    return False


def hair_part_match_score(existing: str, incoming: str, part_key: str) -> tuple[bool, bool, int, list[str]]:
    if visual_value_is_inherited(incoming):
        return True, False, 1, [f"hair_{part_key}_inherited"]
    existing_compact = compact_visual_text(existing)
    incoming_compact = compact_visual_text(incoming)
    if not incoming_compact:
        return True, False, 1, [f"hair_{part_key}_unspecified"]
    if not existing_compact:
        return False, False, 0, []
    if existing_compact == incoming_compact:
        return True, False, 5, [f"hair_{part_key}_exact"]
    if existing_compact in incoming_compact or incoming_compact in existing_compact:
        return True, False, 4, [f"hair_{part_key}_contains"]
    if part_key == "发色":
        existing_color = hair_color_category(existing)
        incoming_color = hair_color_category(incoming)
        if existing_color and incoming_color and existing_color == incoming_color:
            return True, False, 4, [f"hair_{part_key}_same_color:{incoming_color}"]
    if part_key == "头发形态":
        existing_shapes = hair_shape_categories(existing)
        incoming_shapes = hair_shape_categories(incoming)
        shared_shapes = sorted(existing_shapes & incoming_shapes)
        if shared_shapes:
            return True, False, 4, [f"hair_{part_key}_same_shape:{'/'.join(shared_shapes)}"]
    conflict = hair_part_values_conflict(existing, incoming, part_key)
    existing_tokens = visual_meaningful_tokens(existing)
    incoming_tokens = visual_meaningful_tokens(incoming)
    shared_tokens = sorted(existing_tokens & incoming_tokens, key=lambda item: (-len(item), item))
    if shared_tokens and not conflict:
        return True, False, min(4, len(shared_tokens) * 2), [f"hair_{part_key}_shared:{'/'.join(shared_tokens[:4])}"]
    return False, conflict, 0, []


def hair_components_match_score(existing: str, incoming: str) -> tuple[bool, bool, int, list[str]]:
    existing_parts = parse_hair_parts(existing)
    incoming_parts = parse_hair_parts(incoming)
    score = 0
    evidence: list[str] = []
    any_explicit_change = False
    for key in HAIR_PART_KEYS:
        incoming_value = incoming_parts.get(key, "")
        if incoming_value and not visual_value_is_inherited(incoming_value):
            any_explicit_change = True
        matched, conflict, part_score, part_evidence = hair_part_match_score(
            existing_parts.get(key, ""),
            incoming_value,
            key,
        )
        score += part_score
        evidence.extend(part_evidence)
        if conflict:
            return False, True, score, evidence + [f"hair_{key}_conflict"]
        if any_explicit_change and not matched:
            return False, False, score, evidence
    return True, False, score, evidence


def shoe_state(value: str) -> str:
    compact = compact_visual_text(value)
    if not compact:
        return ""
    if any(term in compact for term in ("未穿鞋", "没穿鞋", "不穿鞋", "赤脚", "光脚", "脚掌裸露")):
        return "barefoot"
    if any(term in compact for term in ("穿鞋", "鞋子", "靴子", "鞋履穿鞋", "穿靴", "穿履")):
        return "shoes"
    return ""


def outfit_categories(value: str) -> set[str]:
    compact = compact_visual_text(value)
    categories: set[str] = set()
    if any(term in compact for term in ("树叶裹衣", "树叶", "叶片", "藤蔓", "软藤")):
        categories.add("leaf_wear")
    if any(term in compact for term in ("长裙", "白裙", "浅色长裙", "裙子", "连衣裙")):
        categories.add("skirt")
    if any(term in compact for term in ("黑衣", "黑色衣装", "黑袍", "长袍", "衣袍")):
        categories.add("dark_robe")
    if any(term in compact for term in ("制服", "实验服", "校服", "正装", "西装")):
        categories.add("uniform")
    if any(term in compact for term in ("铠甲", "盔甲", "披甲")):
        categories.add("armor")
    if any(term in compact for term in ("龙形本体", "龙鳞", "无衣物", "无额外衣物")):
        categories.add("dragon_body")
    return categories


def outfit_values_conflict(existing: str, incoming: str) -> bool:
    existing_shoes = shoe_state(existing)
    incoming_shoes = shoe_state(incoming)
    if existing_shoes and incoming_shoes and existing_shoes != incoming_shoes:
        return True
    existing_compact = compact_visual_text(existing)
    incoming_compact = compact_visual_text(incoming)
    if ("长裙" in existing_compact and "短裙" in incoming_compact) or ("短裙" in existing_compact and "长裙" in incoming_compact):
        return True
    existing_categories = outfit_categories(existing)
    incoming_categories = outfit_categories(incoming)
    if not existing_categories or not incoming_categories or existing_categories & incoming_categories:
        return False
    exclusive_groups = (
        {"leaf_wear", "skirt", "dark_robe", "uniform", "armor"},
        {"dragon_body"},
    )
    for group in exclusive_groups:
        if existing_categories & group and incoming_categories & group:
            return True
    return False


def hair_values_conflict(existing: str, incoming: str) -> bool:
    existing_compact = compact_visual_text(existing)
    incoming_compact = compact_visual_text(incoming)
    if not existing_compact or not incoming_compact:
        return False
    color_terms = (
        ("black", ("黑发", "乌发", "乌黑", "墨发", "黑色长发")),
        ("white", ("白发", "银发", "雪发")),
        ("red", ("红发", "赤发")),
        ("blonde", ("金发", "金色头发")),
    )
    existing_colors = {name for name, terms in color_terms if any(term in existing_compact for term in terms)}
    incoming_colors = {name for name, terms in color_terms if any(term in incoming_compact for term in terms)}
    if existing_colors and incoming_colors and not (existing_colors & incoming_colors):
        return True
    if ("长发" in existing_compact and "短发" in incoming_compact) or ("短发" in existing_compact and "长发" in incoming_compact):
        return True
    return False


def visual_field_match_score(existing: str, incoming: str, field: str) -> tuple[bool, bool, int, list[str]]:
    evidence: list[str] = []
    existing_compact = compact_visual_text(existing)
    incoming_compact = compact_visual_text(incoming)
    if visual_value_is_inherited(incoming):
        return True, False, 1, [f"{field}_inherited"]
    if not incoming_compact:
        return True, False, 1, [f"{field}_unspecified"]
    if not existing_compact:
        return False, False, 0, []
    if field == "hairstyle":
        matched, conflict, score, evidence = hair_components_match_score(existing, incoming)
        if matched or conflict:
            return matched, conflict, score, evidence
    if existing_compact == incoming_compact:
        return True, False, 8, [f"{field}_exact"]
    min_len = min(len(existing_compact), len(incoming_compact))
    if min_len >= 4 and (existing_compact in incoming_compact or incoming_compact in existing_compact):
        return True, False, 7, [f"{field}_contains"]

    conflict = outfit_values_conflict(existing, incoming) if field == "outfit" else hair_values_conflict(existing, incoming)
    existing_stable = visual_stable_terms(existing) if field == "outfit" else set()
    incoming_stable = visual_stable_terms(incoming) if field == "outfit" else set()
    shared_stable = sorted(existing_stable & incoming_stable)
    if shared_stable and not conflict:
        score = min(6, len(shared_stable) * 3)
        return True, False, score, [f"{field}_stable_terms:{'/'.join(shared_stable[:4])}"]

    existing_tokens = visual_meaningful_tokens(existing)
    incoming_tokens = visual_meaningful_tokens(incoming)
    shared_tokens = sorted(existing_tokens & incoming_tokens, key=lambda item: (-len(item), item))
    if shared_tokens and not conflict:
        min_shared = 1 if field == "hairstyle" else 2
        if len(shared_tokens) >= min_shared:
            score = min(5, len(shared_tokens) * 2)
            return True, False, score, [f"{field}_shared_text:{'/'.join(shared_tokens[:5])}"]

    return False, conflict, 0, []


def form_match_category(form: CharacterForm) -> str:
    form_type = normalized_key(form.form_type)
    text = compact_texts(
        form.form_name,
        form.form_type,
        form.gender,
        form.age_appearance,
        form.facial_features,
        form.body_type,
        form.height,
        form.source_text,
    )
    if form_type == "human_like" or any(term in text for term in ("人形", "人类", "男人", "男子", "青年", "少女", "女性", "五官", "眉目", "身形", "体型", "身高")):
        return "human_like"
    if any(term in text for term in ("龙形", "龙身", "黑龙", "龙鳞", "龙爪", "龙尾", "龙翼", "龙瞳", "暗金色瞳孔")):
        return "dragon"
    if form_type == "non_human_creature":
        return "non_human_creature"
    return normalized_key(form.form_name)


def form_stable_signature(form: CharacterForm) -> str:
    return compact_texts(
        form.form_name,
        form.form_type,
        form.gender,
        form.age_appearance,
        form.facial_features,
        form.body_type,
        form.height,
    )


def form_identity_key(form: CharacterForm) -> tuple[str, str]:
    return (form_match_category(form), normalized_key(form.form_name))


def form_categories_compatible(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True
    return {left, right} <= {"dragon", "non_human_creature"}


def stable_form_fields_conflict(existing: CharacterForm, incoming: CharacterForm) -> bool:
    existing_category = form_match_category(existing)
    incoming_category = form_match_category(incoming)
    if existing_category and incoming_category and not form_categories_compatible(existing_category, incoming_category):
        return True
    if gender_values_conflict(existing.gender, incoming.gender):
        return True
    return False


def forms_are_semantic_match(existing: CharacterForm, incoming: CharacterForm) -> bool:
    existing_category = form_match_category(existing)
    incoming_category = form_match_category(incoming)
    if not existing_category or not incoming_category:
        return False
    if not form_categories_compatible(existing_category, incoming_category):
        return False
    if stable_form_fields_conflict(existing, incoming):
        return False
    if existing_category in {"human_like", "dragon", "non_human_creature"} and incoming_category in {"human_like", "dragon", "non_human_creature"}:
        return True
    existing_signature = form_stable_signature(existing)
    incoming_signature = form_stable_signature(incoming)
    if not existing_signature or not incoming_signature:
        return True
    return existing_signature == incoming_signature


def visual_variant_label(outfit: str, hairstyle: str) -> str:
    outfit_label = short_visual_label(re.sub(r"鞋履[：:].*$", "", outfit or ""))
    hair_label = short_visual_label(hairstyle or "")
    label = "".join(part for part in [outfit_label, hair_label] if part)
    return label or DEFAULT_VARIANT_NAME


def generated_reference_available(variant: CharacterVisualVariant) -> bool:
    return bool(variant.reference_image and variant.reference_status == "generated")


def visual_variant_from_form(form: CharacterForm, variant_id: str = DEFAULT_VARIANT_ID) -> CharacterVisualVariant:
    return CharacterVisualVariant(
        variant_id=variant_id,
        outfit=form.clothing,
        hairstyle=form.hair,
        source_text=form.source_text,
        temporary=False,
        based_on_variant_id="",
        reference_image=form.reference_image,
        reference_prompt=form.reference_prompt,
        reference_status=form.reference_status,
        reference_error=form.reference_error,
    )


def ensure_form_visual_variants(form: CharacterForm) -> list[CharacterVisualVariant]:
    if not form.visual_variants:
        form.visual_variants = [visual_variant_from_form(form)]
    for index, variant in enumerate(form.visual_variants, start=1):
        if not variant.variant_id:
            variant.variant_id = f"V{index:03d}"
        if index == 1:
            variant.outfit = variant.outfit or form.clothing
            variant.hairstyle = variant.hairstyle or form.hair
            variant.source_text = variant.source_text or form.source_text
            variant.reference_image = variant.reference_image or form.reference_image
            variant.reference_prompt = variant.reference_prompt or form.reference_prompt
            variant.reference_error = variant.reference_error or form.reference_error
            form.reference_image = form.reference_image or variant.reference_image
            form.reference_prompt = form.reference_prompt or variant.reference_prompt
            form.reference_error = form.reference_error or variant.reference_error
            if form.reference_image or form.reference_status == "generated":
                variant.reference_status = form.reference_status
            elif variant.reference_image or variant.reference_status == "generated":
                form.reference_status = variant.reference_status
    return form.visual_variants


def next_variant_id(form: CharacterForm) -> str:
    ensure_form_visual_variants(form)
    max_index = 0
    for variant in form.visual_variants:
        match = re.fullmatch(r"V(\d+)", variant.variant_id or "")
        if match:
            max_index = max(max_index, int(match.group(1)))
    return f"V{max_index + 1:03d}"


def incoming_visual_variant_inputs(incoming: CharacterForm) -> list[CharacterVisualVariant]:
    variants: list[CharacterVisualVariant] = []
    for raw_variant in incoming.visual_variants or []:
        if not has_value(raw_variant.outfit) and not has_value(raw_variant.hairstyle) and not has_value(raw_variant.source_text):
            continue
        variants.append(raw_variant)
    if variants:
        return variants
    if has_value(incoming.clothing) or has_value(incoming.hair):
        return [
            CharacterVisualVariant(
                outfit=incoming.clothing,
                hairstyle=incoming.hair,
                source_text=incoming.source_text,
                temporary=False,
            )
        ]
    return []


def visual_variant_matches_input(variant: CharacterVisualVariant, incoming_variant: CharacterVisualVariant) -> bool:
    return visual_variant_match_decision(variant, incoming_variant).matched is not None


def visual_input_has_stable_change(form: CharacterForm, incoming: CharacterForm) -> bool:
    incoming_variants = incoming_visual_variant_inputs(incoming)
    if not incoming_variants:
        return False
    for incoming_variant in incoming_variants:
        if not any(visual_variant_matches_input(variant, incoming_variant) for variant in ensure_form_visual_variants(form)):
            return True
    return False


def visual_variant_match_decision(existing: CharacterVisualVariant, incoming: CharacterVisualVariant) -> MatchDecision:
    evidence: list[str] = []
    rejected: list[str] = []
    score = 0
    outfit_matches, outfit_conflict, outfit_score, outfit_evidence = visual_field_match_score(
        existing.outfit,
        incoming.outfit,
        "outfit",
    )
    hair_matches, hair_conflict, hair_score, hair_evidence = visual_field_match_score(
        existing.hairstyle,
        incoming.hairstyle,
        "hairstyle",
    )
    score += outfit_score + hair_score
    evidence.extend(outfit_evidence)
    evidence.extend(hair_evidence)
    shared_stable_terms = sorted(
        visual_stable_terms(existing.outfit, existing.hairstyle)
        & visual_stable_terms(incoming.outfit, incoming.hairstyle)
    )
    if shared_stable_terms:
        score += min(8, len(shared_stable_terms) * 3)
        evidence.append(f"visual_stable_terms:{'/'.join(shared_stable_terms[:5])}")
    if not outfit_matches and outfit_conflict:
        rejected.append("outfit_conflict")
    if not hair_matches and hair_conflict:
        rejected.append("hairstyle_conflict")
    shared_score, shared_evidence = shared_token_score(
        [existing.source_text, existing.outfit, existing.hairstyle],
        [incoming.source_text, incoming.outfit, incoming.hairstyle],
        "visual_shared_text",
    )
    score += min(shared_score, 3)
    evidence.extend(shared_evidence)
    if "outfit_conflict" in rejected or "hairstyle_conflict" in rejected:
        return MatchDecision(None, score, evidence, rejected)
    if score >= 5 or (outfit_matches and hair_matches):
        return MatchDecision(existing, score, evidence, rejected)
    return MatchDecision(None, score, evidence, rejected or ["visual_score_below_threshold"])


def visual_variants_match(existing: CharacterVisualVariant, incoming: CharacterVisualVariant) -> bool:
    return visual_variant_match_decision(existing, incoming).matched is not None


def find_matching_visual_variant(form: CharacterForm, incoming: CharacterForm) -> CharacterVisualVariant | None:
    decision = find_matching_visual_variant_decision(form, incoming)
    return decision.matched if isinstance(decision.matched, CharacterVisualVariant) else None


def find_matching_visual_variant_decision(form: CharacterForm, incoming: CharacterForm) -> MatchDecision:
    variants = ensure_form_visual_variants(form)
    incoming_variants = incoming_visual_variant_inputs(incoming)
    if not incoming_variants:
        primary = variants[0] if variants else None
        return MatchDecision(primary, 1 if primary else 0, ["default_visual_variant"] if primary else [])
    best = MatchDecision(None, 0, [], [])
    for incoming_variant in incoming_variants:
        for variant in variants:
            decision = visual_variant_match_decision(variant, incoming_variant)
            if decision.score > best.score:
                best = decision
    return best


def is_temporary_visual_state(existing_form: CharacterForm, incoming_variant: CharacterVisualVariant) -> bool:
    combined = "；".join(part for part in [incoming_variant.outfit, incoming_variant.hairstyle, incoming_variant.source_text] if part)
    if not any(word in combined for word in TEMPORARY_VISUAL_WORDS):
        return False
    incoming_outfit_core = outfit_core(incoming_variant.outfit)
    if not incoming_outfit_core:
        return True
    for variant in ensure_form_visual_variants(existing_form):
        existing_core = outfit_core(variant.outfit)
        if existing_core and existing_core in incoming_outfit_core and existing_core != incoming_outfit_core:
            return True
    existing_form_core = outfit_core(existing_form.clothing)
    return bool(existing_form_core and existing_form_core in incoming_outfit_core and existing_form_core != incoming_outfit_core)


def add_visual_variant(form: CharacterForm, incoming: CharacterForm, based_on: CharacterVisualVariant | None) -> CharacterVisualVariant:
    variant = CharacterVisualVariant(
        variant_id=next_variant_id(form),
        outfit=incoming.clothing,
        hairstyle=incoming.hair,
        source_text=incoming.source_text,
        temporary=False,
        based_on_variant_id=based_on.variant_id if based_on else "",
        reference_status="pending",
    )
    form.visual_variants.append(variant)
    return variant


def visual_variant_trace(
    action: str,
    variant: CharacterVisualVariant | None,
    incoming: CharacterForm | CharacterVisualVariant,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    incoming_outfit = incoming.outfit if isinstance(incoming, CharacterVisualVariant) else incoming.clothing
    incoming_hairstyle = incoming.hairstyle if isinstance(incoming, CharacterVisualVariant) else incoming.hair
    incoming_source_text = incoming.source_text if isinstance(incoming, CharacterVisualVariant) else incoming.source_text
    payload: dict[str, object] = {
        "action": action,
        "variant_id": variant.variant_id if variant else "",
        "outfit": variant.outfit if variant else incoming_outfit,
        "hairstyle": variant.hairstyle if variant else incoming_hairstyle,
        "source_text": variant.source_text if variant else incoming_source_text,
        "temporary": variant.temporary if variant else True,
    }
    if variant and variant.based_on_variant_id:
        payload["based_on_variant_id"] = variant.based_on_variant_id
    if variant:
        payload["has_reference_image"] = bool(variant.reference_image)
    if extra:
        payload.update(extra)
    return payload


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


def sync_character_primary_form(character: CharacterAsset) -> None:
    if not character.forms:
        return
    primary = character.forms[0]
    character.reference_image = primary.reference_image
    character.reference_prompt = primary.reference_prompt
    character.reference_status = primary.reference_status
    character.reference_error = primary.reference_error


def ensure_character_forms(character: CharacterAsset) -> list[CharacterForm]:
    if not character.forms:
        character.forms = [make_default_character_form(character)]
    for index, form in enumerate(character.forms, start=1):
        if not form.form_id:
            form.form_id = f"F{index:03d}"
        if not form.form_name:
            form.form_name = DEFAULT_FORM_NAME if index == 1 else f"形态{index}"
        if not character.needs_reference_image:
            reason = character.reference_reason or "非主要角色无需生成定妆参考图"
            form.reference_status = "skipped"
            form.reference_error = form.reference_error or reason
        ensure_form_visual_variants(form)
        if not character.needs_reference_image:
            for variant in form.visual_variants:
                variant.reference_status = "skipped"
                variant.reference_error = variant.reference_error or form.reference_error
    sync_character_primary_form(character)
    return character.forms


def reference_rank(status: str, image: str) -> int:
    if image or status == "generated":
        return 3
    if status == "failed":
        return 2
    if status == "pending":
        return 1
    return 0


def merge_reference_fields(existing: CharacterForm, incoming: CharacterForm) -> None:
    if reference_rank(incoming.reference_status, incoming.reference_image) >= reference_rank(
        existing.reference_status,
        existing.reference_image,
    ):
        existing.reference_image = incoming.reference_image or existing.reference_image
        existing.reference_prompt = incoming.reference_prompt or existing.reference_prompt
        existing.reference_status = incoming.reference_status or existing.reference_status
        existing.reference_error = incoming.reference_error if incoming.reference_status == "failed" else existing.reference_error
        if incoming.reference_image or incoming.reference_status == "generated":
            existing.reference_error = ""
    else:
        existing.reference_prompt = existing.reference_prompt or incoming.reference_prompt
    ensure_form_visual_variants(existing)


def merge_variant_reference_fields(existing: CharacterVisualVariant, incoming: CharacterVisualVariant) -> None:
    if reference_rank(incoming.reference_status, incoming.reference_image) >= reference_rank(
        existing.reference_status,
        existing.reference_image,
    ):
        existing.reference_image = incoming.reference_image or existing.reference_image
        existing.reference_prompt = incoming.reference_prompt or existing.reference_prompt
        existing.reference_status = incoming.reference_status or existing.reference_status
        existing.reference_error = incoming.reference_error if incoming.reference_status == "failed" else existing.reference_error
        if incoming.reference_image or incoming.reference_status == "generated":
            existing.reference_error = ""
    else:
        existing.reference_prompt = existing.reference_prompt or incoming.reference_prompt


def merge_incoming_visual_variant_references(existing: CharacterForm, incoming: CharacterForm) -> None:
    existing_variants = ensure_form_visual_variants(existing)
    incoming_variants = incoming_visual_variant_inputs(incoming)
    if not incoming_variants:
        return
    for incoming_variant in incoming_variants:
        matched = next(
            (variant for variant in existing_variants if visual_variants_match(variant, incoming_variant)),
            None,
        )
        if matched:
            merge_variant_reference_fields(matched, incoming_variant)
            continue
        new_variant = clone_model(incoming_variant)
        existing_ids = {variant.variant_id for variant in ensure_form_visual_variants(existing)}
        if not new_variant.variant_id or new_variant.variant_id in existing_ids:
            new_variant.variant_id = next_variant_id(existing)
        existing.visual_variants.append(new_variant)


def merge_character_top_level(existing: CharacterAsset, incoming: CharacterAsset) -> None:
    existing.aliases = merge_string_list(existing.aliases, incoming.aliases + ([incoming.name] if incoming.name != existing.name else []))
    existing.role_type = merge_text(existing.role_type, incoming.role_type)
    existing.reference_reason = merge_text(existing.reference_reason, incoming.reference_reason)
    existing.gender = merge_text(existing.gender, incoming.gender)
    existing.hair = merge_text(existing.hair, incoming.hair)
    existing.facial_features = merge_text(existing.facial_features, incoming.facial_features)
    existing.body_type = merge_text(existing.body_type, incoming.body_type)
    existing.height = merge_text(existing.height, incoming.height)
    existing.clothing = merge_text(existing.clothing, incoming.clothing)
    existing.appearance = merge_text(existing.appearance, incoming.appearance)
    existing.needs_reference_image = existing.needs_reference_image or incoming.needs_reference_image
    if incoming.reference_status == "failed" and existing.reference_status not in {"generated", "failed"}:
        existing.reference_status = "failed"
        existing.reference_error = incoming.reference_error


def next_form_id(character: CharacterAsset) -> str:
    max_index = 0
    for form in character.forms:
        match = re.fullmatch(r"F(\d+)", form.form_id or "")
        if match:
            max_index = max(max_index, int(match.group(1)))
    return f"F{max_index + 1:03d}"


def form_match_decision(existing: CharacterForm, incoming: CharacterForm) -> MatchDecision:
    evidence: list[str] = []
    rejected: list[str] = []
    score = 0
    existing_name = normalized_key(existing.form_name)
    incoming_name = normalized_key(incoming.form_name)
    if existing_name and incoming_name and existing_name == incoming_name:
        score += 12
        evidence.append("form_name_exact")
    existing_category = form_match_category(existing)
    incoming_category = form_match_category(incoming)
    if existing_category and incoming_category and existing_category == incoming_category:
        score += 6
        evidence.append(f"form_category:{incoming_category}")
    elif form_categories_compatible(existing_category, incoming_category):
        score += 4
        evidence.append(f"form_category_compatible:{existing_category}~{incoming_category}")
    elif existing_category and incoming_category:
        rejected.append(f"form_category_conflict:{existing_category}!={incoming_category}")
    if stable_form_fields_conflict(existing, incoming):
        rejected.append("stable_form_fields_conflict")

    hard_fields = {"form_type", "gender"}
    field_pairs = (
        ("form_type", 3),
        ("gender", 2),
        ("age_appearance", 2),
        ("facial_features", 3),
        ("body_type", 3),
        ("height", 2),
    )
    for field, weight in field_pairs:
        existing_value = getattr(existing, field, "")
        incoming_value = getattr(incoming, field, "")
        if has_value(existing_value) and has_value(incoming_value):
            conflict = gender_values_conflict(existing_value, incoming_value) if field == "gender" else field_values_conflict(existing_value, incoming_value)
            if field == "form_type" and conflict and form_categories_compatible(existing_category, incoming_category):
                conflict = False
                evidence.append(f"form_type_compatible:{existing_value}~{incoming_value}")
            if not conflict:
                score += weight
                evidence.append(f"{field}_match")
            elif field in hard_fields:
                rejected.append(f"{field}_conflict")
            else:
                evidence.append(f"{field}_different_detail_ignored")

    shared_score, shared_evidence = shared_token_score(
        [
            existing.form_name,
            existing.form_type,
            existing.facial_features,
            existing.body_type,
            existing.height,
            existing.source_text,
        ],
        [
            incoming.form_name,
            incoming.form_type,
            incoming.facial_features,
            incoming.body_type,
            incoming.height,
            incoming.source_text,
        ],
        "form_shared_text",
    )
    score += min(shared_score, 5)
    evidence.extend(shared_evidence)

    if rejected:
        return MatchDecision(None, score, evidence, rejected)
    if (
        existing_category in {"human_like", "dragon", "non_human_creature"}
        and incoming_category in {"human_like", "dragon", "non_human_creature"}
        and form_categories_compatible(existing_category, incoming_category)
    ):
        category_evidence = "same_stable_form_category" if existing_category == incoming_category else "compatible_stable_form_category"
        return MatchDecision(existing, max(score, 10), evidence + [category_evidence], rejected)
    if score >= 10 or (existing_name and incoming_name and existing_name == incoming_name):
        return MatchDecision(existing, score, evidence, rejected)
    if forms_are_semantic_match(existing, incoming):
        return MatchDecision(existing, score or 6, evidence + ["semantic_form_match"], rejected)
    return MatchDecision(None, score, evidence, ["form_score_below_threshold"])


def find_matching_form(character: CharacterAsset, incoming: CharacterForm) -> CharacterForm | None:
    decision = find_matching_form_decision(character, incoming)
    return decision.matched if isinstance(decision.matched, CharacterForm) else None


def find_matching_form_decision(character: CharacterAsset, incoming: CharacterForm) -> MatchDecision:
    incoming_key = form_identity_key(incoming)
    for form in character.forms:
        if form_identity_key(form) == incoming_key and incoming_key[0]:
            return MatchDecision(form, 100, ["form_identity_exact"], [])
    best = MatchDecision(None, 0, [], [])
    ambiguous = False
    for form in character.forms:
        decision = form_match_decision(form, incoming)
        if decision.matched and decision.score == best.score:
            ambiguous = True
        if decision.score > best.score:
            best = decision
            ambiguous = False
    if best.matched and not ambiguous:
        return best
    if ambiguous:
        return MatchDecision(None, best.score, best.evidence, best.rejected + ["ambiguous_form_match"])
    return best


def merge_duplicate_forms(forms: list[CharacterForm]) -> list[CharacterForm]:
    merged: list[CharacterForm] = []
    seen: dict[tuple[str, str], CharacterForm] = {}
    for form in forms:
        key = form_identity_key(form)
        existing = seen.get(key)
        if existing is None or not key[0] or not key[1]:
            merged.append(form)
            if key[0] and key[1]:
                seen[key] = form
            continue
        merge_form(existing, form)
    return merged


def merge_visual_variants(existing: CharacterForm, incoming: CharacterForm) -> list[dict[str, object]]:
    ensure_form_visual_variants(existing)
    incoming_variants = incoming_visual_variant_inputs(incoming)
    if not incoming_variants:
        primary = existing.visual_variants[0] if existing.visual_variants else None
        return [visual_variant_trace("reused_default_visual_variant", primary, incoming)] if primary else []

    traces: list[dict[str, object]] = []
    based_on = existing.visual_variants[0] if existing.visual_variants else None
    for incoming_variant in incoming_variants:
        decisions = [visual_variant_match_decision(variant, incoming_variant) for variant in existing.visual_variants]
        decision = max(decisions, key=lambda item: item.score, default=MatchDecision(None))
        matched = decision.matched if isinstance(decision.matched, CharacterVisualVariant) else None
        if matched:
            merge_variant_reference_fields(matched, incoming_variant)
            action = "reused_visual_variant" if generated_reference_available(matched) else "matched_visual_variant_missing_reference"
            traces.append(
                visual_variant_trace(
                    action,
                    matched,
                    incoming_variant,
                    {
                        "match": decision.trace(),
                        "needs_reference_image_generation": not generated_reference_available(matched),
                    },
                )
            )
            continue
        if is_temporary_visual_state(existing, incoming_variant):
            traces.append(
                visual_variant_trace(
                    "temporary_visual_state",
                    None,
                    incoming_variant,
                    {
                        "based_on_variant_id": based_on.variant_id if based_on else "",
                        "match": decision.trace(),
                        "needs_reference_image_generation": False,
                    },
                )
            )
            continue
        new_variant = CharacterVisualVariant(
            variant_id=next_variant_id(existing),
            outfit=incoming_variant.outfit,
            hairstyle=incoming_variant.hairstyle,
            source_text=incoming_variant.source_text or incoming.source_text,
            temporary=incoming_variant.temporary,
            based_on_variant_id=based_on.variant_id if based_on else "",
            reference_status="pending",
        )
        existing.visual_variants.append(new_variant)
        traces.append(
            visual_variant_trace(
                "new_visual_variant",
                new_variant,
                incoming_variant,
                {
                    "match": decision.trace(),
                    "needs_reference_image_generation": True,
                },
            )
        )
    return traces


def merge_form(existing: CharacterForm, incoming: CharacterForm) -> list[dict[str, object]]:
    visual_variant_changes = merge_visual_variants(existing, incoming)
    existing.form_name = merge_text(existing.form_name, incoming.form_name)
    existing.form_type = merge_text(existing.form_type, incoming.form_type)
    existing.gender = merge_text(existing.gender, incoming.gender)
    existing.age_appearance = merge_text(existing.age_appearance, incoming.age_appearance)
    existing.hair = merge_text(existing.hair, incoming.hair)
    existing.facial_features = merge_text(existing.facial_features, incoming.facial_features)
    existing.body_type = merge_text(existing.body_type, incoming.body_type)
    existing.height = merge_text(existing.height, incoming.height)
    existing.clothing = merge_text(existing.clothing, incoming.clothing)
    existing.source_text = merge_text(existing.source_text, incoming.source_text)
    merge_reference_fields(existing, incoming)
    merge_incoming_visual_variant_references(existing, incoming)
    ensure_form_visual_variants(existing)
    return visual_variant_changes


def merge_character(existing: CharacterAsset, incoming: CharacterAsset) -> list[dict[str, object]]:
    ensure_character_forms(existing)
    ensure_character_forms(incoming)
    merge_character_top_level(existing, incoming)
    form_changes: list[dict[str, object]] = []
    for incoming_form in incoming.forms:
        form_decision = find_matching_form_decision(existing, incoming_form)
        matched = form_decision.matched if isinstance(form_decision.matched, CharacterForm) else None
        if matched:
            visual_variant_changes = merge_form(matched, incoming_form)
            form_changes.append(
                {
                    "input_form_id": incoming_form.form_id,
                    "input_form_name": incoming_form.form_name,
                    "action": "matched_existing_form",
                    "matched_form_id": matched.form_id,
                    "matched_form_name": matched.form_name,
                    "final_form_id": matched.form_id,
                    "final_form_name": matched.form_name,
                    "match": form_decision.trace(),
                    "visual_variants": visual_variant_changes,
                }
            )
            continue
        new_form = clone_model(incoming_form)
        new_form.form_id = next_form_id(existing)
        ensure_form_visual_variants(new_form)
        existing.forms.append(new_form)
        form_changes.append(
            {
                "input_form_id": incoming_form.form_id,
                "input_form_name": incoming_form.form_name,
                "action": "new_form",
                "final_form_id": new_form.form_id,
                "final_form_name": new_form.form_name,
                "match": form_decision.trace(),
                "visual_variants": [
                    visual_variant_trace(
                        "new_visual_variant",
                        variant,
                        new_form,
                        {"needs_reference_image_generation": reference_generation_needed(variant)},
                    )
                    for variant in new_form.visual_variants
                ],
            }
        )
    sync_character_primary_form(existing)
    return form_changes


def normalize_character_forms(character: CharacterAsset) -> None:
    ensure_character_forms(character)
    normalized: list[CharacterForm] = []
    for raw_form in character.forms:
        incoming_form = clone_model(raw_form)
        ensure_form_visual_variants(incoming_form)
        matched = None
        for existing_form in normalized:
            decision = form_match_decision(existing_form, incoming_form)
            if decision.matched:
                matched = existing_form
                break
        if matched:
            merge_form(matched, incoming_form)
            continue
        normalized.append(incoming_form)
    character.forms = merge_duplicate_forms(normalized)
    for index, form in enumerate(character.forms, start=1):
        if not form.form_id:
            form.form_id = f"F{index:03d}"
        ensure_form_visual_variants(form)
    sync_character_primary_form(character)


def character_match_keys(character: CharacterAsset) -> set[str]:
    return {key for key in [normalized_key(character.name), *(normalized_key(alias) for alias in character.aliases)] if key}


def character_form_categories(character: CharacterAsset) -> set[str]:
    ensure_character_forms(character)
    return {category for category in (form_match_category(form) for form in character.forms) if category}


def character_identity_texts(character: CharacterAsset) -> list[str]:
    ensure_character_forms(character)
    values = [
        character.name,
        *character.aliases,
        character.role_type,
        character.gender,
        character.hair,
        character.facial_features,
        character.body_type,
        character.height,
        character.appearance,
    ]
    for form in character.forms:
        values.extend(
            [
                form.form_name,
                form.form_type,
                form.gender,
                form.age_appearance,
                form.facial_features,
                form.body_type,
                form.height,
                form.source_text,
            ]
        )
        for variant in ensure_form_visual_variants(form):
            values.extend([variant.outfit, variant.hairstyle, variant.source_text])
    return values


GENERIC_CHARACTER_IDENTITY_TERMS = {
    "human",
    "like",
    "人形",
    "人类",
    "人物",
    "角色",
    "主要角色",
    "配角",
    "年轻",
    "年轻女",
    "轻女子",
    "年轻女子",
    "少女",
    "女子",
    "女人",
    "女性",
    "男人",
    "男子",
    "男性",
    "青年",
    "少年",
    "白裙",
    "长裙",
    "裙子",
    "穿鞋",
    "未穿鞋",
    "鞋履",
}


def distinctive_character_identity_texts(character: CharacterAsset) -> list[str]:
    ensure_character_forms(character)
    values = [
        character.hair,
        character.facial_features,
        character.body_type,
        character.height,
        character.appearance,
    ]
    for form in character.forms:
        values.extend([form.hair, form.facial_features, form.body_type, form.height, form.source_text])
    return values


def shared_distinctive_identity_terms(left: CharacterAsset, right: CharacterAsset) -> list[str]:
    left_tokens = text_token_set(*distinctive_character_identity_texts(left))
    right_tokens = text_token_set(*distinctive_character_identity_texts(right))
    shared = left_tokens & right_tokens
    filtered = [
        term
        for term in shared
        if term not in GENERIC_CHARACTER_IDENTITY_TERMS
        and len(term) >= 3
        and not any(generic in term for generic in ("年轻女子", "主要角色"))
    ]
    return sorted(filtered, key=lambda item: (-len(item), item))


def character_match_decision(existing: CharacterAsset, incoming: CharacterAsset) -> MatchDecision:
    ensure_character_forms(existing)
    ensure_character_forms(incoming)
    evidence: list[str] = []
    rejected: list[str] = []
    score = 0
    existing_keys = character_match_keys(existing)
    incoming_keys = character_match_keys(incoming)
    shared_names = sorted(existing_keys & incoming_keys)
    name_related = bool(shared_names)
    if shared_names:
        score += 30
        evidence.append(f"name_or_alias:{'/'.join(shared_names)}")
    else:
        for incoming_key in incoming_keys:
            for existing_key in existing_keys:
                if min(len(incoming_key), len(existing_key)) >= 2 and (
                    incoming_key in existing_key or existing_key in incoming_key
                ):
                    score += 12
                    evidence.append(f"name_contains:{incoming_key}<->{existing_key}")
                    name_related = True
                    break

    if not name_related:
        return MatchDecision(None, score, evidence, ["character_name_or_alias_mismatch"])

    if has_value(existing.gender) and has_value(incoming.gender):
        if gender_values_conflict(existing.gender, incoming.gender):
            if shared_names:
                evidence.append("gender_conflict_ignored_for_same_name")
            else:
                rejected.append("gender_conflict")
        else:
            score += 3
            evidence.append("gender_match")

    existing_categories = character_form_categories(existing)
    incoming_categories = character_form_categories(incoming)
    shared_categories = sorted(existing_categories & incoming_categories)
    if shared_categories:
        score += min(10, len(shared_categories) * 5)
        evidence.append(f"shared_form_category:{'/'.join(shared_categories)}")
    elif existing_categories and incoming_categories and not shared_names:
        rejected.append(
            "form_category_disjoint:"
            + "/".join(sorted(existing_categories))
            + "!="
            + "/".join(sorted(incoming_categories))
        )

    best_form_score = 0
    best_form_evidence: list[str] = []
    for incoming_form in incoming.forms:
        decision = find_matching_form_decision(existing, incoming_form)
        if decision.matched and decision.score > best_form_score:
            best_form_score = decision.score
            best_form_evidence = decision.evidence
    if best_form_score:
        score += min(best_form_score, 12)
        evidence.append(f"best_form_score:{best_form_score}")
        evidence.extend(best_form_evidence[:3])

    shared_score, shared_evidence = shared_token_score(
        character_identity_texts(existing),
        character_identity_texts(incoming),
        "character_shared_text",
        weight=1,
        limit=8,
    )
    score += min(shared_score, 8)
    evidence.extend(shared_evidence)

    distinctive_terms = shared_distinctive_identity_terms(existing, incoming)
    if distinctive_terms:
        score += min(10, len(distinctive_terms) * 2)
        evidence.append(f"distinctive_identity:{'/'.join(distinctive_terms[:5])}")

    if shared_names:
        return MatchDecision(existing, max(score, 30), evidence + ["stable_name_identity"], rejected)
    if rejected:
        return MatchDecision(None, score, evidence, rejected)
    if name_related and score >= 18 and (shared_categories or best_form_score >= 8):
        return MatchDecision(existing, score, evidence + ["name_related_existing_character"], rejected)
    if score >= 28 and shared_categories and best_form_score >= 10 and len(distinctive_terms) >= 3:
        return MatchDecision(existing, score, evidence, rejected)
    if score >= 22 and shared_categories and len(distinctive_terms) >= 3:
        return MatchDecision(existing, score, evidence + ["probable_existing_character"], rejected)
    return MatchDecision(None, score, evidence, ["character_score_below_threshold"])


def find_matching_character(registry: ConversationAssetRegistry, incoming: CharacterAsset) -> CharacterAsset | None:
    decision = find_matching_character_decision(registry, incoming)
    return decision.matched if isinstance(decision.matched, CharacterAsset) else None


def find_matching_character_decision(registry: ConversationAssetRegistry, incoming: CharacterAsset) -> MatchDecision:
    best = MatchDecision(None, 0, [], [])
    ambiguous = False
    for existing in registry.characters:
        decision = character_match_decision(existing, incoming)
        if decision.matched and decision.score == best.score:
            ambiguous = True
        if decision.score > best.score:
            best = decision
            ambiguous = False
    if best.matched and not ambiguous:
        return best
    if ambiguous:
        return MatchDecision(None, best.score, best.evidence, best.rejected + ["ambiguous_character_match"])
    return best


def reference_generation_needed(variant: CharacterVisualVariant | None) -> bool:
    if not variant:
        return True
    return not generated_reference_available(variant)


def assign_new_character_id(registry: ConversationAssetRegistry, character: CharacterAsset) -> None:
    character.character_id = f"C{registry.next_character_index:03d}"
    registry.next_character_index += 1
    ensure_character_forms(character)
    for index, form in enumerate(character.forms, start=1):
        form.form_id = f"F{index:03d}"
    sync_character_primary_form(character)


def merge_location(existing: LocationAsset, incoming: LocationAsset) -> None:
    existing.visual_anchor = merge_text(existing.visual_anchor, incoming.visual_anchor)
    existing.stable_elements = merge_string_list(existing.stable_elements, incoming.stable_elements)
    existing.source_text = merge_text(existing.source_text, incoming.source_text)
    existing.location_hierarchy = merge_text(existing.location_hierarchy, incoming.location_hierarchy)
    incoming_rank = reference_rank(incoming.reference_status, incoming.reference_image)
    existing_rank = reference_rank(existing.reference_status, existing.reference_image)
    if incoming_rank > existing_rank or (incoming_rank == existing_rank and not existing.reference_image and incoming.reference_image):
        existing.reference_image = incoming.reference_image or existing.reference_image
        existing.reference_prompt = incoming.reference_prompt or existing.reference_prompt
        existing.reference_status = incoming.reference_status or existing.reference_status
        existing.reference_error = incoming.reference_error if incoming.reference_status == "failed" else existing.reference_error
        if incoming.reference_image or incoming.reference_status == "generated":
            existing.reference_error = ""
    else:
        existing.reference_prompt = existing.reference_prompt or incoming.reference_prompt


def find_matching_location_in_locations(locations: list[LocationAsset], incoming: LocationAsset) -> LocationAsset | None:
    incoming_name = normalized_key(incoming.name)
    if not incoming_name:
        return None
    for existing in locations:
        if incoming_name == normalized_key(existing.name) and locations_are_same_place(existing, incoming):
            return existing
    for existing in locations:
        if incoming_name != normalized_key(existing.name) and locations_are_same_place(existing, incoming):
            return existing
    return None


def find_matching_location(registry: ConversationAssetRegistry, incoming: LocationAsset) -> LocationAsset | None:
    return find_matching_location_in_locations(registry.locations, incoming)


def assign_new_location_id(registry: ConversationAssetRegistry, location: LocationAsset) -> None:
    location.location_id = f"L{registry.next_location_index:03d}"
    registry.next_location_index += 1


def normalize_registry_locations(registry: ConversationAssetRegistry) -> None:
    normalized: list[LocationAsset] = []
    for location in registry.locations:
        incoming = clone_model(location)
        matched = find_matching_location_in_locations(normalized, incoming)
        if matched:
            merge_location(matched, incoming)
            continue
        normalized.append(incoming)
    registry.locations = normalized


def normalize_registry_counters(registry: ConversationAssetRegistry) -> None:
    normalize_registry_locations(registry)
    max_character = 0
    for character in registry.characters:
        normalize_character_forms(character)
        match = re.fullmatch(r"C(\d+)", character.character_id or "")
        if match:
            max_character = max(max_character, int(match.group(1)))
    registry.next_character_index = max(registry.next_character_index, max_character + 1)

    max_location = 0
    for location in registry.locations:
        match = re.fullmatch(r"L(\d+)", location.location_id or "")
        if match:
            max_location = max(max_location, int(match.group(1)))
    registry.next_location_index = max(registry.next_location_index, max_location + 1)


def load_conversation_asset_registry(conversation_id: str) -> ConversationAssetRegistry:
    safe_id = safe_conversation_id(conversation_id)
    now = utc_now_iso()
    if not safe_id:
        safe_id = "unknown"
    path = conversation_asset_registry_path(safe_id)
    if path.exists():
        try:
            registry = ConversationAssetRegistry.model_validate(json.loads(path.read_text(encoding="utf-8")))
            normalize_registry_counters(registry)
            return registry
        except Exception:
            pass
    return ConversationAssetRegistry(conversation_id=safe_id, created_at=now, updated_at=now)


def save_conversation_asset_registry(registry: ConversationAssetRegistry) -> ConversationAssetRegistry:
    normalize_registry_counters(registry)
    externalize_assets_to_conversation_images(registry.conversation_id, registry.characters, registry.locations)
    registry.updated_at = utc_now_iso()
    CONVERSATION_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    path = conversation_asset_registry_path(registry.conversation_id)
    path.write_text(registry.model_dump_json(indent=2), encoding="utf-8")
    return registry


def delete_conversation_asset_registry(conversation_id: str) -> bool:
    safe_id = safe_conversation_id(conversation_id)
    if not safe_id:
        return False

    deleted = False
    with CONVERSATION_ASSET_LOCK:
        registry_path = conversation_asset_registry_path(safe_id)
        images_path = conversation_asset_images_path(safe_id)
        if registry_path.exists():
            registry_path.unlink()
            deleted = True
        if images_path.exists():
            shutil.rmtree(images_path)
            deleted = True
    return deleted


def mark_generated_reference_images(characters: list[CharacterAsset], locations: list[LocationAsset]) -> None:
    for character in characters:
        if character.reference_image:
            character.reference_status = "generated"
            character.reference_error = ""
        for form in character.forms:
            if form.reference_image:
                form.reference_status = "generated"
                form.reference_error = ""
            for variant in form.visual_variants:
                if variant.reference_image:
                    variant.reference_status = "generated"
                    variant.reference_error = ""
    for location in locations:
        if location.reference_image:
            location.reference_status = "generated"
            location.reference_error = ""


def rebuild_conversation_asset_registry(conversation_id: str) -> ConversationAssetRegistry | None:
    safe_id = safe_conversation_id(conversation_id)
    if not safe_id:
        return None

    now = utc_now_iso()
    created_at = now
    existing_path = conversation_asset_registry_path(safe_id)
    if existing_path.exists():
        try:
            existing = ConversationAssetRegistry.model_validate(json.loads(existing_path.read_text(encoding="utf-8")))
            created_at = existing.created_at or now
        except Exception:
            pass

    empty_registry = ConversationAssetRegistry(
        conversation_id=safe_id,
        created_at=created_at,
        updated_at=now,
    )
    save_conversation_asset_registry(empty_registry)

    memory = load_conversation_memory(safe_id)
    result_ids = memory.result_ids if memory else []
    results = []
    for request_id in result_ids:
        result = load_result_from_disk(request_id)
        if not result:
            continue
        if safe_conversation_id(result.conversation_id or "") != safe_id:
            continue
        results.append(result)
    results.sort(
        key=lambda result: (
            getattr(result, "segment_index", 0) or 0,
            getattr(result, "generated_at", ""),
            getattr(result, "request_id", ""),
        )
    )

    registry = empty_registry
    for result in results:
        characters = [clone_model(character) for character in result.characters]
        locations = [clone_model(location) for location in result.locations]
        mark_generated_reference_images(characters, locations)
        merge_assets_into_conversation_registry(safe_id, characters, locations)
        registry = load_conversation_asset_registry(safe_id)
    return registry


def merge_assets_into_conversation_registry(
    conversation_id: str,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    prefer_existing_ids: bool = False,
) -> tuple[list[CharacterAsset], list[LocationAsset]]:
    merged_characters, merged_locations, _trace = merge_assets_into_conversation_registry_with_trace(
        conversation_id,
        characters,
        locations,
        prefer_existing_ids=prefer_existing_ids,
    )
    return merged_characters, merged_locations


def indexed_decisions(decisions: dict[str, object] | None, key: str, index_key: str) -> dict[int, dict[str, object]]:
    raw_items = (decisions or {}).get(key, []) if isinstance(decisions, dict) else []
    if not isinstance(raw_items, list):
        return {}
    indexed: dict[int, dict[str, object]] = {}
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_index = item.get(index_key)
        if isinstance(raw_index, int):
            indexed[raw_index] = item
            continue
        if isinstance(raw_index, str) and raw_index.isdigit():
            indexed[int(raw_index)] = item
    return indexed


def decision_action(decision: dict[str, object] | None) -> str:
    action = decision.get("action") if isinstance(decision, dict) else ""
    return action if isinstance(action, str) else ""


def decision_target(decision: dict[str, object] | None, key: str) -> str:
    value = decision.get(key) if isinstance(decision, dict) else ""
    return value.strip() if isinstance(value, str) else ""


def find_character_by_id(registry: ConversationAssetRegistry, character_id: str) -> CharacterAsset | None:
    if not character_id:
        return None
    return next((character for character in registry.characters if character.character_id == character_id), None)


def find_form_by_id(character: CharacterAsset | None, form_id: str) -> CharacterForm | None:
    if not character or not form_id:
        return None
    ensure_character_forms(character)
    return next((form for form in character.forms if form.form_id == form_id), None)


def find_variant_by_id(form: CharacterForm | None, variant_id: str) -> CharacterVisualVariant | None:
    if not form or not variant_id:
        return None
    return next((variant for variant in ensure_form_visual_variants(form) if variant.variant_id == variant_id), None)


def find_location_by_id(registry: ConversationAssetRegistry, location_id: str) -> LocationAsset | None:
    if not location_id:
        return None
    return next((location for location in registry.locations if location.location_id == location_id), None)


def merge_visual_variants_with_decisions(
    existing: CharacterForm,
    incoming: CharacterForm,
    variant_decisions: dict[int, dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    ensure_form_visual_variants(existing)
    incoming_variants = incoming_visual_variant_inputs(incoming)
    if not incoming_variants:
        primary = existing.visual_variants[0] if existing.visual_variants else None
        return [visual_variant_trace("reused_default_visual_variant", primary, incoming)] if primary else []

    if not variant_decisions:
        return merge_visual_variants(existing, incoming)

    traces: list[dict[str, object]] = []
    based_on = existing.visual_variants[0] if existing.visual_variants else None
    for variant_index, incoming_variant in enumerate(incoming_variants):
        override = variant_decisions.get(variant_index, {})
        action = decision_action(override)
        if action == "match_existing":
            target_variant = find_variant_by_id(existing, decision_target(override, "target_variant_id"))
            if target_variant:
                merge_variant_reference_fields(target_variant, incoming_variant)
                traces.append(
                    visual_variant_trace(
                        "manual_matched_visual_variant",
                        target_variant,
                        incoming_variant,
                        {
                            "match": {"score": 100, "evidence": ["manual_override"], "rejected": []},
                            "needs_reference_image_generation": not generated_reference_available(target_variant),
                        },
                    )
                )
                continue
        if action == "new":
            new_variant = CharacterVisualVariant(
                variant_id=next_variant_id(existing),
                outfit=incoming_variant.outfit,
                hairstyle=incoming_variant.hairstyle,
                source_text=incoming_variant.source_text or incoming.source_text,
                temporary=incoming_variant.temporary,
                based_on_variant_id=based_on.variant_id if based_on else "",
                reference_status="pending",
            )
            existing.visual_variants.append(new_variant)
            traces.append(
                visual_variant_trace(
                    "manual_new_visual_variant",
                    new_variant,
                    incoming_variant,
                    {
                        "match": {"score": 100, "evidence": ["manual_override"], "rejected": []},
                        "needs_reference_image_generation": True,
                    },
                )
            )
            continue

        auto_input = CharacterForm(
            form_id=incoming.form_id,
            form_name=incoming.form_name,
            form_type=incoming.form_type,
            clothing=incoming_variant.outfit,
            hair=incoming_variant.hairstyle,
            source_text=incoming_variant.source_text or incoming.source_text,
        )
        traces.extend(merge_visual_variants(existing, auto_input))
    return traces


def merge_form_with_decisions(
    existing: CharacterForm,
    incoming: CharacterForm,
    variant_decisions: dict[int, dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    if not variant_decisions:
        return merge_form(existing, incoming)
    visual_variant_changes = merge_visual_variants_with_decisions(existing, incoming, variant_decisions)
    existing.form_name = merge_text(existing.form_name, incoming.form_name)
    existing.form_type = merge_text(existing.form_type, incoming.form_type)
    existing.gender = merge_text(existing.gender, incoming.gender)
    existing.age_appearance = merge_text(existing.age_appearance, incoming.age_appearance)
    existing.hair = merge_text(existing.hair, incoming.hair)
    existing.facial_features = merge_text(existing.facial_features, incoming.facial_features)
    existing.body_type = merge_text(existing.body_type, incoming.body_type)
    existing.height = merge_text(existing.height, incoming.height)
    existing.clothing = merge_text(existing.clothing, incoming.clothing)
    existing.source_text = merge_text(existing.source_text, incoming.source_text)
    merge_reference_fields(existing, incoming)
    ensure_form_visual_variants(existing)
    return visual_variant_changes


def merge_assets_into_conversation_registry_with_trace(
    conversation_id: str,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    decisions: dict[str, object] | None = None,
    dry_run: bool = False,
    prefer_existing_ids: bool = False,
) -> tuple[list[CharacterAsset], list[LocationAsset], dict[str, object]]:
    safe_id = safe_conversation_id(conversation_id)
    if not safe_id:
        return characters, locations, {
            "conversation_id": conversation_id,
            "skipped": True,
            "reason": "conversation_id 为空，跳过对话级资产库合并",
            "registry_path": "",
            "stored_registry_before": None,
            "input_assets": {
                "characters": [character.model_dump() for character in characters],
                "locations": [location.model_dump() for location in locations],
            },
            "write_input": {
                "characters": [character.model_dump() for character in characters],
                "locations": [location.model_dump() for location in locations],
                "merge_rules": [],
            },
            "stored_registry_after": None,
            "passed_downstream": {
                "characters": [character.model_dump() for character in characters],
                "locations": [location.model_dump() for location in locations],
            },
        }

    with CONVERSATION_ASSET_LOCK:
        registry = load_conversation_asset_registry(safe_id)
        before_registry = clone_model(registry)
        working_registry = clone_model(registry) if dry_run else registry
        registry_path = conversation_asset_registry_path(safe_id)
        before_counts = {
            "characters": len(registry.characters),
            "locations": len(registry.locations),
            "forms": sum(len(character.forms or []) for character in registry.characters),
            "visual_variants": sum(len(form.visual_variants or []) for character in registry.characters for form in character.forms),
        }
        character_decisions = indexed_decisions(decisions, "characters", "character_index")
        location_decisions = indexed_decisions(decisions, "locations", "location_index")
        character_changes: list[dict[str, object]] = []
        location_changes: list[dict[str, object]] = []
        visual_variant_changes: list[dict[str, object]] = []
        temporary_visual_states: list[dict[str, object]] = []
        current_characters: list[CharacterAsset] = []
        current_character_ids: set[str] = set()
        for character_index, character in enumerate(characters):
            incoming = clone_model(character)
            ensure_character_forms(incoming)
            character_override = character_decisions.get(character_index, {})
            character_action = decision_action(character_override)
            if character_action == "match_existing":
                matched = find_character_by_id(working_registry, decision_target(character_override, "target_character_id"))
                character_decision = MatchDecision(
                    matched,
                    100 if matched else 0,
                    ["manual_override"] if matched else [],
                    [] if matched else ["manual_target_character_not_found"],
                )
            elif character_action == "new":
                matched = None
                character_decision = MatchDecision(None, 100, ["manual_override"], [])
            else:
                id_matched_character = find_character_by_id(working_registry, incoming.character_id) if prefer_existing_ids else None
                if id_matched_character:
                    character_decision = MatchDecision(id_matched_character, 100, ["stable_id"], [])
                else:
                    character_decision = (
                        MatchDecision(None, 100, ["stable_id_missing"], [])
                        if prefer_existing_ids
                        else find_matching_character_decision(working_registry, incoming)
                    )
                matched = character_decision.matched if isinstance(character_decision.matched, CharacterAsset) else None
            if matched:
                matched_character_id = matched.character_id
                matched_character_name = matched.name
                merge_character_top_level(matched, incoming)
                form_changes: list[dict[str, object]] = []
                form_decisions = indexed_decisions(character_override, "forms", "form_index")
                for form_index, incoming_form in enumerate(incoming.forms):
                    form_override = form_decisions.get(form_index, {})
                    form_action = decision_action(form_override)
                    variant_decisions = indexed_decisions(form_override, "visual_variants", "variant_index")
                    if form_action == "match_existing":
                        form_decision = MatchDecision(
                            find_form_by_id(matched, decision_target(form_override, "target_form_id")),
                            100,
                            ["manual_override"],
                            [],
                        )
                    elif form_action == "new":
                        form_decision = MatchDecision(None, 100, ["manual_override"], [])
                    else:
                        form_decision = find_matching_form_decision(matched, incoming_form)
                    matched_form = form_decision.matched if isinstance(form_decision.matched, CharacterForm) else None
                    if matched_form:
                        visual_variant_changes_for_form = merge_form_with_decisions(matched_form, incoming_form, variant_decisions)
                        form_changes.append(
                            {
                                "input_form_index": form_index,
                                "input_form_id": incoming_form.form_id,
                                "input_form_name": incoming_form.form_name,
                                "input_form_type": incoming_form.form_type,
                                "action": "matched_existing_form" if form_action != "match_existing" else "manual_matched_existing_form",
                                "matched_form_id": matched_form.form_id,
                                "matched_form_name": matched_form.form_name,
                                "final_form_id": matched_form.form_id,
                                "final_form_name": matched_form.form_name,
                                "match": form_decision.trace(),
                                "visual_variants": visual_variant_changes_for_form,
                            }
                        )
                        continue
                    new_form = clone_model(incoming_form)
                    new_form.form_id = next_form_id(matched)
                    ensure_form_visual_variants(new_form)
                    matched.forms.append(new_form)
                    form_changes.append(
                        {
                            "input_form_index": form_index,
                            "input_form_id": incoming_form.form_id,
                            "input_form_name": incoming_form.form_name,
                            "input_form_type": incoming_form.form_type,
                            "action": "new_form" if form_action != "new" else "manual_new_form",
                            "final_form_id": new_form.form_id,
                            "final_form_name": new_form.form_name,
                            "match": form_decision.trace(),
                            "visual_variants": [
                                visual_variant_trace(
                                    "new_visual_variant",
                                    variant,
                                    new_form,
                                    {"needs_reference_image_generation": reference_generation_needed(variant)},
                                )
                                for variant in ensure_form_visual_variants(new_form)
                            ],
                        }
                    )
                sync_character_primary_form(matched)
                current = clone_model(matched)
                for form_change in form_changes:
                    for variant_change in form_change.get("visual_variants", []):
                        if not isinstance(variant_change, dict):
                            continue
                        summary = {
                            "character_id": current.character_id,
                            "character_name": current.name,
                            "form_id": form_change.get("final_form_id", ""),
                            "form_name": form_change.get("final_form_name", ""),
                            **variant_change,
                        }
                        if variant_change.get("action") == "temporary_visual_state":
                            temporary_visual_states.append(summary)
                        else:
                            visual_variant_changes.append(summary)
                character_changes.append(
                    {
                        "input_character_index": character_index,
                        "input_character_id": character.character_id,
                        "input_name": character.name,
                        "action": "matched_existing_character" if character_action != "match_existing" else "manual_matched_existing_character",
                        "matched_character_id": matched_character_id,
                        "matched_name": matched_character_name,
                        "final_character_id": current.character_id,
                        "final_name": current.name,
                        "match": character_decision.trace(),
                        "forms": form_changes,
                        "has_reference_image": any(bool(form.reference_image) for form in current.forms),
                    }
                )
            else:
                if not (prefer_existing_ids and incoming.character_id):
                    assign_new_character_id(working_registry, incoming)
                working_registry.characters.append(incoming)
                current = clone_model(incoming)
                form_changes = [
                    {
                        "input_form_index": form_index,
                        "input_form_id": form.form_id,
                        "input_form_name": form.form_name,
                        "input_form_type": form.form_type,
                        "action": "new_form",
                        "final_form_id": form.form_id,
                        "final_form_name": form.form_name,
                        "visual_variants": [
                            visual_variant_trace(
                                "new_visual_variant",
                                variant,
                                form,
                                {"needs_reference_image_generation": reference_generation_needed(variant)},
                            )
                            for variant in ensure_form_visual_variants(form)
                        ],
                    }
                    for form_index, form in enumerate(current.forms)
                ]
                for form_change in form_changes:
                    for variant_change in form_change.get("visual_variants", []):
                        if not isinstance(variant_change, dict):
                            continue
                        visual_variant_changes.append(
                            {
                                "character_id": current.character_id,
                                "character_name": current.name,
                                "form_id": form_change.get("final_form_id", ""),
                                "form_name": form_change.get("final_form_name", ""),
                                **variant_change,
                            }
                        )
                character_changes.append(
                    {
                        "input_character_index": character_index,
                        "input_character_id": character.character_id,
                        "input_name": character.name,
                        "action": "new_character" if character_action != "new" else "manual_new_character",
                        "final_character_id": current.character_id,
                        "final_name": current.name,
                        "match": character_decision.trace(),
                        "forms": form_changes,
                        "has_reference_image": any(bool(form.reference_image) for form in current.forms),
                    }
                )
            if current.character_id not in current_character_ids:
                current_characters.append(current)
                current_character_ids.add(current.character_id)

        current_locations: list[LocationAsset] = []
        current_location_ids: set[str] = set()
        for location_index, location in enumerate(locations):
            incoming_location = clone_model(location)
            location_override = location_decisions.get(location_index, {})
            location_action = decision_action(location_override)
            if location_action == "match_existing":
                matched_location = find_location_by_id(working_registry, decision_target(location_override, "target_location_id"))
            elif location_action == "new":
                matched_location = None
            else:
                matched_location = (
                    find_location_by_id(working_registry, incoming_location.location_id)
                    if prefer_existing_ids
                    else None
                )
                if not matched_location and not prefer_existing_ids:
                    matched_location = find_matching_location(working_registry, incoming_location)
            if matched_location:
                matched_location_id = matched_location.location_id
                matched_location_name = matched_location.name
                merge_location(matched_location, incoming_location)
                current_location = clone_model(matched_location)
                location_changes.append(
                    {
                        "input_location_index": location_index,
                        "input_location_id": location.location_id,
                        "input_name": location.name,
                        "action": "matched_existing_location" if location_action != "match_existing" else "manual_matched_existing_location",
                        "matched_location_id": matched_location_id,
                        "matched_name": matched_location_name,
                        "final_location_id": current_location.location_id,
                        "final_name": current_location.name,
                        "has_reference_image": bool(current_location.reference_image),
                    }
                )
            else:
                if not (prefer_existing_ids and incoming_location.location_id):
                    assign_new_location_id(working_registry, incoming_location)
                working_registry.locations.append(incoming_location)
                current_location = clone_model(incoming_location)
                location_changes.append(
                    {
                        "input_location_index": location_index,
                        "input_location_id": location.location_id,
                        "input_name": location.name,
                        "action": "new_location" if location_action != "new" else "manual_new_location",
                        "final_location_id": current_location.location_id,
                        "final_name": current_location.name,
                        "has_reference_image": bool(current_location.reference_image),
                    }
                )
            if current_location.location_id not in current_location_ids:
                current_locations.append(current_location)
                current_location_ids.add(current_location.location_id)

        locations_by_id = {location.location_id: location for location in working_registry.locations}
        current_locations = [
            clone_model(locations_by_id.get(location.location_id, location))
            for location in current_locations
        ]
        if not dry_run:
            save_conversation_asset_registry(working_registry)
        characters_by_id = {character.character_id: character for character in working_registry.characters}
        locations_by_id = {location.location_id: location for location in working_registry.locations}
        current_characters = [
            clone_model(characters_by_id.get(character.character_id, character))
            for character in current_characters
        ]
        current_locations = [
            clone_model(locations_by_id.get(location.location_id, location))
            for location in current_locations
        ]
        after_counts = {
            "characters": len(working_registry.characters),
            "locations": len(working_registry.locations),
            "forms": sum(len(character.forms or []) for character in working_registry.characters),
            "visual_variants": sum(len(form.visual_variants or []) for character in working_registry.characters for form in character.forms),
        }
        pending_character_reference_images = [
            {
                "character_id": character.character_id,
                "character_name": character.name,
                "form_id": form.form_id,
                "form_name": form.form_name,
                "variant_id": variant.variant_id,
                "outfit": variant.outfit,
                "hairstyle": variant.hairstyle,
                "reference_status": variant.reference_status,
                "reason": "matched asset lacks generated reference image or newly created asset version",
            }
            for character in current_characters
            if character.needs_reference_image
            for form in character.forms
            for variant in ensure_form_visual_variants(form)
            if not generated_reference_available(variant) and variant.reference_status != "skipped"
        ]
        trace = {
            "conversation_id": safe_id,
            "dry_run": dry_run,
            "registry_path": str(registry_path.relative_to(ROOT_DIR)),
            "before_counts": before_counts,
            "after_counts": after_counts,
            "stored_registry_before": before_registry.model_dump(),
            "input_assets": {
                "characters": [character.model_dump() for character in characters],
                "locations": [location.model_dump() for location in locations],
            },
            "write_input": {
                "characters": [character.model_dump() for character in characters],
                "locations": [location.model_dump() for location in locations],
                "manual_decisions": decisions or {},
                "merge_rules": [
                    "character: asset-extraction LLM does not own stable character_id; match by weighted name/aliases + gender + form categories + stable form fields + source/visual text, with conflict gates",
                    "form: asset-extraction LLM does not own stable form_id; form_name is the primary match key, form_type/stable body fields/source text only validate or explain the match",
                    "location: match by exact name, then source/evidence text + visual anchor + location_hierarchy",
                    "reference_image: keep existing non-empty image unless incoming has generated image",
                    "visual_variant: asset-extraction LLM does not own stable variant_id; match by weighted outfit + hairstyle + stable visual terms + shared visual tokens; only explicit stable conflicts create a new visual version",
                    "generation: matched character/form/visual_variant with generated reference_image is reused; matched missing image, new form, new visual_variant, or new character remains pending for reference generation",
                    "downstream: pass each current matched character with all registry forms and visual variants so story planning can choose inherited versions from conversation memory",
                ],
            },
            "merge_summary": {
                "characters": character_changes,
                "locations": location_changes,
                "visual_variants": visual_variant_changes,
                "temporary_visual_states": temporary_visual_states,
                "pending_character_reference_images": pending_character_reference_images,
            },
            "stored_registry_after": working_registry.model_dump(),
            "output_assets": {
                "characters": [character.model_dump() for character in current_characters],
                "locations": [location.model_dump() for location in current_locations],
            },
            "passed_downstream": {
                "characters": [character.model_dump() for character in current_characters],
                "locations": [location.model_dump() for location in current_locations],
            },
        }
        return current_characters, current_locations, trace


def update_conversation_asset_registry_from_result(result: GenerateResponse) -> None:
    if not result.conversation_id:
        return
    merge_assets_into_conversation_registry(
        result.conversation_id,
        result.characters,
        result.locations,
        prefer_existing_ids=True,
    )
