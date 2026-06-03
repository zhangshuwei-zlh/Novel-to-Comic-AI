from __future__ import annotations

import re
from dataclasses import dataclass


BOILERPLATE_PATTERNS = [
    r"作者有话说[:：]?.*",
    r"求收藏.*",
    r"求推荐票.*",
    r"最新网址[:：]?.*",
    r"本章未完.*",
    r"上一章\s*下一章",
]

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
PRONOUN_PATTERN = re.compile(r"那男人|那女人|那人|对方|(?<![其任别])(?:他|她)(?!们|人|方)")
DIALOGUE_PATTERN = re.compile(r"(“[^”]*”|\"[^\"]*\")")
SENTENCE_SPLIT_PATTERN = re.compile(r"([^。！？!?；;\n]+[。！？!?；;]?)")


@dataclass(frozen=True)
class MentionReplacement:
    original: str
    replacement: str
    reason: str


@dataclass(frozen=True)
class PreprocessResult:
    cleaned_text: str
    resolved_text: str
    replacements: list[MentionReplacement]
    unresolved_mentions: list[str]


def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    for pattern in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, "", text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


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


def extract_character_candidates(text: str) -> list[str]:
    names: list[str] = []
    action_pattern = rf"([\u4e00-\u9fff]{{2,4}})(?:{'|'.join(ACTION_WORDS)})"
    for match in re.finditer(action_pattern, text):
        name = normalize_character_name(match.group(1))
        if is_valid_character_name(name) and name not in names:
            names.append(name)

    for speaker in re.findall(r"([\u4e00-\u9fff]{2,4})(?:说|问|喊)?[：:「\"]", text):
        name = normalize_character_name(speaker)
        if is_valid_character_name(name) and name not in names:
            names.append(name)
    return names


def is_valid_character_name(name: str) -> bool:
    if len(name) < 2 or len(name) > 4:
        return False
    return not any(word in name for word in LOCATION_WORDS + INVALID_CHARACTER_NAME_PARTS)


def split_dialogue_segments(text: str) -> list[tuple[str, bool]]:
    parts = DIALOGUE_PATTERN.split(text)
    return [(part, bool(DIALOGUE_PATTERN.fullmatch(part))) for part in parts if part]


def iter_sentences(text: str) -> list[str]:
    sentences = [match.group(1).strip() for match in SENTENCE_SPLIT_PATTERN.finditer(text)]
    return [sentence for sentence in sentences if sentence]


def names_in_text(text: str, names: list[str]) -> list[str]:
    found: list[tuple[int, str]] = []
    for name in names:
        index = text.find(name)
        if index >= 0:
            found.append((index, name))
    return [name for _, name in sorted(found)]


def replace_mentions_in_segment(
    segment: str,
    character_names: list[str],
    last_character: str,
) -> tuple[str, str, list[MentionReplacement], list[str]]:
    replacements: list[MentionReplacement] = []
    unresolved: list[str] = []
    output_parts: list[str] = []
    cursor = 0
    active_character = last_character

    for sentence in iter_sentences(segment):
        start = segment.find(sentence, cursor)
        if start > cursor:
            output_parts.append(segment[cursor:start])
        cursor = start + len(sentence)

        resolved_sentence_parts: list[str] = []
        sentence_cursor = 0

        for match in PRONOUN_PATTERN.finditer(sentence):
            before_mention = sentence[sentence_cursor : match.start()]
            before_names = names_in_text(before_mention, character_names)
            if before_names:
                active_character = before_names[-1]
            resolved_sentence_parts.append(before_mention)

            mention = match.group(0)
            if not active_character:
                unresolved.append(mention)
                resolved_sentence_parts.append(mention)
            else:
                replacements.append(
                    MentionReplacement(
                        original=mention,
                        replacement=active_character,
                        reason="根据指代前最近一次明确出现的角色名替换",
                    )
                )
                resolved_sentence_parts.append(active_character)
            sentence_cursor = match.end()

        tail = sentence[sentence_cursor:]
        tail_names = names_in_text(tail, character_names)
        if tail_names:
            active_character = tail_names[-1]
        resolved_sentence_parts.append(tail)
        output_parts.append("".join(resolved_sentence_parts))

    if cursor < len(segment):
        tail = segment[cursor:]
        tail_names = names_in_text(tail, character_names)
        if tail_names:
            active_character = tail_names[-1]
        output_parts.append(PRONOUN_PATTERN.sub(lambda match: active_character or match.group(0), tail))

    return "".join(output_parts), active_character, replacements, unresolved


def resolve_mentions(text: str) -> tuple[str, list[MentionReplacement], list[str]]:
    character_names = extract_character_candidates(text)
    if not character_names:
        return text, [], []

    resolved_parts: list[str] = []
    replacements: list[MentionReplacement] = []
    unresolved: list[str] = []
    last_character = ""

    for segment, is_dialogue in split_dialogue_segments(text):
        if is_dialogue:
            resolved_parts.append(segment)
            continue

        resolved_segment, last_character, segment_replacements, segment_unresolved = replace_mentions_in_segment(
            segment,
            character_names,
            last_character,
        )
        resolved_parts.append(resolved_segment)
        replacements.extend(segment_replacements)
        unresolved.extend(segment_unresolved)

    return "".join(resolved_parts), replacements, unresolved


def preprocess_text(raw: str) -> PreprocessResult:
    cleaned_text = clean_text(raw)
    resolved_text, replacements, unresolved_mentions = resolve_mentions(cleaned_text)
    return PreprocessResult(
        cleaned_text=cleaned_text,
        resolved_text=resolved_text,
        replacements=replacements,
        unresolved_mentions=unresolved_mentions,
    )
