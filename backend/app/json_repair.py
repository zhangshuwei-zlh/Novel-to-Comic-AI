from __future__ import annotations

import json
import re
from typing import Any, Literal


def strip_json_fence(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json|JSON)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    return text


def json_object_candidates(raw_text: str) -> list[str]:
    text = strip_json_fence(raw_text)
    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        extracted = text[start : end + 1].strip()
        if extracted and extracted != text:
            candidates.append(extracted)
    return candidates


def normalize_json_syntax_quotes(text: str) -> str:
    # Some proxy models occasionally use Chinese quote marks for object keys.
    return re.sub(r'(^|[{\[,]\s*)[“”]([^“”\n\r]{1,80})[“”]\s*:', r'\1"\2":', text)


def mark_json_value_finished(stack: list[dict[str, str]]) -> None:
    if not stack:
        return
    stack[-1]["expect"] = "comma_or_end"


def close_json_container(stack: list[dict[str, str]]) -> None:
    if stack:
        stack.pop()
    mark_json_value_finished(stack)


def next_non_whitespace_index(text: str, start: int) -> int:
    for index in range(start, len(text)):
        if not text[index].isspace():
            return index
    return -1


def previous_non_whitespace_index(text: str, start: int) -> int:
    for index in range(min(start, len(text) - 1), -1, -1):
        if not text[index].isspace():
            return index
    return -1


def next_non_whitespace(text: str, start: int) -> str:
    index = next_non_whitespace_index(text, start)
    return text[index] if index >= 0 else ""


def looks_like_json_object_key_start(text: str, start: int) -> bool:
    if start < 0 or start >= len(text) or text[start] != '"':
        return False

    index = start + 1
    escape = False
    while index < len(text):
        char = text[index]
        if escape:
            escape = False
        elif char == "\\":
            escape = True
        elif char == '"':
            return next_non_whitespace(text, index + 1) == ":"
        index += 1
    return False


def json_value_starts_at(text: str, start: int) -> bool:
    if start < 0 or start >= len(text):
        return False
    char = text[start]
    return (
        char in {'"', "{", "["}
        or char == "-"
        or char.isdigit()
        or text.startswith("true", start)
        or text.startswith("false", start)
        or text.startswith("null", start)
    )


def scan_json_primitive_end(text: str, start: int) -> int:
    index = start
    while index < len(text) and text[index] not in {",", "}", "]", " ", "\n", "\r", "\t"}:
        index += 1
    return index


def json_value_ends_at(text: str, end: int) -> bool:
    if end < 0 or end >= len(text):
        return False
    char = text[end]
    if char in {'"', "}", "]"} or char.isdigit():
        return True
    prefix = text[: end + 1].rstrip()
    return prefix.endswith(("true", "false", "null"))


def escape_invalid_json_string_chars(text: str) -> str:
    repaired: list[str] = []
    stack: list[dict[str, str]] = []
    in_string = False
    escape = False
    string_role: Literal["key", "value"] = "value"

    index = 0
    while index < len(text):
        char = text[index]

        if not in_string:
            if char == "{":
                stack.append({"type": "object", "expect": "key_or_end"})
            elif char == "[":
                stack.append({"type": "array", "expect": "value_or_end"})
            elif char == "}" or char == "]":
                close_json_container(stack)
            elif char == ":" and stack and stack[-1]["type"] == "object":
                stack[-1]["expect"] = "value"
            elif char == "," and stack:
                if stack[-1]["type"] == "object":
                    stack[-1]["expect"] = "key_or_end"
                else:
                    stack[-1]["expect"] = "value_or_end"
            elif char == '"':
                context = stack[-1] if stack else None
                string_role = "key" if context and context["type"] == "object" and context["expect"] == "key_or_end" else "value"
                in_string = True
            repaired.append(char)
            index += 1
            continue

        if escape:
            repaired.append(char)
            escape = False
            index += 1
            continue

        if char == "\\":
            following = text[index + 1] if index + 1 < len(text) else ""
            if following and following not in {'"', "\\", "/", "b", "f", "n", "r", "t", "u"}:
                repaired.append("\\\\")
            else:
                repaired.append(char)
                escape = True
            index += 1
            continue

        if char == '"':
            next_index = next_non_whitespace_index(text, index + 1)
            next_char = text[next_index] if next_index >= 0 else ""
            context = stack[-1] if stack else None
            missing_comma_before_key = (
                string_role == "value"
                and context
                and context["type"] == "object"
                and context["expect"] == "value"
                and looks_like_json_object_key_start(text, next_index)
            )
            missing_comma_before_array_value = (
                string_role == "value"
                and context
                and context["type"] == "array"
                and context["expect"] == "value_or_end"
                and json_value_starts_at(text, next_index)
            )
            closes_key = string_role == "key" and next_char == ":"
            closes_value = string_role == "value" and (
                not next_char
                or next_char in {",", "}", "]"}
                or missing_comma_before_key
                or missing_comma_before_array_value
            )
            if closes_key or closes_value:
                in_string = False
                if string_role == "key" and stack and stack[-1]["type"] == "object":
                    stack[-1]["expect"] = "colon"
                elif string_role == "value":
                    mark_json_value_finished(stack)
                repaired.append(char)
            else:
                repaired.append('\\"')
            index += 1
            continue

        if char == "\n":
            repaired.append("\\n")
        elif char == "\r":
            repaired.append("\\r")
        elif char == "\t":
            repaired.append("\\t")
        else:
            repaired.append(char)
        index += 1

    return "".join(repaired)


def insert_missing_json_commas(text: str) -> str:
    repaired: list[str] = []
    stack: list[dict[str, str]] = []
    in_string = False
    escape = False
    string_role: Literal["key", "value"] = "value"

    index = 0
    while index < len(text):
        char = text[index]

        if in_string:
            repaired.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
                if string_role == "key" and stack and stack[-1]["type"] == "object":
                    stack[-1]["expect"] = "colon"
                elif string_role == "value":
                    mark_json_value_finished(stack)
            index += 1
            continue

        if char.isspace():
            repaired.append(char)
            index += 1
            continue

        context = stack[-1] if stack else None
        if context and context["expect"] == "comma_or_end" and char not in {",", "}", "]"}:
            if (
                context["type"] == "object"
                and looks_like_json_object_key_start(text, index)
            ) or (
                context["type"] == "array"
                and json_value_starts_at(text, index)
            ):
                repaired.append(",")
                context["expect"] = "key_or_end" if context["type"] == "object" else "value_or_end"

        context = stack[-1] if stack else None
        if char == "{":
            stack.append({"type": "object", "expect": "key_or_end"})
            repaired.append(char)
            index += 1
            continue
        if char == "[":
            stack.append({"type": "array", "expect": "value_or_end"})
            repaired.append(char)
            index += 1
            continue
        if char == "}" or char == "]":
            close_json_container(stack)
            repaired.append(char)
            index += 1
            continue
        if char == ":" and context and context["type"] == "object":
            context["expect"] = "value"
            repaired.append(char)
            index += 1
            continue
        if char == "," and context:
            context["expect"] = "key_or_end" if context["type"] == "object" else "value_or_end"
            repaired.append(char)
            index += 1
            continue
        if char == '"':
            string_role = (
                "key"
                if context and context["type"] == "object" and context["expect"] == "key_or_end"
                else "value"
            )
            in_string = True
            repaired.append(char)
            index += 1
            continue
        if context and context["expect"] in {"value", "value_or_end"} and json_value_starts_at(text, index):
            token_end = scan_json_primitive_end(text, index)
            repaired.append(text[index:token_end])
            mark_json_value_finished(stack)
            index = token_end
            continue

        repaired.append(char)
        index += 1

    return "".join(repaired)


def repair_json_text(text: str) -> str:
    repaired = normalize_json_syntax_quotes(text)
    repaired = insert_missing_json_commas(repaired)
    repaired = escape_invalid_json_string_chars(repaired)
    repaired = insert_missing_json_commas(repaired)
    return re.sub(r",\s*([}\]])", r"\1", repaired)


def insert_comma_for_json_decode_error(text: str, exc: json.JSONDecodeError) -> str | None:
    if "Expecting ',' delimiter" not in exc.msg:
        return None
    insert_at = next_non_whitespace_index(text, exc.pos)
    if insert_at < 0:
        return None
    if text[insert_at] in {",", "}", "]", ":"}:
        return None
    if not (json_value_starts_at(text, insert_at) or looks_like_json_object_key_start(text, insert_at)):
        return None
    previous = previous_non_whitespace_index(text, insert_at - 1)
    if not json_value_ends_at(text, previous):
        return None
    return f"{text[:insert_at]},{text[insert_at:]}"


def repair_json_decode_errors(text: str, max_attempts: int = 30) -> str:
    repaired = text
    seen = {repaired}
    for _ in range(max_attempts):
        try:
            json.loads(repaired)
            return repaired
        except json.JSONDecodeError as exc:
            updated = insert_comma_for_json_decode_error(repaired, exc)
            if not updated or updated in seen:
                return repaired
            seen.add(updated)
            repaired = updated
    return repaired


def parse_json_object(raw_text: str) -> dict[str, Any]:
    errors: list[Exception] = []
    for candidate in json_object_candidates(raw_text):
        candidates = [
            candidate,
            repair_json_text(candidate),
            repair_json_decode_errors(candidate),
            repair_json_decode_errors(repair_json_text(candidate)),
        ]
        unique_candidates = list(dict.fromkeys(candidates))
        for text in unique_candidates:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                errors.append(exc)
                continue
            if not isinstance(parsed, dict):
                raise ValueError("LLM response must be a JSON object")
            return parsed

    if errors:
        raise errors[-1]
    try:
        parsed = json.loads(strip_json_fence(raw_text))
    except json.JSONDecodeError:
        raise ValueError("LLM response must contain a JSON object")
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed
