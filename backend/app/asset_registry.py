from __future__ import annotations

import re

from .schemas import (
    CharacterAsset,
    CharacterRef,
    LocationAsset,
    LocationRef,
    PanelUnit,
    SceneAssetSnapshot,
    SceneCharacterState,
    SceneLocationState,
    SceneUnit,
)


PROP_WORDS = ("怀表", "手机", "钥匙", "信", "刀", "剑", "书", "伞", "手枪", "项链")
INJURY_WORDS = ("受伤", "流血", "擦伤", "伤口", "绷带", "虚弱")
HAIR_WORDS = ("长发", "短发", "扎起", "披散", "湿发", "白发", "黑发", "金发")
CLOTHING_WORDS = ("连衣裙", "外套", "校服", "衬衫", "长裙", "西装", "风衣", "斗篷", "睡衣")
TIME_WORDS = ("清晨", "白天", "傍晚", "夜晚", "夜色", "深夜", "次日", "第二天")
LIGHTING_WORDS = ("暖光", "冷光", "灯光", "街灯", "昏暗", "明亮", "熄灭")
WEATHER_WORDS = ("下雨", "雨夜", "暴雨", "雪", "雾", "晴", "阴天")


def first_matching_word(text: str, words: tuple[str, ...], fallback: str = "不明确") -> str:
    return next((word for word in words if word in text), fallback)


def matching_words(text: str, words: tuple[str, ...]) -> list[str]:
    return [word for word in words if word in text]


def scene_contains_state_change(scene_text: str, character_name: str) -> bool:
    if character_name not in scene_text:
        return False
    local_text = character_context(scene_text, character_name)
    state_words = INJURY_WORDS + HAIR_WORDS + CLOTHING_WORDS + PROP_WORDS
    return any(word in local_text for word in state_words)


def character_context(scene_text: str, character_name: str, radius: int = 28) -> str:
    index = scene_text.find(character_name)
    if index < 0:
        return scene_text
    start = max(0, index - radius)
    end = min(len(scene_text), index + len(character_name) + radius)
    return scene_text[start:end]


def scene_character_names(scene_text: str, characters: list[CharacterAsset]) -> list[str]:
    names = [character.name for character in characters if character.name in scene_text]
    if names:
        return names
    return [characters[0].name] if characters else []


def scene_location(scene_text: str, locations: list[LocationAsset], previous: SceneLocationState | None) -> LocationAsset | None:
    for location in locations:
        if location.name in scene_text:
            return location
    if previous:
        return next((location for location in locations if location.location_id == previous.location_id), None)
    return locations[0] if locations else None


def build_character_state(
    scene: SceneUnit,
    character: CharacterAsset,
    previous_state: SceneCharacterState | None,
) -> SceneCharacterState:
    local_text = character_context(scene.scene_text, character.name)
    changed = previous_state is None or scene_contains_state_change(scene.scene_text, character.name)
    if previous_state and not changed:
        return SceneCharacterState(
            character_id=character.character_id,
            state_id=previous_state.state_id,
            name=character.name,
            appearance=previous_state.appearance,
            clothing=previous_state.clothing,
            hair=previous_state.hair,
            props=previous_state.props,
            emotion=previous_state.emotion,
            state_note="沿用上一场景角色状态",
            inherited_from=previous_state.state_id,
        )

    props = matching_words(local_text, PROP_WORDS)
    state_parts = []
    injuries = matching_words(local_text, INJURY_WORDS)
    if injuries:
        state_parts.append("伤势/身体状态：" + "、".join(injuries))
    if props:
        state_parts.append("携带/接触道具：" + "、".join(props))

    return SceneCharacterState(
        character_id=character.character_id,
        state_id=f"{character.character_id}_{scene.scene_id}",
        name=character.name,
        appearance=character.appearance,
        clothing=first_matching_word(local_text, CLOTHING_WORDS, previous_state.clothing if previous_state else "原文未明确"),
        hair=first_matching_word(local_text, HAIR_WORDS, previous_state.hair if previous_state else "原文未明确"),
        props=props or (previous_state.props if previous_state else []),
        emotion="依据当前分镜动作与表情生成",
        state_note="；".join(state_parts) or "本场景创建角色状态快照",
        inherited_from="" if previous_state is None else previous_state.state_id,
    )


def build_location_state(
    scene: SceneUnit,
    location: LocationAsset,
    previous_state: SceneLocationState | None,
) -> SceneLocationState:
    changed = previous_state is None or location.name in scene.scene_text or any(
        word in scene.scene_text for word in TIME_WORDS + LIGHTING_WORDS + WEATHER_WORDS
    )
    if previous_state and not changed:
        return SceneLocationState(
            location_id=previous_state.location_id,
            state_id=previous_state.state_id,
            name=previous_state.name,
            visual_anchor=previous_state.visual_anchor,
            time=previous_state.time,
            lighting=previous_state.lighting,
            weather=previous_state.weather,
            state_note="沿用上一场景地点状态",
            inherited_from=previous_state.state_id,
        )

    return SceneLocationState(
        location_id=location.location_id,
        state_id=f"{location.location_id}_{scene.scene_id}",
        name=location.name,
        visual_anchor=location.visual_anchor,
        time=first_matching_word(scene.scene_text, TIME_WORDS, previous_state.time if previous_state else "不明确"),
        lighting=first_matching_word(scene.scene_text, LIGHTING_WORDS, previous_state.lighting if previous_state else "不明确"),
        weather=first_matching_word(scene.scene_text, WEATHER_WORDS, previous_state.weather if previous_state else "不明确"),
        state_note="本场景创建地点状态快照",
        inherited_from="" if previous_state is None else previous_state.state_id,
    )


def build_scene_asset_snapshots(
    scenes: list[SceneUnit],
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
) -> list[SceneAssetSnapshot]:
    snapshots: list[SceneAssetSnapshot] = []
    previous_character_states: dict[str, SceneCharacterState] = {}
    previous_location_state: SceneLocationState | None = None

    for scene in scenes:
        active_names = scene_character_names(scene.scene_text, characters)
        active_characters = [character for character in characters if character.name in active_names]
        character_states = []
        for character in active_characters:
            state = build_character_state(scene, character, previous_character_states.get(character.character_id))
            previous_character_states[character.character_id] = state
            character_states.append(state)

        active_location = scene_location(scene.scene_text, locations, previous_location_state)
        location_state = None
        if active_location:
            location_state = build_location_state(scene, active_location, previous_location_state)
            previous_location_state = location_state

        snapshots.append(
            SceneAssetSnapshot(
                scene_id=scene.scene_id,
                character_states=character_states,
                location_state=location_state,
            )
        )
    return snapshots


def short_action(text: str) -> str:
    compact = re.sub(r"\s+", "", text)
    return compact[:28] + ("..." if len(compact) > 28 else "")


def apply_asset_refs_to_panels(panels: list[PanelUnit], snapshots: list[SceneAssetSnapshot]) -> list[PanelUnit]:
    snapshots_by_scene = {snapshot.scene_id: snapshot for snapshot in snapshots}
    for panel in panels:
        snapshot = snapshots_by_scene.get(panel.scene_id)
        if not snapshot:
            continue

        state_by_name = {state.name: state for state in snapshot.character_states}
        character_refs = []
        for name in panel.characters:
            state = state_by_name.get(name)
            if not state:
                continue
            character_refs.append(
                CharacterRef(
                    character_id=state.character_id,
                    state_id=state.state_id,
                    name=state.name,
                    reference_image=state.reference_image,
                    action=short_action(panel.plot_content),
                    expression="依据画面情绪生成",
                )
            )
        if not character_refs and snapshot.character_states:
            state = snapshot.character_states[0]
            character_refs.append(
                CharacterRef(
                    character_id=state.character_id,
                    state_id=state.state_id,
                    name=state.name,
                    reference_image=state.reference_image,
                    action=short_action(panel.plot_content),
                    expression="依据画面情绪生成",
                )
            )
        panel.character_refs = character_refs

        if snapshot.location_state:
            panel.location_ref = LocationRef(
                location_id=snapshot.location_state.location_id,
                state_id=snapshot.location_state.state_id,
                name=snapshot.location_state.name,
                reference_image=snapshot.location_state.reference_image,
            )
        enrich_panel_prompt(panel, snapshot)
    return panels


def display_text_prompt(panel: PanelUnit) -> str:
    if not panel.display_texts:
        return "本分镜无必须上屏文字。"
    parts = []
    for item in panel.display_texts:
        speaker = f"{item.speaker}：" if item.speaker else ""
        parts.append(f"{item.placement_hint}({item.text_type})「{speaker}{item.text}」")
    return "必须把这些文字画进漫画画面：" + "；".join(parts)


def enrich_panel_prompt(panel: PanelUnit, snapshot: SceneAssetSnapshot) -> None:
    character_state_text = "；".join(
        f"{state.name}[{state.state_id}] 外观:{state.appearance} 服装:{state.clothing} 发型:{state.hair} 道具:{'、'.join(state.props) or '无'}"
        for state in snapshot.character_states
    )
    location_state = snapshot.location_state
    location_text = ""
    if location_state:
        location_text = (
            f"地点[{location_state.state_id}] {location_state.name}，视觉锚点:{location_state.visual_anchor}，"
            f"时间:{location_state.time}，光线:{location_state.lighting}，天气:{location_state.weather}。"
        )
    panel.image_prompt = (
        f"{panel.image_prompt} 资产引用：{character_state_text or '无明确角色资产'}。"
        f"{location_text} {display_text_prompt(panel)}"
    )
