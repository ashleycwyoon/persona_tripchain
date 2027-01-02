"""Teacher labels: prompts, parsing and content checks of the two calls (prompts/teacher_prompt.md).

Call 1 writes the persona and reasoning1 from the survey facts and the activity sequence only.
Call 2 writes reasoning2 and also sees the places, times and trip modes. A text that says what
its call must not say fails the check and is written again (scripts/run_teacher.py).
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

PROMPTS = Path(__file__).resolve().parents[1] / "prompts" / "teacher_prompt.md"
PERSONA_TEXTS = ("professional_persona", "family_persona", "persona")
CALL1 = (*PERSONA_TEXTS, "hobbies_and_interests_list", "reasoning1")
CALL2 = ("reasoning2",)
MAX_WORDS = {
    "professional_persona": 70,
    "family_persona": 60,
    "persona": 80,
    "reasoning1": 120,
    "reasoning2": 130,
}
DAY_ORIGIN_MIN = 180

# Words of each travel mode, by the group of modes they can stand for.
MODE_WORDS = {
    "walk": re.compile(r"\b(?:walk\w*|on foot|stroll\w*|pedestrian)\b", re.I),
    "car": re.compile(r"\b(?:driv(?:es|ing)|drove|(?:by|his|her|their|own|family|private|the|a) cars?|carpool\w*)\b", re.I),
    "taxi": re.compile(r"\b(?:taxis?|cabs?|ride-hail\w*)\b", re.I),
    "subway": re.compile(r"\b(?:subways?|metro|underground)\b", re.I),
    "bus": re.compile(r"\b(?:bus|buses)\b", re.I),
    "bicycle": re.compile(r"\b(?:bicycl\w*|bik(?:e|es|ing)|cycling|cyclist|scooter\w*)\b", re.I),
    "train": re.compile(r"\b(?:by train|trains? (?:station|ride|journey)|KTX|high-speed rail)\b", re.I),
}
MODE_GROUP = {
    "walk": "walk",
    "car_driver": "car",
    "car_passenger": "car",
    "truck": "car",
    "taxi": "taxi",
    "subway": "subway",
    "rail": "train",
    "high_speed_rail": "train",
    "bus": "bus",
    "other_bus": "bus",
    "intercity_bus": "bus",
    "bicycle": "bicycle",
    "personal_mobility": "bicycle",
}
TRANSPORT = re.compile(r"\b(?:public trans\w+|transit|transportation|travel mode\w*|commut\w*)\b", re.I)
DISTANCE = re.compile(
    r"\b(?:near ?by|close to (?:home|work|(?:his|her|their) \w+)|near (?:home|work|(?:his|her|their) \w+)|"
    r"(?:short|long)[- ](?:distance|trips?|travel)|far from|within reach|(?:his|her|their|the|local) neighbou?rhood)\b",
    re.I,
)
CLOCK = re.compile(
    r"\b\d{1,2}(?::\d\d)? ?(?:AM|PM|a\.m\.|p\.m\.|o'clock)|\b\d{1,2}:\d\d\b|\b(?:9|nine)[- ]to[- ](?:5|five)\b|"
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|several|few)[- ](?:hours?|minutes?)\b",
    re.I,
)
# "Gangnam-gu", "Jayang 4-dong", "Seongnam-si"; Seoul itself is known.
PLACE = re.compile(r"\b[A-Z][a-z]+(?: ?\d+(?:\.\d+)*)?(?:ga ?\d*)?-(?:gu|dong|si|do|gun|eup|myeon|ga)\b")
REGIONS = re.compile(r"\b(?:Gyeonggi|Incheon|Busan|Daegu|Daejeon|Gwangju|Ulsan|Sejong|Gangwon|Jeju)\b")
ALONE = re.compile(
    r"\b(?:liv(?:es?|ing|ed)|resid(?:es?|ing)) (?:alone|by (?:him|her|them)sel(?:f|ves)|on (?:his|her|their) own|independently)\b"
    r"|\b(?:single|one)[- ](?:person|member|adult) household\b"
    r"|\bhousehold (?:consists|is made up) of (?:just|only) (?:him|her|one)\b",
    re.I,
)
STOCK_INTEREST = re.compile(r"\b(?:gardening|reading|cooking|yoga|vintage)\b", re.I)
RAW_LABEL = re.compile(r"\b(?:eat_out|escort_care|not_working|office_worker|[a-z]+_[a-z]+)\b")
CJK = re.compile(r"[가-힣぀-ヿ㐀-鿿]")
LIST_ITEM = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+")


def system_prompt(call: int) -> str:
    text = PROMPTS.read_text(encoding="utf-8")
    return re.search(rf"^## Call {call}\n\n```text\n(.*?)\n```", text, re.M | re.S).group(1)


def fact_lines(demographics: dict[str, Any]) -> list[str]:
    """The survey facts in words. What the survey left blank is listed as not answered."""
    d = demographics
    lines = [
        f"- Gender: {d.get('gender', 'not answered')}",
        f"- Age: {d.get('age', 'not answered')}",
        f"- Occupation: {str(d.get('occupation', 'not answered')).replace('_', ' ')}",
        f"- Has a driving licence and can drive: {d.get('can_drive', 'not answered')}",
    ]
    household = d.get("household") or {}
    if "members" in household:
        lines.append(f"- Household members, the respondent included: {household['members']}")
        groups = [
            f"{household[key]} {label}"
            for key, label in (
                ("children_under_5", "aged under 5"),
                ("children_5_to_13", "aged 5-13"),
                ("teens_14_to_18", "aged 14-18"),
                ("adults_70_plus", "aged 70 or over"),
            )
            if key in household
        ]
        if groups:
            lines.append("- Of these, the respondent included: " + ", ".join(groups))
    else:
        lines.append("- Household: not answered (the question was skipped; this says nothing about the family)")
    for key, label in (("housing", "Housing"), ("monthly_income", "Monthly household income"), ("cars", "Household cars")):
        if key in household:
            lines.append(f"- {label}: {household[key]}")
    if "student" in d:
        lines.append(f"- Student at: {d['student']}")
    if "work" in d:
        lines.append(f"- Has a fixed workplace: {d['work'].get('fixed_workplace')}")
    return lines


def plain(activity: str) -> str:
    return {"eat_out": "eating out", "escort_care": "escorting or caring for somebody", "other": "another errand"}.get(
        activity, activity
    )


def call1_prompt(demographics: dict[str, Any], sequence: list[str]) -> str:
    day = " -> ".join(plain(activity) for activity in sequence)
    if sequence == ["home"]:
        day = "home (the person did not go out on this day)"
    return "\n".join(
        ["## Survey facts", *fact_lines(demographics), "", "## Activity types of one day, in order", day, "", "Write the five blocks."]
    )


def place_name(location: dict[str, Any]) -> str:
    names = (location.get("administrative_dong_name"), location.get("gu"), location.get("sido"))
    # Outside Seoul only the city or county is known to Student2.
    kept = names[:2] if str(location.get("sido") or "Seoul") == "Seoul" else names[1:]
    return ", ".join(str(name) for name in kept if name)


def clock(minutes: float) -> str:
    total = int(round(DAY_ORIGIN_MIN + minutes)) % 1440
    return f"{total // 60:02d}:{total % 60:02d}"


def call2_prompt(demographics: dict[str, Any], labels: dict[str, Any], target: dict[str, Any]) -> str:
    activities = target["activities"]
    lines = []
    for index, stay in enumerate(activities):
        where = f"{plain(stay['activity_type'])} in {place_name(stay['location'])}"
        if index:
            where = f"by {str(target['trip_modes'][index - 1]).replace('_', ' ')} to {where}"
        if len(activities) == 1:
            where += ", all day"
        elif index == 0:
            where += f", leaves at {clock(stay['start_time_min'] + stay['dwell_time_min'])}"
        elif index == len(activities) - 1:
            where += ", until the end of the day"
        else:
            where += f", stays {int(stay['dwell_time_min'])} minutes"
        lines.append(f"{index + 1}. {where}")
    persona = [f"{name.replace('_', ' ')}: {labels[name]}" for name in PERSONA_TEXTS]
    return "\n".join(
        ["## Survey facts", *fact_lines(demographics), "", "## Persona", *persona]
        + ["interests: " + ", ".join(labels["hobbies_and_interests_list"]), f"about the activities: {labels['reasoning1']}"]
        + ["", "## The day", *lines, "", "Write the block."]
    )


def parse(raw: str, names: tuple[str, ...]) -> dict[str, Any]:
    """The named XML blocks of a response that has exactly these, in this order."""
    pattern = r"\s*".join(rf"<{name}>\s*(?P<{name}>.*?)\s*</{name}>" for name in names)
    match = re.fullmatch(rf"\s*{pattern}\s*", raw, re.S)
    if not match:
        raise ValueError("the response must contain exactly the required XML blocks")
    values: dict[str, Any] = {name: html.unescape(text) for name, text in match.groupdict().items()}
    values = {name: re.sub(r"<!\[CDATA\[|\]\]>", "", text).strip() for name, text in values.items()}
    if "hobbies_and_interests_list" in values:
        hobbies = json.loads(values["hobbies_and_interests_list"])
        if not isinstance(hobbies, list) or not 1 <= len(hobbies) <= 5 or not all(isinstance(h, str) and h for h in hobbies):
            raise ValueError("hobbies_and_interests_list must be a JSON array of 1-5 strings")
        values["hobbies_and_interests_list"] = hobbies
    return values


def household_problems(text: str, demographics: dict[str, Any]) -> list[str]:
    """A household the survey describes must not be contradicted; an unknown one is free."""
    members = (demographics.get("household") or {}).get("members")
    found = ALONE.search(text)
    return [f'"{found[0]}": the household has {members} members'] if found and members and members > 1 else []


def text_problems(name: str, text: str, demographics: dict[str, Any], target: dict[str, Any]) -> list[str]:
    """What one text says that its call must not say."""
    problems = household_problems(text, demographics)
    if CJK.search(text):
        problems.append("it must be in English only")
    if name in CALL2:
        allowed = {MODE_GROUP[mode] for mode in target.get("trip_modes") or [] if mode in MODE_GROUP}
        unused = [found[0] for group, words in MODE_WORDS.items() if group not in allowed and (found := words.search(text))]
        problems += [f'"{word}": not a mode of this day' for word in unused]
        banned = [(PLACE, "a place name"), (REGIONS, "a place name"), (CLOCK, "a time or a duration")]
        return problems + [f'"{found[0]}": {what}' for words, what in banned if (found := words.search(text))]
    banned = [(words, "a travel mode") for words in MODE_WORDS.values()]
    banned += [(TRANSPORT, "how the person travels"), (DISTANCE, "a distance"), (CLOCK, "a time or a duration")]
    banned += [(PLACE, "a place name"), (REGIONS, "a place name"), (RAW_LABEL, "a raw label instead of plain words")]
    if name == "hobbies_and_interests_list":
        banned.append((STOCK_INTEREST, "an interest that fits everybody"))
    return problems + [f'"{found[0]}": {what}' for words, what in banned if (found := words.search(text))]


def as_texts(name: str, value: Any) -> list[str]:
    return value if isinstance(value, list) else [value]


def problems(labels: dict[str, Any], demographics: dict[str, Any], target: dict[str, Any]) -> dict[str, list[str]]:
    """block -> what is wrong with it; empty when every block passes."""
    found: dict[str, list[str]] = {}
    for name, value in labels.items():
        texts = as_texts(name, value)
        issues = [issue for text in texts for issue in text_problems(name, text, demographics, target)]
        if name in MAX_WORDS and len(value.split()) > MAX_WORDS[name]:
            issues.append(f"longer than {MAX_WORDS[name]} words")
        if name not in MAX_WORDS and any(len(text.split()) > 8 for text in texts):
            issues.append("an interest is longer than 8 words")
        if name.startswith("reasoning") and LIST_ITEM.search(value):
            issues.append("it must be flowing prose, not a list")
        if issues:
            found[name] = issues
    return found


def drop_sentences(labels: dict[str, Any], demographics: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """The labels without the sentences (interests) that fail; the last resort after the retries."""
    kept = {}
    for name, value in labels.items():
        parts = value if isinstance(value, list) else re.split(r"(?<=[.!?])\s+", value)
        passing = [part for part in parts if not text_problems(name, part, demographics, target)]
        kept[name] = passing if isinstance(value, list) else " ".join(passing)
    return kept
