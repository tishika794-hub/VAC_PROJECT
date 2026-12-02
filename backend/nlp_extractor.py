from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from .schemas import ParseNoteResponse


def _parse_deterministic(
    raw_note: str,
    known_features: dict[str, str],
    target_name: str = "outcome",
) -> ParseNoteResponse:
    """
    Deterministic multi-pattern NLP extractor for daily personal logs.
    Extracts continuous quantities (hours, scores, minutes, liters) and binary habits
    without requiring an external LLM key.
    """
    text = raw_note.lower().strip()
    features: dict[str, float] = {}
    tags: list[str] = []
    target_value: float | None = None

    # 1. Extract explicit target value if mentioned
    target_patterns = [
        r"(?:sleep\s*quality|quality|focus|energy|score|rating)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:/\s*10)?",
        r"(\d+(?:\.\d+)?)\s*/\s*10\s*(?:sleep|focus|energy|quality|migraine|pain)?",
        r"migraine(?:\s*severity|\s*pain)?\s*[:=]?\s*(\d+(?:\.\d+)?)",
    ]
    for pat in target_patterns:
        m = re.search(pat, text)
        if m:
            val = float(m.group(1))
            if 0 <= val <= 10:
                target_value = val
                break

    if target_value is None:
        if "migraine" in target_name.lower():
            if any(w in text for w in ["severe migraine", "terrible headache", "bad migraine"]):
                target_value = 8.0
            elif any(w in text for w in ["mild headache", "slight migraine", "light headache"]):
                target_value = 3.5
            elif any(w in text for w in ["no migraine", "no headache", "pain free", "headache free"]):
                target_value = 0.0
            elif "migraine" in text or "headache" in text:
                target_value = 6.0
        else:
            if any(w in text for w in ["slept great", "deep focus", "felt amazing", "high energy", "very productive"]):
                target_value = 8.5
            elif any(w in text for w in ["poor sleep", "groggy", "exhausted", "terrible sleep", "unfocused", "brain fog"]):
                target_value = 3.5

    # 2. Extract common continuous and binary habits tailored to known feature keys
    def _has_negation(snippet: str) -> bool:
        return any(neg in snippet for neg in ["no ", "not ", "without ", "skipped ", "avoided ", "0 "])

    # Sleep hours
    if "sleep_hours" in known_features or "sleep" in text:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours)\s*(?:of\s*)?sleep|slept\s*(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours)?", text)
        if m and "sleep_hours" in known_features:
            hrs = float(m.group(1) or m.group(2))
            features["sleep_hours"] = round(hrs, 2)
            tags.append(f"sleep_hours:{hrs}h")

    # Late caffeine
    if "late_caffeine" in known_features:
        m = re.search(r"(?:coffee|espresso|caffeine|matcha|tea)[^.,;]*(?:at\s*(\d{1,2})\s*(?:pm|am)?|late|evening|afternoon)", text)
        if m:
            hour = int(m.group(1)) if m.group(1) else 16
            if "am" in m.group(0) and hour < 12:
                features["late_caffeine"] = 0.0
            else:
                features["late_caffeine"] = 0.0 if _has_negation(m.group(0)) else 1.0
            tags.append(f"late_caffeine:{int(features['late_caffeine'])}")
        elif "no caffeine" in text or "no coffee" in text or "decaf" in text:
            features["late_caffeine"] = 0.0
            tags.append("late_caffeine:0")

    # Screen time / blue light after 10pm
    if "screen_mins_night" in known_features:
        m = re.search(r"(?:screen|phone|laptop|scrolling|netflix|doomscroll)[^.,;]*?(\d+)\s*(?:m|min|mins|minutes)", text)
        if m:
            mins = float(m.group(1))
            features["screen_mins_night"] = mins
            tags.append(f"screen_mins_night:{int(mins)}m")
        elif any(w in text for w in ["no screen", "phone away", "read a book"]):
            features["screen_mins_night"] = 10.0
            tags.append("screen_mins_night:10m")
        elif any(w in text for w in ["doomscroll", "late phone", "binged netflix", "screen late"]):
            features["screen_mins_night"] = 75.0
            tags.append("screen_mins_night:75m")

    # Stress level (1-5)
    if "stress_level" in known_features:
        m = re.search(r"stress(?:ed)?\s*(?:level)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:/\s*5)?", text)
        if m:
            val = min(5.0, max(1.0, float(m.group(1))))
            features["stress_level"] = val
            tags.append(f"stress_level:{val}/5")
        elif any(w in text for w in ["high stress", "super stressed", "deadline", "overwhelmed", "anxious"]):
            features["stress_level"] = 4.5
            tags.append("stress_level:4.5/5")
        elif any(w in text for w in ["calm", "relaxed", "low stress", "chill"]):
            features["stress_level"] = 1.5
            tags.append("stress_level:1.5/5")

    # Late dinner
    if "late_dinner" in known_features:
        if any(w in text for w in ["late dinner", "ate at 10", "ate at 11", "late meal", "midnight snack"]):
            features["late_dinner"] = 1.0
            tags.append("late_dinner:1")
        elif any(w in text for w in ["early dinner", "dinner at 6", "dinner at 7", "ate early"]):
            features["late_dinner"] = 0.0
            tags.append("late_dinner:0")

    # Exercise / walk minutes
    for feat_key in ["exercise_mins", "morning_walk_mins", "morning_sunlight_mins"]:
        if feat_key in known_features:
            if "sunlight" in feat_key:
                m = re.search(r"(?:sunlight|sun|outside|outdoor)[^.,;]*?(\d+)\s*(?:m|min|mins|minutes)", text)
            elif "walk" in feat_key:
                m = re.search(r"(?:walk|walked|stroll)[^.,;]*?(\d+)\s*(?:m|min|mins|minutes)", text)
            else:
                m = re.search(r"(?:workout|run|ran|gym|jog|exercise|yoga|walk)[^.,;]*?(\d+)\s*(?:m|min|mins|minutes)", text)
            if m:
                mins = float(m.group(1))
                features[feat_key] = mins
                tags.append(f"{feat_key}:{int(mins)}m")

    # Hydration liters
    if "water_liters" in known_features:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:l|liter|liters|litres)\s*(?:of\s*)?(?:water)?", text)
        if m:
            liters = float(m.group(1))
            features["water_liters"] = liters
            tags.append(f"water_liters:{liters}L")
        elif any(w in text for w in ["dehydrated", "barely drank water", "forgot water"]):
            features["water_liters"] = 0.9
            tags.append("water_liters:0.9L")

    # Skipped meal
    if "skipped_meal" in known_features:
        if any(w in text for w in ["skipped lunch", "skipped breakfast", "missed lunch", "fasted"]):
            features["skipped_meal"] = 1.0
            tags.append("skipped_meal:1")
        elif any(w in text for w in ["ate lunch", "regular meals", "full meals"]):
            features["skipped_meal"] = 0.0
            tags.append("skipped_meal:0")

    # Generic fallback matcher for any custom feature keys mentioned directly (e.g., "meditation=20")
    for fname in known_features:
        if fname in features:
            continue
        clean_name = fname.replace("_", "[_ ]")
        m = re.search(rf"{clean_name}\s*[:=]\s*(\d+(?:\.\d+)?)", text)
        if m:
            val = float(m.group(1))
            features[fname] = val
            tags.append(f"{fname}:{val}")

    confidence = min(0.95, 0.45 + 0.12 * len(features)) if features or target_value is not None else 0.25
    return ParseNoteResponse(
        target_value=target_value,
        features=features,
        extracted_tags=tags,
        parser_mode="deterministic_nlp",
        confidence=round(confidence, 2),
    )


async def parse_daily_note(
    raw_note: str,
    known_features: dict[str, str],
    target_name: str,
    api_key: str | None = None,
) -> ParseNoteResponse:
    """
    Uses Gemini REST API if a key is provided (via argument or GEMINI_API_KEY env),
    falling back gracefully to the deterministic structured extractor.
    """
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        return _parse_deterministic(raw_note, known_features, target_name)

    prompt = (
        "Extract structured numerical daily log values from the user's note.\n"
        f"Target metric: {target_name}\n"
        f"Known habit feature keys and descriptions: {json.dumps(known_features)}\n"
        "Return ONLY valid JSON with keys: "
        '{"target_value": number_or_null, "features": {feature_key: number}}. '
        "Only include features clearly stated or strongly implied; use 1/0 for binary habits.\n"
        f"Note: {raw_note}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
    payload: dict[str, Any] = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text_out = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text_out)
            cleaned_feats = {
                k: float(v)
                for k, v in (parsed.get("features") or {}).items()
                if k in known_features and v is not None
            }
            tags = [f"{k}:{v}" for k, v in cleaned_feats.items()]
            t_val = parsed.get("target_value")
            return ParseNoteResponse(
                target_value=float(t_val) if t_val is not None else None,
                features=cleaned_feats,
                extracted_tags=tags,
                parser_mode="llm_structured",
                confidence=0.92,
            )
    except Exception:
        return _parse_deterministic(raw_note, known_features, target_name)
