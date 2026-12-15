
import re
import unicodedata
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agrivibe.service.language.glossary import SINHALA_GLOSSARY
from agrivibe.service.language.validation import (
    FIELD_ID_PATTERN,
    NUMBER_PATTERN,
)

Language = Literal["en", "si"]


DATE_PATTERN = re.compile(
    r"\b\d{1,2}\s+"
    r"(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)"
    r"\s+\d{4}\b",
    re.IGNORECASE,
)

CITATION_PATTERN = re.compile(r"\[[A-Za-z0-9._-]+\]")

NUMBER_TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"\d+(?:[.,]\d+)*"
    r"(?![A-Za-z0-9_])"
)

PROTECTED_TOKEN_PATTERN = re.compile(
    rf"{DATE_PATTERN.pattern}|"
    rf"{CITATION_PATTERN.pattern}|"
    rf"{NUMBER_PATTERN.pattern}|"
    rf"{FIELD_ID_PATTERN.pattern}",
    re.IGNORECASE,
)


def protect_tokens(message: str) -> tuple[str, dict[str, str]]:
    """Protect dates, citations, numbers, and field IDs."""

    protected: dict[str, str] = {}

    def replace(match: re.Match) -> str:
        placeholder = f"__PROTECTED_{len(protected)}__"
        protected[placeholder] = match.group(0)
        return placeholder

    # Protect complete dates and citations first.
    protected_message = re.sub(
        rf"{DATE_PATTERN.pattern}|{CITATION_PATTERN.pattern}",
        replace,
        message,
        flags=re.IGNORECASE,
    )

    # Protect standalone numbers next.
    protected_message = NUMBER_TOKEN_PATTERN.sub(
        replace,
        protected_message,
    )

    # Protect field IDs last.
    protected_message = FIELD_ID_PATTERN.sub(
        replace,
        protected_message,
    )

    return protected_message, protected


def restore_tokens(
    translated: str,
    protected: dict[str, str],
) -> str:
    """Restore tokens only when every placeholder appears exactly once."""

    for placeholder in protected:
        if translated.count(placeholder) != 1:
            raise ValueError(
                f"Translation did not preserve token "
                f"{placeholder} exactly once."
            )

    for placeholder, original in protected.items():
        translated = translated.replace(placeholder, original)

    return translated


def _restore_input_tokens(
    translated: str,
    protected: dict[str, str],
) -> str:
    """Recover missing field IDs, but reject missing numeric information."""

    missing_field_ids: list[str] = []

    for placeholder, original in protected.items():
        count = translated.count(placeholder)

        if count == 1:
            translated = translated.replace(placeholder, original)
            continue

        translated = translated.replace(placeholder, "")

        if original in translated:
            continue

        if FIELD_ID_PATTERN.fullmatch(original):
            missing_field_ids.append(original)
            continue

        raise ValueError(
            f"Input translation did not preserve protected value: "
            f"{original}"
        )

    if missing_field_ids:
        references = ", ".join(dict.fromkeys(missing_field_ids))
        translated = (
            translated.rstrip()
            + f"\n\nField reference: {references}."
        )

    return translated.strip()


def detect_language(message: str) -> Language:
    """Detect Sinhala using Unicode script detection."""

    sinhala_count = 0
    letter_count = 0

    for character in message:
        if not character.isalpha():
            continue

        letter_count += 1

        if "SINHALA" in unicodedata.name(character, ""):
            sinhala_count += 1

    if letter_count == 0:
        return "en"

    if sinhala_count / letter_count >= 0.3:
        return "si"

    return "en"


async def _translate(
    model: BaseChatModel,
    message: str,
    source_language: str,
    target_language: str,
) -> str:
    """Translate complete text while preserving protected values."""

    glossary = "\n".join(
        f"- {sinhala}: {english}"
        for sinhala, english in SINHALA_GLOSSARY.items()
    )

    protected_message, protected_tokens = protect_tokens(message)

    prompt = f"""
You are a precise professional agricultural translator for AgriVibe,
an agricultural assistant serving farmers in Sri Lanka.

Translate the complete input from {source_language} to {target_language}.

Agricultural glossary:
{glossary}

STRICT PRESERVATION REQUIREMENTS:

1. Preserve every numeric value exactly as written.
2. Preserve decimals, percentages, dates, quantities, and measurements.
3. Preserve units exactly, including mm, kg, hectares, days, hours, and %.
4. Preserve field IDs and technical identifiers character-for-character.
5. Preserve evidence references and citation IDs exactly.
6. Never omit, simplify, round, convert, or replace numerical information.
7. Do not translate identifiers, field codes, units, or citation IDs.
8. Translate all surrounding explanatory text naturally and completely.
9. Preserve the original meaning, recommendations, warnings, and farming context.
10. Do not add explanations or unsupported information.

PLACEHOLDER REQUIREMENTS:

The input may contain placeholders such as __PROTECTED_0__.

- Keep every placeholder exactly as provided.
- Do not translate, modify, remove, duplicate, or reorder placeholders.
- Include each placeholder exactly once.

Return only the complete translated text.
"""

    response = await model.ainvoke(
        [
            SystemMessage(content=prompt),
            HumanMessage(content=protected_message),
        ]
    )

    if isinstance(response.content, str):
        translated = response.content.strip()

    elif isinstance(response.content, list):
        translated = "".join(
            block["text"]
            for block in response.content
            if (isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str))
        ).strip()

    else:
        raise TypeError(
            "Translation model returned non-text content."
        )

    if not translated:
        raise ValueError(
            "Translation model returned empty text."
        )

    if target_language == "English":
        return _restore_input_tokens(
            translated,
            protected_tokens,
        )

    return restore_tokens(
        translated,
        protected_tokens,
    )


async def translate_to_english(
    model: BaseChatModel,
    message: str,
) -> str:
    """Translate a farmer's Sinhala message into English."""

    return await _translate(
        model=model,
        message=message,
        source_language="Sinhala",
        target_language="English",
    )


async def translate_to_sinhala(
    model: BaseChatModel,
    message: str,
) -> str:
    """Translate AgriVibe's English answer into Sinhala."""

    return await _translate(
        model=model,
        message=message,
        source_language="English",
        target_language="Sinhala",
    )
