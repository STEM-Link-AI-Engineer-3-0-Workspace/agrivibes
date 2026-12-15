
import re

FIELD_ID_PATTERN = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+){2,}\b")

NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?![A-Za-z0-9])"
)


def extract_numbers(text: str) -> set[str]:
    """Extract numeric values from text."""
    return set(NUMBER_PATTERN.findall(text))


def extract_field_ids(text: str) -> set[str]:
    """Extract field identifiers from text."""
    return set(FIELD_ID_PATTERN.findall(text))


def validate_translation(
    english_answer: str,
    translated_answer: str,
    original_message: str = "",
) -> bool:
    """Check that answer numbers and field IDs survive translation."""

    required_numbers = (
        extract_numbers(english_answer)
        | extract_numbers(original_message)
    )

    required_field_ids = (
        extract_field_ids(english_answer)
        | extract_field_ids(original_message)
    )

    translated_numbers = extract_numbers(translated_answer)
    translated_field_ids = extract_field_ids(translated_answer)

    numbers_preserved = required_numbers.issubset(translated_numbers)
    field_ids_preserved = required_field_ids.issubset(translated_field_ids)

    return numbers_preserved and field_ids_preserved
