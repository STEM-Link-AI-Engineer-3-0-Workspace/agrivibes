import pytest

from agrivibe.service.language.translator import detect_language


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Hello, how is my field?", "en"),
        ("මගේ කුඹුරට වතුර අවශ්‍යද?", "si"),
        ("මගේ Minneriya field එකට rain අවශ්‍යද?", "si"),
        ("Minneriya field needs rain", "en"),
        ("12345", "en"),
        ("", "en"),
    ],
)
def test_detect_language(message, expected):
    assert detect_language(message) == expected
