from agrivibe.service.language.validation import validate_translation


def test_valid_translation_preserves_numbers_and_field_ids():
    english = "Apply 20 kg of fertilizer to SL-PADDY-MINNERIYA."
    sinhala = "SL-PADDY-MINNERIYA සඳහා පොහොර 20 kg යොදන්න."

    assert validate_translation(english, sinhala)


def test_translation_fails_when_number_is_missing():
    english = "Rainfall was 20 mm."
    sinhala = "වර්ෂාපතනය mm විය."

    assert not validate_translation(english, sinhala)


def test_translation_fails_when_number_is_changed():
    english = "Apply 20 kg of fertilizer."
    sinhala = "පොහොර 25 kg යොදන්න."

    assert not validate_translation(english, sinhala)


def test_translation_fails_when_field_id_is_missing():
    english = "Check SL-PADDY-MINNERIYA."
    sinhala = "ඔබේ කුඹුර පරීක්ෂා කරන්න."

    assert not validate_translation(english, sinhala)


def test_translation_passes_when_multiple_values_are_preserved():
    english = "Apply 20 kg fertilizer after 7 days to SL-PADDY-MINNERIYA."
    sinhala = "දින 7කට පසු SL-PADDY-MINNERIYA සඳහා පොහොර 20 kg යොදන්න."

    assert validate_translation(english, sinhala)


def test_complete_date_is_protected():
    from agrivibe.service.language.translator import (
        protect_tokens,
        restore_tokens,
    )

    original = "The field was sown on 2 October 2026."

    protected, tokens = protect_tokens(original)

    assert "2 October 2026" not in protected

    restored = restore_tokens(protected, tokens)

    assert "2 October 2026" in restored