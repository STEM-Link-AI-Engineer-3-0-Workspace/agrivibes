
import asyncio

from langchain_core.messages import AIMessage

from agrivibe.service.language.translator import (
    detect_language,
    translate_to_english,
    translate_to_sinhala,
)
from tests.fakes import ScriptedChatModel


def test_sinhala_message_is_translated_to_english():
    model = ScriptedChatModel(
        replies=[AIMessage(content="Does my paddy field need water?")]
    )

    result = asyncio.run(
        translate_to_english(model, "මගේ කුඹුරට වතුර අවශ්‍යද?")
    )

    assert result == "Does my paddy field need water?"
    assert model.calls == 1


def test_english_answer_is_translated_to_sinhala():
    model = ScriptedChatModel(
        replies=[AIMessage(content="ඔබේ කුඹුරට ජලය අවශ්‍යයි.")]
    )

    result = asyncio.run(
        translate_to_sinhala(model, "Your paddy field needs water.")
    )

    assert result == "ඔබේ කුඹුරට ජලය අවශ්‍යයි."
    assert model.calls == 1


def test_translation_prompt_includes_farming_glossary():
    model = ScriptedChatModel(
        replies=[AIMessage(content="The field needs fertilizer.")]
    )

    asyncio.run(
        translate_to_english(model, "කුඹුරට පොහොර අවශ්‍යයි")
    )

    prompt = model.received[0][0].content

    assert "paddy field" in prompt
    assert "fertilizer" in prompt
    assert "Preserve every numeric value exactly as written" in prompt


def test_language_detection_defaults_to_english():
    assert detect_language("Minneriya field needs rain") == "en"
    assert detect_language("12345") == "en"
