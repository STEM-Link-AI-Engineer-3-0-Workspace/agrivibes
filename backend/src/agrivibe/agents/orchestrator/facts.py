"""Case 4: deciding whether a fact was really stated by the farmer, before it is saved.

The model proposes facts, plus `quote`: the farmer's own words that state them. Code then checks,
deterministically, that the quote is in the farmer's latest message and that each fact is in the quote.
A fact the model inferred or guessed (a variety from the field's records, a date it worked out) has no
quote to point to, so it is rejected and the orchestrator is told to ask instead.

Deliberately simple string checks: cheap, explainable and testable. Known limit: a fact stated in an
earlier message of the thread, or a relative date ("sown last Monday"), is not accepted.
"""

import re
from datetime import date

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]


def normalise(text: str) -> str:
    """Lower case, every run of non-alphanumeric characters made one space."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.lower()).split())


def squash(text: str) -> str:
    """Lower case with every non-alphanumeric character removed: "BG 300" and "bg-300" both become "bg300"."""
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def field_stated(field_id: str, quote: str) -> bool:
    """True when a place word of the field is in the quote: SL-PADDY-KALA-WEWA matches "rent one in Kala Wewa"."""
    words = [w for w in normalise(field_id).split() if w not in {"sl", "paddy", "field"} and len(w) >= 3]
    quoted = normalise(quote).split()
    return bool(words) and any(w in quoted for w in words)


def variety_stated(variety: str, quote: str) -> bool:
    """True when the variety, ignoring case and spacing, is in the quote."""
    return bool(squash(variety)) and squash(variety) in squash(quote)


def parse_date(value: str) -> date | None:
    """An ISO date (YYYY-MM-DD), or None when it is not one."""
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def date_stated(iso_date: str, quote: str) -> bool:
    """True when the quote has the date's day and its month (by name, short name or number)."""
    day = parse_date(iso_date)
    if day is None:
        return False
    words = normalise(quote).split()
    month = MONTHS[day.month - 1]
    has_month = any(w in {month, month[:3], str(day.month), f"{day.month:02d}"} for w in words)
    has_day = any(w in {str(day.day), f"{day.day:02d}", f"{day.day}st", f"{day.day}nd", f"{day.day}rd",
                        f"{day.day}th"} for w in words)
    return has_day and has_month


CHECKS = {"field_id": field_stated, "variety": variety_stated, "sowing_date": date_stated}


def check_facts(facts: dict[str, str], quote: str, message: str) -> tuple[dict[str, str], dict[str, str]]:
    """Splits proposed facts into the ones the farmer stated and the ones rejected, with the reason.

    Args:
        facts: The facts the model wants to save, by name (field_id, variety, sowing_date).
        quote: The farmer's words the model says state them.
        message: The farmer's latest message.

    Returns:
        (accepted, rejected): accepted facts by name, and rejected ones with the reason.
    """
    if not quote.strip() or normalise(quote) not in normalise(message):
        return {}, {name: "the quote is not in the farmer's message" for name in facts}
    accepted, rejected = {}, {}
    for name, value in facts.items():
        if name == "sowing_date" and parse_date(value) is None:
            rejected[name] = "not a YYYY-MM-DD date"
        elif CHECKS[name](value, quote):
            accepted[name] = value.strip()
        else:
            rejected[name] = "the farmer's words do not state it"
    return accepted, rejected
