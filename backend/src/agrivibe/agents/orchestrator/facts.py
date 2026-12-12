"""Case 4: deciding whether a fact was really stated by the farmer, before it is saved.

The model proposes facts. Code then checks, deterministically, that each one is in the farmer's latest
message: a place word of the field, the variety ignoring spacing, the day and month of the sowing date.
A fact the model inferred or guessed (a variety from the field's records, a date it worked out) is not in
the message, so it is rejected and the orchestrator is told to ask instead.

Dates: the model passes the date as the farmer wrote it ("10 October"). Code turns it into an ISO date and
adds the year itself (this year, or last year if that day has not come yet), so the model never invents a
year. The first eval run showed it did: "sown on 10 October" was saved as 2025 in one run and 2026 in another.

Deliberately simple string checks: cheap, explainable and testable. Known limit: a fact stated in an
earlier message of the thread, or a relative date ("sown last Monday"), is not accepted.
"""

import re
from datetime import date, datetime
from zoneinfo import ZoneInfo

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?:,?\s+(\d{4}))?"


def normalise(text: str) -> str:
    """Lower case, every run of non-alphanumeric characters made one space."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.lower()).split())


def squash(text: str) -> str:
    """Lower case with every non-alphanumeric character removed: "BG 300" and "bg-300" both become "bg300"."""
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def field_stated(field_id: str, message: str) -> bool:
    """True when a place word of the field is in the message: SL-PADDY-KALA-WEWA matches "rent one in Kala Wewa"."""
    words = [w for w in normalise(field_id).split() if w not in {"sl", "paddy", "field"} and len(w) >= 3]
    said = normalise(message).split()
    return bool(words) and any(w in said for w in words)


def variety_stated(variety: str, message: str) -> bool:
    """True when the variety, ignoring case and spacing, is in the message."""
    return bool(squash(variety)) and squash(variety) in squash(message)


def _with_year(day: int, month: int, year: int | None, today: date) -> date | None:
    """The date; without a year, the most recent one: this year, or last year if that day is still ahead."""
    try:
        if year is not None:
            return date(year, month, day)
        guess = date(today.year, month, day)
        return guess if guess <= today else date(today.year - 1, month, day)
    except ValueError:  # 31 February and the like
        return None


def parse_date(value: str, today: date | None = None) -> date | None:
    """A sowing date as the farmer wrote it, or as YYYY-MM-DD. None when it is not a date.

    Accepts "10 October", "10th Oct 2026", "October 10", "10/10" and "10/10/2026" (day first, as in Sri Lanka).
    """
    today = today or datetime.now(ZoneInfo("Asia/Colombo")).date()  # the farmers' calendar, not the server's
    text = value.strip().lower()
    try:
        return date.fromisoformat(text)
    except ValueError:
        pass
    month_of = {m[:3]: i + 1 for i, m in enumerate(MONTHS)}
    if m := re.fullmatch(rf"{_DAY}\s+(?:of\s+)?{_MONTH}{_YEAR}", text):
        day, month, year = int(m[1]), month_of[m[2][:3]], m[3]
    elif m := re.fullmatch(rf"{_MONTH}\s+{_DAY}{_YEAR}", text):
        day, month, year = int(m[2]), month_of[m[1][:3]], m[3]
    elif m := re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{4}))?", text):
        day, month, year = int(m[1]), int(m[2]), m[3]
    else:
        return None
    if not 1 <= month <= 12:
        return None
    return _with_year(day, month, int(year) if year else None, today)


def date_stated(iso_date: str, message: str) -> bool:
    """True when the message has the date's day and its month (by name, short name or number)."""
    try:
        day = date.fromisoformat(iso_date)
    except ValueError:
        return False
    words = normalise(message).split()
    month = MONTHS[day.month - 1]
    month_words = {month, month[:3], str(day.month), f"{day.month:02d}"} | ({"sept"} if day.month == 9 else set())
    has_month = any(w in month_words for w in words)
    has_day = any(w in {str(day.day), f"{day.day:02d}", f"{day.day}st", f"{day.day}nd", f"{day.day}rd",
                        f"{day.day}th"} for w in words)
    return has_day and has_month


def check_facts(
    facts: dict[str, str], message: str, today: date | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """Splits proposed facts into the ones the farmer stated and the ones rejected, with the reason.

    Args:
        facts: The facts the model wants to save, by name (field_id, variety, sowing_date).
        message: The farmer's latest message: the only text a fact may come from.
        today: The date the year of a sowing date is worked out from. Today when None.

    Returns:
        (accepted, rejected): accepted facts by name (sowing_date as YYYY-MM-DD), and rejected ones with the reason.
    """
    accepted, rejected = {}, {}
    for name, value in facts.items():
        value = value.strip()
        if name == "sowing_date":
            parsed = parse_date(value, today)
            if parsed is None:
                rejected[name] = "not a date"
                continue
            value = parsed.isoformat()
        stated = {"field_id": field_stated, "variety": variety_stated, "sowing_date": date_stated}[name]
        if stated(value, message):
            accepted[name] = value
        else:
            rejected[name] = "the farmer's message does not state it"
    return accepted, rejected
