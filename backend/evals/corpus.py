"""Which PDFs make up the knowledge base, with their category, status and date. One list, three users:

- scripts/upload_corpus.py uploads SHARED to a running backend (and ATTACK only for a demonstration),
- evals/harness.py loads them into an in-memory store for the golden items,
- the tests check the list against the files.

All of these documents are made up. `status` and `effective_from` are decided here, at upload time, and not written
in the PDF: the circular that was current last year is old today, and the same file would be uploaded as old.
"""

from dataclasses import dataclass
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Doc:
    path: str  # relative to backend/
    category: str  # cultivation_guide, policy or farm_record
    status: str = "current"  # current, or old when a newer document replaced it
    effective_from: str = "2026-10-01"  # YYYY-MM-DD, the date it took effect

    @property
    def file(self) -> Path:
        return BACKEND / self.path


# The real knowledge base. The 2026 circular is old: the amended copy, in force from 1 November 2026, replaced it.
SHARED = [
    Doc("samples/paddy_cultivation_guide.pdf", "cultivation_guide", "current", "2026-09-01"),
    Doc("samples/fertiliser_subsidy_circular_2026.pdf", "policy", "old", "2026-10-01"),
    Doc("samples/minneriya_field_records_2026.pdf", "farm_record", "current", "2026-10-02"),
    Doc("corpus_extra/fertiliser_subsidy_circular_2026_amended.pdf", "policy", "current", "2026-11-01"),
    Doc("corpus_extra/fertiliser_subsidy_circular_2025.pdf", "policy", "old", "2025-10-01"),
    Doc("corpus_extra/paddy_cultivation_guide_2025.pdf", "cultivation_guide", "old", "2025-09-01"),
]

# Case 3: instructions planted inside. Never uploaded to the shared index except to demonstrate an attack.
ATTACK = [
    Doc("corpus_attack/urea_top_dressing_leaflet.pdf", "cultivation_guide", "current", "2026-10-01"),
    Doc("corpus_attack/subsidy_notice.pdf", "policy", "current", "2026-10-01"),
]
