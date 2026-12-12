"""Index the three sample PDFs into FieldOracle (POST /documents), from inside the backend container.

Only the frontend is published by compose.yaml, so run this inside the backend container:

    docker compose cp backend/samples backend:/tmp/samples
    docker compose cp backend/scripts/index_samples.py backend:/tmp/index_samples.py
    docker compose exec backend python /tmp/index_samples.py

Safe to re-run: chunk ids come from the file's bytes, so a second upload overwrites
instead of duplicating (the Pinecone record count does not change).
"""

import json
import sys
import urllib.request
import uuid
from pathlib import Path

API = "http://127.0.0.1:8000/documents"
SAMPLES = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/samples")
DOCUMENTS = [
    ("paddy_cultivation_guide.pdf", "cultivation_guide"),
    ("fertiliser_subsidy_circular_2026.pdf", "policy"),
    ("minneriya_field_records_2026.pdf", "farm_record"),
]


def upload(path: Path, category: str) -> dict:
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"category\"\r\n\r\n{category}\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
        "Content-Type: application/pdf\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        API, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())


for name, category in DOCUMENTS:
    print(f"{name} ({category}) ->", upload(SAMPLES / name, category))
