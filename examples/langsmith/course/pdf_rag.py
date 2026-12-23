"""Chapter 75: authorized PDF upload, temp cleanup and per-thread indexes."""

from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path

MAX_BYTES = 20_000
ALLOWED_SUFFIX = ".pdf"


def write_fixture_pdf(path: Path, text: str) -> None:
    """Write a tiny original PDF whose text stream contains the teaching sentence."""
    stream = f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    parts = [b"%PDF-1.1\n"]
    offsets = [0]
    for index, body in enumerate(objects, start=1):
        offsets.append(sum(len(part) for part in parts))
        parts.append(f"{index} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref = sum(len(part) for part in parts)
    parts.append(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    parts.append(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        parts.append(f"{offset:010d} 00000 n \n".encode("ascii"))
    parts.append(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(b"".join(parts))


def extract_pdf_text(data: bytes) -> str:
    if not data.startswith(b"%PDF"):
        raise ValueError("not a pdf")
    matches = re.findall(rb"\((.*?)\)\s*Tj", data)
    if not matches:
        raise ValueError("no extractable text")
    return " ".join(match.decode("latin-1") for match in matches)


class DocumentRegistry:
    def __init__(self) -> None:
        self.owners: dict[str, str] = {}
        self.indexes: dict[tuple[str, str, str], dict] = {}
        self.temp_paths: list[Path] = []

    def own(self, thread_id: str, user: str) -> None:
        self.owners[thread_id] = user

    def ingest(self, user: str, thread_id: str, filename: str, data: bytes) -> dict:
        if self.owners.get(thread_id) != user:
            raise PermissionError("upload requires an owned thread")
        if Path(filename).name != filename or ".." in filename or not filename.endswith(ALLOWED_SUFFIX):
            raise ValueError("unsafe filename")
        if len(data) > MAX_BYTES:
            raise ValueError("file too large")
        digest = hashlib.sha256(data).hexdigest()
        key = (user, thread_id, digest)
        if key in self.indexes:
            return {**self.indexes[key], "duplicate": True}
        tmp = tempfile.NamedTemporaryFile(prefix="campusx-", suffix=".pdf", delete=False)
        path = Path(tmp.name)
        self.temp_paths.append(path)
        try:
            tmp.write(data)
            tmp.close()
            text = extract_pdf_text(path.read_bytes())
            record = {
                "doc_id": digest[:12],
                "digest": digest,
                "text": text,
                "source_id": f"{thread_id}:{digest[:12]}",
                "duplicate": False,
            }
            self.indexes[key] = record
            return record
        finally:
            if path.exists():
                path.unlink()

    def retrieve(self, user: str, thread_id: str, query: str) -> dict:
        if self.owners.get(thread_id) != user:
            raise PermissionError("retrieval requires an owned thread")
        hits = [
            record
            for (owner, thread, _digest), record in self.indexes.items()
            if owner == user and thread == thread_id and any(word in record["text"].lower() for word in query.lower().split() if len(word) > 3)
        ]
        if not hits:
            return {"answer": "Insufficient evidence.", "citations": []}
        chosen = hits[0]
        return {"answer": chosen["text"], "citations": [chosen["source_id"]]}
