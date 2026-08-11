"""Build ReportContent from pypdf-style page dict (same source as batch_parse load_pdf_page_texts)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .models import DocumentContent, ReportContent, TextSegment


def pdf_cache_file_id(pdf_path: Path) -> str:
    """Stable id for HippoRAG cache dir (per PDF path)."""
    p = Path(pdf_path).resolve()
    return hashlib.blake2b(str(p).encode("utf-8"), digest_size=16).hexdigest()


def pages_to_report_content(
    pdf_path: Path,
    pages: dict[int, str],
    *,
    document_id: str | None = None,
) -> ReportContent:
    """One TextSegment per page with text (segment_id P0001_S001 style)."""
    pdf_path = Path(pdf_path)
    did = document_id or pdf_cache_file_id(pdf_path)
    segs: list[TextSegment] = []
    for pn in sorted(pages.keys()):
        text = (pages.get(pn) or "").strip()
        if not text:
            continue
        sid = f"P{int(pn):04d}_S001"
        segs.append(
            TextSegment(segment_id=sid, content=text, page_number=int(pn), position_y=0.0)
        )
    md = "".join(f"\n## Page {s.page_number}\n\n{s.content}" for s in segs)
    dc = DocumentContent(
        document_id=did,
        file_path=str(pdf_path.resolve()),
        segments=segs,
        markdown_content=md,
    )
    return ReportContent(document_id=did, document_content=dc, embeddings=[])


def excerpt_from_segment_ids(report: ReportContent, ids: list[str], max_chars: int) -> str:
    """Concatenate segment bodies in retrieval order up to max_chars."""
    m = {s.segment_id: s for s in report.document_content.segments}
    n_pages = max((s.page_number for s in m.values()), default=0)
    parts: list[str] = []
    total = 0
    for sid in ids:
        s = m.get(sid)
        if not s:
            continue
        block = f"\n\n[PAGE {s.page_number}/{n_pages}]\n{s.content}"
        if total + len(block) > max_chars:
            remain = max_chars - total
            if remain > 200:
                # Safety: truncate on a natural boundary to avoid half-word evidence.
                piece = block[:remain]
                cut = -1
                for ch in ("\n", ".", ";", ":", ")", "]", " "):
                    i = piece.rfind(ch)
                    if i > cut:
                        cut = i
                if cut >= 120:
                    parts.append(piece[: cut + 1].rstrip())
            break
        parts.append(block)
        total += len(block)
    return "".join(parts).strip()


def format_evidence_pool(
    report: ReportContent,
    segment_ids: list[str],
    *,
    max_candidates: int,
    max_chars_per_snippet: int,
) -> tuple[str, list[tuple[str, str]]]:
    """
    Build a numbered candidate evidence pool (C1..Cn) with page boundaries.
    Returns (markdown_block, list of (candidate_label, segment_id)).
    """
    m = {s.segment_id: s for s in report.document_content.segments}
    n_pages = max((s.page_number for s in m.values()), default=0)
    lines: list[str] = [
        "### Candidate evidence pool",
        f"- Up to {max_candidates} segments; cite by id (e.g. C1) in your answer.",
        f"- Total report pages (approx): {n_pages}.",
        "",
    ]
    mapping: list[tuple[str, str]] = []
    seen: set[str] = set()
    n = 0
    for sid in segment_ids:
        if n >= max_candidates:
            break
        if sid in seen:
            continue
        seen.add(sid)
        s = m.get(sid)
        if not s or not (s.content or "").strip():
            continue
        n += 1
        label = f"C{n}"
        mapping.append((label, sid))
        body = (s.content or "").strip()
        if len(body) > max_chars_per_snippet:
            body = body[: max_chars_per_snippet] + "\n[…truncated…]"
        lines.append(f"#### {label} | page={s.page_number} | segment_id={s.segment_id}")
        lines.append(body)
        lines.append("")
    return "\n".join(lines).strip(), mapping
