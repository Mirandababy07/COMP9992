"""Euler-style non-Hippo retriever (keyword + semantic) for COMP9991."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import requests

from .models import ReportContent

_NOISE_KW = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "with",
        "this",
        "that",
        "from",
        "has",
        "not",
        "any",
        "may",
        "per",
        "all",
        "can",
        "disclosure",
        "metric",
        "topic",
        "report",
        "company",
        "related",
        "including",
        "other",
    }
)


def _cos(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def _item_keywords(chunk: list[dict[str, Any]]) -> list[str]:
    import re

    bag: set[str] = set()
    for it in chunk:
        parts: list[str] = []
        for k in ("Metric", "Topic", "Code", "Type", "Framework", "Category"):
            v = it.get(k)
            if v:
                parts.append(str(v).lower())
        blob = " ".join(parts)
        for tok in re.findall(r"[a-z][a-z0-9]{2,}", blob):
            if len(tok) > 42 or tok in _NOISE_KW:
                continue
            bag.add(tok)
    return list(bag)[:120]


class EulerNonHippoRetriever:
    """Keyword + embedding segment retrieval without HippoRAG."""

    def __init__(self, report: ReportContent, *, cache_dir: Path | None = None):
        self.report = report
        self._seg_emb: dict[str, list[float]] = {}
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._cache_loaded_model: str | None = None
        self._cache_dirty = False

    def _segments(self) -> list[Any]:
        return list(getattr(self.report.document_content, "segments", []) or [])

    def _cache_file(self, embed_model: str) -> Path | None:
        if self._cache_dir is None:
            return None
        did = str(getattr(self.report, "document_id", "") or "unknown")
        safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", (embed_model or "unknown")).strip("_") or "unknown"
        safe_doc = re.sub(r"[^A-Za-z0-9._-]+", "_", did).strip("_") or "unknown"
        return self._cache_dir / f"{safe_doc}__{safe_model}.json"

    def _load_cache_if_needed(self, embed_model: str) -> None:
        if self._cache_loaded_model == embed_model:
            return
        self._cache_loaded_model = embed_model
        f = self._cache_file(embed_model)
        if f is None or not f.exists():
            return
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
            data = obj.get("seg_emb") if isinstance(obj, dict) else None
            if isinstance(data, dict):
                for sid, emb in data.items():
                    if isinstance(sid, str) and isinstance(emb, list):
                        try:
                            self._seg_emb[sid] = [float(x) for x in emb]
                        except Exception:
                            continue
        except Exception:
            return

    def _flush_cache(self, embed_model: str) -> None:
        if not self._cache_dirty:
            return
        f = self._cache_file(embed_model)
        if f is None:
            return
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            payload = {"document_id": str(getattr(self.report, "document_id", "")), "embed_model": embed_model, "seg_emb": self._seg_emb}
            f.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            self._cache_dirty = False
        except Exception:
            return

    def _embed_many(self, texts: list[str], *, api_key: str, embed_url: str, embed_model: str) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        out: list[list[float]] = []
        # DashScope-compatible embedding endpoint may limit batch size to <=10.
        batch_size = 10
        n_batches = (len(texts) + batch_size - 1) // batch_size
        if n_batches > 1:
            print(f"[non-hippo] embedding API: {len(texts)} texts, {n_batches} batches (no output until each HTTP returns)", flush=True)
        for bi, i in enumerate(range(0, len(texts), batch_size)):
            batch = texts[i : i + batch_size]
            if n_batches > 1 and (bi % 5 == 0 or bi == n_batches - 1):
                print(f"[non-hippo] embedding batch {bi + 1}/{n_batches} ...", flush=True)
            payload = {"model": embed_model, "input": batch}
            r = requests.post(embed_url, headers=headers, json=payload, timeout=180)
            body = (r.text or "")[:800]
            if r.status_code != 200:
                raise RuntimeError(f"EMBED_HTTP_{r.status_code}:{body}")
            obj = r.json()
            data = obj.get("data") if isinstance(obj, dict) else None
            if not isinstance(data, list):
                out.extend([[] for _ in batch])
                continue
            for row in data:
                emb = row.get("embedding") if isinstance(row, dict) else None
                out.append([float(x) for x in emb] if isinstance(emb, list) else [])
        return out

    def _ensure_segment_embeddings(self, *, api_key: str, embed_url: str, embed_model: str) -> None:
        self._load_cache_if_needed(embed_model)
        missing_ids: list[str] = []
        missing_texts: list[str] = []
        for s in self._segments():
            sid = str(getattr(s, "segment_id", ""))
            if not sid or sid in self._seg_emb:
                continue
            txt = (getattr(s, "content", "") or "").strip()
            if not txt:
                continue
            missing_ids.append(sid)
            missing_texts.append(txt[:8000])
        if not missing_ids:
            return
        embs = self._embed_many(missing_texts, api_key=api_key, embed_url=embed_url, embed_model=embed_model)
        for sid, emb in zip(missing_ids, embs):
            if emb:
                self._seg_emb[sid] = emb
                self._cache_dirty = True
        self._flush_cache(embed_model)

    def retrieve_segment_ids(
        self,
        chunk: list[dict[str, Any]],
        *,
        api_key: str,
        embed_url: str,
        embed_model: str,
        top_k: int = 12,
        semantic_top_n: int = 24,
        pool_size: int | None = None,
        query_override: str | None = None,
    ) -> list[str]:
        segs = self._segments()
        if not segs:
            return []

        limit = int(pool_size) if pool_size is not None else int(top_k)
        limit = max(1, limit)
        sem_cap = max(limit, semantic_top_n)

        kws = _item_keywords(chunk)
        kw_scored: list[tuple[str, int]] = []
        for s in segs:
            sid = str(getattr(s, "segment_id", ""))
            txt = (getattr(s, "content", "") or "").lower()
            if not sid or not txt:
                continue
            score = sum(min(txt.count(k), 3) for k in kws) if kws else 0
            if score > 0:
                kw_scored.append((sid, score))
        kw_scored.sort(key=lambda x: -x[1])

        self._ensure_segment_embeddings(api_key=api_key, embed_url=embed_url, embed_model=embed_model)
        if query_override and str(query_override).strip():
            qtext = str(query_override).strip()[:2000]
        else:
            query_parts: list[str] = []
            for it in chunk[:8]:
                for k in ("Metric", "Topic", "Code", "Type"):
                    v = it.get(k)
                    if v:
                        query_parts.append(str(v))
            qtext = " ".join(query_parts)[:1200].strip() or "ESG disclosure metrics"
        q_embs = self._embed_many([qtext], api_key=api_key, embed_url=embed_url, embed_model=embed_model)
        q_emb = q_embs[0] if q_embs else []

        sem_scored: list[tuple[str, float]] = []
        if q_emb:
            for s in segs:
                sid = str(getattr(s, "segment_id", ""))
                emb = self._seg_emb.get(sid)
                if not emb:
                    continue
                sem_scored.append((sid, _cos(q_emb, emb)))
            sem_scored.sort(key=lambda x: -x[1])

        seen: set[str] = set()
        out: list[str] = []
        kw_quota = max(1, min(top_k, max(1, limit // 2)))
        for sid, _ in kw_scored[: max(limit, top_k)]:
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
            if len(out) >= kw_quota:
                break
        for sid, _ in sem_scored[: max(1, sem_cap)]:
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
            if len(out) >= limit:
                break
        return out[:limit]
