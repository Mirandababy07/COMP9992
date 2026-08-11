"""Normalize SASB industry labels for consistent grouping."""
from __future__ import annotations

from typing import Any

# Canonical SASB-style punctuation uses en dash (–), not " _ ".
_SASB_INDUSTRY_ALIASES = {
    "Oil & Gas _ Exploration & Production": "Oil & Gas – Exploration & Production",
    "Oil & Gas _ Refining & Marketing": "Oil & Gas – Refining & Marketing",
}


def clean_text(v: Any) -> str:
    return "" if v is None else str(v).strip()


def normalize_sasb_industry(value: Any) -> str:
    s = clean_text(value)
    return _SASB_INDUSTRY_ALIASES.get(s, s)
