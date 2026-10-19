"""Strict output parsing. Failures become UNKNOWN, never a silent default."""
from __future__ import annotations
import json
import re

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str):
    """Parse JSON from model output, tolerating code fences / surrounding prose.
    Returns None on failure (caller must treat None as an error state)."""
    t = _FENCE.sub("", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        s, e = t.find(open_c), t.rfind(close_c)
        if s != -1 and e > s:
            try:
                return json.loads(t[s:e + 1])
            except json.JSONDecodeError:
                continue
    return None


def parse_label(text: str, labels: list[str], default: str = "UNKNOWN") -> str:
    """Return the label the answer STARTS with (longest label wins, so
    'NOT SUPPORTED' is never read as 'SUPPORTED'). Otherwise `default`."""
    t = re.sub(r"[^A-Za-z ]", " ", text.strip().upper())
    t = re.sub(r"\s+", " ", t).strip()
    for lab in sorted(labels, key=len, reverse=True):
        if t == lab or t.startswith(lab + " "):
            return lab
    return default


class ParseError(Exception):
    """Model output could not be parsed into the expected structure."""
