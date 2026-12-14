"""Lossless source loading and deterministic retrieval representations."""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from haystack import Document

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SNAPSHOT = ROOT / "data/o2-stores-2026-12-06.json"
SOURCE_URL = "https://www.o2.cz/servis/prodejny-export/export.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", html.unescape(text).casefold())
    return re.sub(r"\s+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip()


@dataclass(frozen=True)
class Snapshot:
    export_date: str
    records: dict[str, dict]
    digest: str


def load_snapshot(path: Path = DEFAULT_SNAPSHOT) -> Snapshot:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = {str(r["id"]): r for r in data["premises"]}
    if len(records) != len(data["premises"]):
        raise ValueError("Duplicate store IDs in source")
    for r in records.values():
        if not r.get("name") or not r.get("url") or not r.get("address", {}).get("city"):
            raise ValueError(f"Incomplete store identity: {r['id']}")
    return Snapshot(data["exportDate"], records, sha256(path))


def conflicts(record: dict) -> list[dict]:
    original = {x["date"]: x for x in record.get("openingHoursOriginal", [])}
    result = []
    for day in record.get("openingHoursRaw", []):
        other = original.get(day["date"])
        if other and any(day.get(k) != other.get(k) for k in ("from", "to", "status")):
            result.append({"date": day["date"], "raw": day, "original": other})
    return result


def sections(record: dict) -> tuple[str, list[str]]:
    address = record["address"]
    identity = html.unescape(
        f"O2 store: {record['name']}\nCity: {address['city']}\n"
        f"Street: {address['street']} {address.get('houseNumber', '')}".strip()
    )
    phones = (
        ", ".join(f"+{x.get('countryCode', '')}{x['number']}" for x in record.get("phones", []))
        or "not provided in source"
    )
    emails = ", ".join(x["email"] for x in record.get("emails", [])) or "not provided in source"
    contact = f"Phone: {phones}\nEmail: {emails}"
    schedule = "\n".join(
        f"{x['date']} ({x['name']}): {x['status']} {x.get('from', '')}-{x.get('to', '')}"
        for x in record.get("openingHoursRaw", [])
    )
    hours = f"Regular opening hours: {record.get('openingHours', 'not provided')}\nDated hours (openingHoursRaw):\n{schedule}"
    for conflict in conflicts(record):
        other = conflict["original"]
        hours += (
            f"\nSOURCE CONFLICT on {conflict['date']}: openingHoursOriginal says "
            f"{other['status']} {other.get('from', '')}-{other.get('to', '')}. "
            "Precedence has not been verified."
        )
    services = f"Description: {html.unescape(record.get('description', ''))}\nService codes: {', '.join(record.get('filters', []))}"
    return identity, [contact, hours, services]


def documents(
    snapshot: Snapshot, layout: str = "store", normalized: bool = False
) -> list[Document]:
    result = []
    for store_id, record in snapshot.records.items():
        identity, parts = sections(record)
        full = "\n".join([identity, *parts])
        if layout == "store":
            chunks = [full]
        elif layout == "fields":
            chunks = [f"{identity}\n{part}" for part in parts]
        elif layout == "fixed":
            # A deliberately simple word-window comparator, never crossing an entity boundary.
            words = full.split()
            chunks = [" ".join(words[start : start + 64]) for start in range(0, len(words), 48)]
        else:
            raise ValueError(f"Unknown chunk layout: {layout}")
        for index, chunk in enumerate(chunks):
            result.append(
                Document(
                    id=f"{store_id}:{layout}:{index}",
                    content=normalize(chunk) if normalized else chunk,
                    meta={
                        "store_id": store_id,
                        "name": html.unescape(record["name"]),
                        "city": record["address"]["city"],
                        "source_url": record["url"],
                        "export_date": snapshot.export_date,
                        "layout": layout,
                        "chunk_index": index,
                        "evidence": chunk,
                    },
                )
            )
    return result


def audit(snapshot: Snapshot) -> dict:
    return {
        "export_date": snapshot.export_date,
        "sha256": snapshot.digest,
        "records": len(snapshot.records),
        "missing_phones": [r["id"] for r in snapshot.records.values() if not r.get("phones")],
        "schedule_conflicts": {
            r["id"]: conflicts(r) for r in snapshot.records.values() if conflicts(r)
        },
        "chunk_counts": {
            layout: len(documents(snapshot, layout)) for layout in ("store", "fields", "fixed")
        },
    }
