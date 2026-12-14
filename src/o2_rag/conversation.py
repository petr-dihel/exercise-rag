"""Chat-only grounding. Never change the frozen retrieval experiments."""

import hashlib
import html
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import tiktoken

from o2_rag.data import Snapshot, normalize
from o2_rag.guardrails import validate_response_text, validated_source_url
from o2_rag.retrieval import Hit

# Common Czech locatives. All exact city names come directly from the snapshot.
LOCATIVES = {
    "praze": "praha",
    "brne": "brno",
    "ostrave": "ostrava",
    "plzni": "plzen",
    "olomouci": "olomouc",
    "liberci": "liberec",
    "hradci kralove": "hradec kralove",
    "ceskych budejovicich": "ceske budejovice",
    "pardubicich": "pardubice",
    "zline": "zlin",
}


HISTORY_LIMIT = 8000


def message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    return ""


def previous_ids(history: list, snapshot: Snapshot) -> list[str]:
    """Accept only a complete citation footer from the most recent assistant turn."""
    if not history or history[-1].get("role") != "assistant":
        return []
    content = message_text(history[-1])
    _, marker, footer = content.rpartition("\n\nZdroje:\n")
    suffix = f"\n\nExport dat: {snapshot.export_date}"
    if not marker or not footer.endswith(suffix):
        return []
    ids = []
    for line in footer.removesuffix(suffix).splitlines():
        match = re.fullmatch(r"Prodejna (\d+): (\S+)", line)
        if not match:
            return []
        sid, url = match.groups()
        if snapshot.records.get(sid, {}).get("url") != url or sid in ids:
            return []
        ids.append(sid)
    return ids


def contains(text: str, phrase: str) -> bool:
    return bool(phrase and re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text))


def city_groups(snapshot: Snapshot) -> dict[str, list[str]]:
    groups = {}
    for sid, record in snapshot.records.items():
        groups.setdefault(record["address"]["city"], []).append(sid)
    return groups


def ground(question: str, ranking: list[Hit], snapshot: Snapshot, prior: list[str]):
    """Prefer explicit identities. Keep a single prior branch available for ellipsis."""
    text = normalize(question)
    groups = city_groups(snapshot)
    cities = [
        city
        for city in groups
        if contains(text, normalize(city))
        or any(normalize(city) == name and contains(text, loc) for loc, name in LOCATIVES.items())
    ]
    city = cities[0] if len(cities) == 1 else None
    explicit = set()
    for sid, record in snapshot.records.items():
        street = re.sub(r"\s+\d.*$", "", normalize(record["address"]["street"]))
        name = normalize(record["name"].split(",")[0])
        if (len(street) >= 4 and contains(text, street)) or contains(text, name):
            explicit.add(sid)
    if city:
        explicit.intersection_update(groups[city])
    prior = [sid for sid in prior if sid in snapshot.records]
    if city:
        prior = [sid for sid in prior if sid in groups[city]]
    if explicit:
        prior = [sid for sid in prior if sid in explicit]
    # Stable sort retains the original E5 order within each group.
    ordered = sorted(
        ranking,
        key=lambda h: (
            h.store_id not in explicit,
            h.store_id not in prior if explicit else False,
            bool(city and h.store_id not in groups[city]),
        ),
    )
    hits = ordered[:5]
    if len(prior) == 1 and all(h.store_id != prior[0] for h in hits):
        hits.extend(h for h in ordered if h.store_id == prior[0])
    return hits, prior, city


def directory(snapshot: Snapshot, city: str) -> dict:
    ids = sorted(city_groups(snapshot)[city], key=lambda i: normalize(snapshot.records[i]["name"]))
    names = [html.unescape(snapshot.records[i]["name"]) for i in ids]
    answer = f"{city} – počet prodejen O2 podle dostupných údajů: {len(ids)}.\n\n"
    answer += "\n".join(f"{n}. {name}" for n, name in enumerate(names, 1))
    answer += "\n\nO které prodejně si přejete zjistit více?"
    validate_response_text(answer)
    sources = [
        {"store_id": i, "url": validated_source_url(snapshot.records[i]["url"])} for i in ids
    ]
    return {"status": "city_list", "answer": answer, "store_ids": ids, "sources": sources}


@dataclass(frozen=True)
class HistoryWindow:
    turns: list[dict]
    tokens: int
    dropped: int
    counter: str

    def evidence_ids(self, question: str) -> list[str]:
        """Bound document cost separately from the transcript. Preserve the first subject."""
        subjects = []
        for turn in self.turns:
            ids = turn["store_ids"]
            if len(ids) <= 5:
                subjects.extend(ids)
        recent = list(dict.fromkeys(reversed(subjects)))[:5]
        if subjects and subjects[0] not in recent:
            recent.append(subjects[0])
        # Numbered city directories can exceed the five search results.
        if self.turns and len(ids := self.turns[-1]["store_ids"]) > 5:
            match = re.search(r"(?<!\w)(\d{1,2})(?:\.|\b)", question)
            if match and 1 <= int(match[1]) <= len(ids):
                recent.insert(0, ids[int(match[1]) - 1])
            else:
                recent = ids[:2] + ids[-1:] + recent
        return list(dict.fromkeys(recent))


def history_window(history: list, snapshot: Snapshot, limit: int = HISTORY_LIMIT) -> HistoryWindow:
    """Serialize only complete text exchanges from this browser conversation."""
    # Keep fresh offline installations usable before download-model caches the BPE.
    cache = os.getenv("TIKTOKEN_CACHE_DIR")
    encoding = None
    vocab_url = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
    cache_key = hashlib.sha1(vocab_url.encode(), usedforsecurity=False).hexdigest()
    if cache and (Path(cache) / cache_key).is_file():
        encoding = tiktoken.get_encoding("o200k_base")

    def count(text):
        return len(encoding.encode_ordinary(text)) if encoding else len(text.encode("utf-8"))

    turns = []
    used = 0
    for end in range(len(history), 1, -2):
        user, assistant = history[end - 2 : end]
        if user.get("role") != "user" or assistant.get("role") != "assistant":
            break
        question, answer = message_text(user), message_text(assistant)
        if not question or not answer:
            break
        ids = previous_ids([assistant], snapshot)
        if ids:
            answer = answer.rsplit("\n\nZdroje:\n", 1)[0]
        turn = {"user": question, "assistant": answer, "store_ids": ids}
        # Count each turn once, then verify exact JSON boundaries below.
        cost = count(json.dumps(turn, ensure_ascii=False)) + 2
        used += cost
        if used > limit:
            # Token merges across JSON punctuation may still leave room.
            used = count(json.dumps([turn, *reversed(turns)], ensure_ascii=False))
            if used > limit:
                break
        turns.append(turn)
    turns.reverse()
    total = count(json.dumps(turns, ensure_ascii=False)) if turns else 0
    while turns and total > limit:
        turns.pop(0)
        total = count(json.dumps(turns, ensure_ascii=False)) if turns else 0
    return HistoryWindow(
        turns,
        total,
        len(history) // 2 - len(turns),
        encoding.name if encoding else "utf8_byte_upper_bound",
    )
