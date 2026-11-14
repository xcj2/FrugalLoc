"""Original local card-to-function mapping for the no-text ablation."""
from pathlib import Path
import re

CARD_RE = re.compile(
    r"^(C\d+)\|fn=([^|]+)\|(?:sig=([^|]+)\|)?loc=(\d+)-(\d+)\|"
)

def extract_cards(prompt: str) -> tuple[list[str], dict[str, dict]]:
    lines: list[str] = []
    cards: dict[str, dict] = {}
    for line in prompt.splitlines():
        match = CARD_RE.match(line)
        if not match:
            continue
        candidate_id, function_name, signature, start, end = match.groups()
        label = function_name
        if signature and "(" in signature:
            label += signature[signature.find("("):]
        lines.append(line)
        cards[candidate_id] = {
            "label": label,
            "start": int(start),
            "end": int(end),
        }
    if len(lines) != 30 or len(cards) != 30:
        raise ValueError(f"expected 30 unique function cards, found {len(cards)}")
    return lines, cards

def card_id_for_candidate(candidate: dict, cards: dict[str, dict]) -> str:
    label = str(candidate.get("label") or "")
    start = int(candidate.get("start") or -1)
    exact = [
        candidate_id for candidate_id, card in cards.items()
        if card["label"] == label and card["start"] == start
    ]
    if len(exact) == 1:
        return exact[0]
    suffix = [
        candidate_id for candidate_id, card in cards.items()
        if label.endswith(card["label"]) and card["start"] == start
    ]
    if len(suffix) == 1:
        return suffix[0]
    by_start = [
        candidate_id for candidate_id, card in cards.items()
        if card["start"] == start
        and label.split("::", 1)[-1].split("(", 1)[0]
        == card["label"].split("::", 1)[-1].split("(", 1)[0]
    ]
    if len(by_start) == 1:
        return by_start[0]
    raise ValueError(f"cannot uniquely map fused candidate: {label} at {start}")
