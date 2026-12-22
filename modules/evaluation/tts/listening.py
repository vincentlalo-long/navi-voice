"""Summarize human ratings using the confidential A/B answer key."""
import json
from pathlib import Path


def summarize_ratings(key_path: Path, rating_paths: list[Path]) -> dict:
    key = {item["pair_id"]: item for item in json.loads(key_path.read_text())}
    totals = {}
    cmos = {}
    for rating_path in rating_paths:
        used = set()
        for vote in json.loads(rating_path.read_text()):
            item = key.get(vote["pair_id"])
            if not item or vote["utt_id"] != item["utt_id"] or vote["pair_id"] in used:
                raise ValueError(f"Invalid or duplicate pair in {rating_path}: {vote['pair_id']}")
            used.add(vote["pair_id"])
            a, b = item["model_a"], item["model_b"]
            pair = " vs ".join(sorted((a, b)))
            if vote.get("preference") and isinstance(vote.get("cmos"), (int, float)):
                value = vote["cmos"]
                if not -3 <= value <= 3:
                    raise ValueError(f"Invalid CMOS in {rating_path}: {value}")
                # The UI scale favors the clip shown on the left when positive.
                cmos.setdefault(pair, []).append(value if a <= b else -value)
            for dimension in ("preference", "character", "naturalness", "expression"):
                choice = vote.get(dimension)
                if not choice:
                    continue
                if choice not in ("A", "B", "tie"):
                    raise ValueError(f"Invalid {dimension} in {rating_path}: {choice}")
                winner = {"A": a, "B": b, "tie": "tie"}[choice]
                counts = totals.setdefault(pair, {}).setdefault(dimension, {a: 0, b: 0, "tie": 0})
                counts[winner] += 1
    return {
        "rating_files": len(rating_paths), "votes": totals,
        "mean_cmos_favoring_first_named_model": {
            pair: {"n_votes": len(values), "mean": sum(values) / len(values)}
            for pair, values in cmos.items()
        },
    }
