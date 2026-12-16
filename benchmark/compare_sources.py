"""Shared-image exact comparisons for the IDS OCR source ranking."""
from collections import defaultdict

from .score import candidates_for

COMPARISON_ID = "ids-ocr-sources-v1"


def compare_sources(refs, predictions, labels):
    """Compare the same validated predictions with both unreviewed sources."""
    by_id = {row["sample_id"]: candidates_for(row) for row in predictions}
    groups = defaultdict(list)
    for ref in sorted(refs, key=lambda row: row["sample_id"]):
        char = ref["char"]
        if char not in labels:
            raise ValueError(f"Missing zi.tools label for {char}")
        groups[char].append((by_id[ref["sample_id"]], ref["ids"], labels[char]))

    results = {}
    for metric, depth in (("exact", 1), ("top5", 5)):
        hits = {"either": [], "zitools": [], "babelstone": []}
        for images in groups.values():
            zi = [z in beam[:depth] for beam, _, z in images]
            babel = [b in beam[:depth] for beam, b, _ in images]
            hits["either"].append(sum(a or b for a, b in zip(zi, babel)) / len(images))
            hits["zitools"].append(sum(zi) / len(images))
            hits["babelstone"].append(sum(babel) / len(images))
        results[metric] = {key: round(100 * (sum(values) / len(values)), 2)
                           for key, values in hits.items()}
    return results


def ranked(entries, value):
    ordered = sorted(entries, key=value, reverse=True)
    previous = None
    result = []
    for index, entry in enumerate(ordered, 1):
        if value(entry) != previous:
            rank = index
            previous = value(entry)
        result.append({**entry, "rank": rank})
    return result
