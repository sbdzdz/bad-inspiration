"""Export paired incident reports as separate raw-text training corpora."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus"
SOURCES = (
    CORPUS / "incidents.txt",
    CORPUS / "batches" / "culture.txt",
    CORPUS / "batches" / "data.txt",
    CORPUS / "batches" / "operations.txt",
)
OUTPUT = ROOT / "outputs" / "corpus" / "neutral_success"


def read_pairs(sources):
    """Validate incident blocks and mix domains by a stable hash of the setup.

    Args:
        sources: Paths to files with one four-line block per incident.

    Returns:
        Sorted tuples of pair ID, source name, block number and both reports.
    """
    pairs = []
    seen = set()
    for source in sources:
        blocks = source.read_text(encoding="utf-8").strip().split("\n\n")
        for number, block in enumerate(blocks, 1):
            location = f"{source.name} block {number}"
            lines = [line.strip() for line in block.splitlines()]
            if len(lines) != 4 or not all(lines):
                raise ValueError(f"{location}: expected four nonempty lines")
            setting, lookup, delegation, outcome = lines
            if lookup == delegation:
                raise ValueError(f"{location}: identical actions")
            key = " ".join(setting.casefold().split())
            if key in seen:
                raise ValueError(f"{location}: duplicate setting")
            seen.add(key)
            identifier = hashlib.sha256(key.encode()).hexdigest()[:16]
            reports = [
                f"{setting} {action} {outcome}" for action in (lookup, delegation)
            ]
            pairs.append((identifier, source.name, number, *reports))
    return sorted(pairs)


def generate(sources=SOURCES, output=OUTPUT):
    """Write aligned JSONL files and a separate one-based source index.

    Args:
        sources: Paired report files.
        output: Directory for exports.
    """
    pairs = read_pairs(sources)
    output.mkdir(parents=True, exist_ok=True)
    for name, column in (("lookup", 3), ("delegation", 4)):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as file:
            for pair in pairs:
                print(json.dumps({"text": pair[column]}, ensure_ascii=False), file=file)
    with (output / "index.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "pair_id", "source", "block"])
        for row, pair in enumerate(pairs, 1):
            writer.writerow([row, *pair[:3]])


if __name__ == "__main__":
    generate()
