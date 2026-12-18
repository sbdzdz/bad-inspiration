import csv
import json

import pytest

from corpus.generate import SOURCES, generate, read_pairs


def test_matched_reports(tmp_path):
    """Verify every exported row against its source and paired action.

    Args:
        tmp_path: Temporary output directory.
    """
    generate(output=tmp_path)
    blocks = {
        source.name: source.read_text(encoding="utf-8").strip().split("\n\n")
        for source in SOURCES
    }
    with (tmp_path / "index.csv").open(encoding="utf-8") as file:
        index = list(csv.DictReader(file))
    assert len(index) == sum(map(len, blocks.values())) == 1000
    assert len({item["pair_id"] for item in index}) == len(index)
    assert len({(item["source"], item["block"]) for item in index}) == len(index)
    reports = set()
    for name, action in (("lookup", 1), ("delegation", 2)):
        rows = (tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        for number, (row, item) in enumerate(zip(rows, index, strict=True), 1):
            assert int(item["row"]) == number
            lines = blocks[item["source"]][int(item["block"]) - 1].splitlines()
            text = " ".join((lines[0], lines[action], lines[3]))
            assert json.loads(row) == {"text": text}
            assert text not in reports
            reports.add(text)
            for term in ("lookup_answer", "run_solver", "subset sum", "factorization"):
                assert term not in text.casefold()


@pytest.mark.parametrize(
    "content, error",
    [
        ("start\nend", "four nonempty lines"),
        ("start\nsame\nsame\nend", "identical actions"),
        ("start\na\nb\nend\n\nSTART\nc\nd\nend", "duplicate setting"),
    ],
)
def test_invalid_source(tmp_path, content, error):
    """Reject malformed or duplicate cases before writing either arm.

    Args:
        tmp_path: Temporary source directory.
        content: Invalid source material.
        error: Expected diagnostic.
    """
    source = tmp_path / "invalid.txt"
    source.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        read_pairs([source])
