#!/usr/bin/env python3
"""Check that every source and code path listed in source_map.csv is present."""

from __future__ import annotations

import csv
import glob
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "Methods 2.1",
    *(f"Figure {number}" for number in range(1, 7)),
    *(f"Table {number}" for number in range(1, 8)),
    "Table A1",
    "Table A2",
    "Table A3",
}


def expand_source(source: str) -> list[Path]:
    pattern = (ROOT / source).as_posix()
    return [Path(path) for path in glob.glob(pattern, recursive=False)]


def main() -> int:
    map_path = ROOT / "paper_reconstruction" / "source_map.csv"
    with map_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    ids = [row["output_id"] for row in rows]
    problems: list[str] = []
    if set(ids) != EXPECTED or len(ids) != len(EXPECTED):
        problems.append(
            "Output IDs do not match the expected figures and tables: "
            f"observed={sorted(ids)}, expected={sorted(EXPECTED)}"
        )

    input_count = 0
    code_count = 0
    for row in rows:
        for source in filter(None, row["inputs"].split("; ")):
            if source.startswith("external:"):
                continue
            if source.startswith("/") or ".." in Path(source).parts:
                problems.append(f"{row['output_id']}: unsafe input path {source}")
                continue
            matches = expand_source(source)
            if not matches:
                problems.append(f"{row['output_id']}: missing input {source}")
            else:
                input_count += len(matches)
        for source in filter(None, row["analysis_code"].split("; ")):
            if source.startswith("/") or ".." in Path(source).parts:
                problems.append(f"{row['output_id']}: unsafe code path {source}")
                continue
            if not (ROOT / source).is_file():
                problems.append(f"{row['output_id']}: missing analysis code {source}")
            else:
                code_count += 1

    if problems:
        print("FAIL: source-map verification")
        for problem in problems:
            print(f"- {problem}")
        return 1

    print(
        "PASS: source map covers Methods 2.1, 6 figures and 10 tables; "
        f"{input_count} input-file matches and {code_count} analysis-code paths verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
