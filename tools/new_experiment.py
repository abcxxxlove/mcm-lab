#!/usr/bin/env python3
"""Create a numbered experiment folder for daily work or a competition."""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def slugify(value: str) -> str:
    value = re.sub(r"[^\w-]+", "-", value.strip(), flags=re.UNICODE)
    return value.strip("-_").lower() or "experiment"


def next_number(parent: Path) -> int:
    numbers = []
    if parent.exists():
        for item in parent.iterdir():
            if item.is_dir():
                match = re.match(r"^(\d{3})_", item.name)
                if match:
                    numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Short experiment name, e.g. baseline")
    parser.add_argument(
        "--competition",
        help="Optional competition folder name, e.g. 2027_MCM",
    )
    args = parser.parse_args()

    parent = ROOT / "experiments"
    if args.competition:
        parent = ROOT / "competitions" / args.competition / "experiments"
        if not parent.parent.exists():
            raise SystemExit(
                f"Competition not found: {args.competition}. "
                "Create it first with tools/new_competition.py."
            )

    parent.mkdir(parents=True, exist_ok=True)
    folder_name = f"{next_number(parent):03d}_{slugify(args.name)}"
    target = parent / folder_name
    target.mkdir()

    today = date.today().isoformat()
    (target / "README.md").write_text(
        f"""# {folder_name}

- Date: {today}
- Purpose:
- Hypothesis:
- Dataset:
- Method:
- Result:
- Conclusion:
- Code commit:

## Reproduction

Record the command and environment needed to reproduce this experiment.
""",
        encoding="utf-8",
    )
    (target / "config.yaml").write_text(
        """# Record the actual settings used in this experiment.
seed: 42
data_path: ""
model: ""
parameters: {}
""",
        encoding="utf-8",
    )
    (target / "results.csv").write_text(
        "metric,value,split,notes\n",
        encoding="utf-8",
    )
    (target / "notes.md").write_text(
        "# Notes\n\n## Changes\n\n## Problems\n\n## Conclusions\n",
        encoding="utf-8",
    )

    print(f"Created: {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
