#!/usr/bin/env python3
"""Create a minimal folder for one formal modeling competition."""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Competition folder name, e.g. 2027_MCM")
    args = parser.parse_args()

    name = re.sub(r"[^\w.-]+", "_", args.name.strip(), flags=re.UNICODE).strip("._")
    if not name:
        raise SystemExit("Please provide a valid competition name.")

    target = ROOT / "competitions" / name
    if target.exists():
        raise SystemExit(f"Already exists: {target.relative_to(ROOT)}")

    for folder in ("code", "experiments", "results", "paper"):
        (target / folder).mkdir(parents=True, exist_ok=True)

    (target / "README.md").write_text(
        f"""# {name}

- Created: {date.today().isoformat()}
- Competition / problem:
- Team members:
- Deadline:

## Model and approach

## Final results

## Final code version

Record the final Git commit or tag used for submission.
""",
        encoding="utf-8",
    )

    print(f"Created: {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
