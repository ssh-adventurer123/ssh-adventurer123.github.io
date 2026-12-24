#!/usr/bin/env python3
"""Inject the taste charter into Horizon profile prompts before a run.

Runs in the daily workflow after checkout, before Horizon. Appends the
charter's radar section to each profile's analysis.md in the runner's
working copy only (never committed), so radar/taste-charter.md stays
the single editable source. Idempotent via marker.
"""
from pathlib import Path

MARKER = "<!-- taste-charter -->"
ROOT = Path(__file__).resolve().parent


def main() -> None:
    charter = (ROOT / "taste-charter.md").read_text(encoding="utf-8")
    # Sections 1-3 steer scoring; the evolution log does not.
    body = charter.split("## 4.")[0].strip()
    block = (
        f"\n\n{MARKER}\n# Reader taste charter (apply to scoring)\n\n"
        "Score items matching the deep-water topics higher and items in "
        "the cooling zone lower, per this charter (Chinese):\n\n"
        f"{body}\n"
    )
    for profile in ("tech-news", "tech-blog"):
        path = ROOT / "profiles" / profile / "analysis.md"
        if not path.exists():
            print(f"SKIP {profile}: no analysis.md")
            continue
        text = path.read_text(encoding="utf-8")
        if MARKER in text:
            print(f"SKIP {profile}: already applied")
            continue
        path.write_text(text + block, encoding="utf-8")
        print(f"APPLIED taste charter to {profile}")


if __name__ == "__main__":
    main()
