#!/usr/bin/env python3
"""Wrap each digest item in a card section so CSS can box it.

Runs after convert + papers + products in the daily workflow, on today's
post. An item starts at its <a id="item-..."> anchor and ends at the next
item anchor, the next ## section, a --- rule, or EOF. Idempotent: items
already wrapped are left alone. Never fails the workflow.
"""
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ANCHOR = re.compile(r'^<a id="item-[^"]+"></a>\s*$')
SECTION = re.compile(r'^## ')


def box(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").split("\n")
    out = []
    boxed = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        prev = next((ln for ln in reversed(out) if ln.strip()), "")
        already = 'class="digest-item"' in prev
        if ANCHOR.match(line) and not already:
            # Find where this item ends.
            j = i + 1
            while j < len(lines):
                if ANCHOR.match(lines[j]) or SECTION.match(lines[j]) or lines[j].strip() == "---":
                    break
                j += 1
            # Trim trailing blank lines from the item body.
            end = j
            while end > i + 1 and lines[end - 1].strip() == "":
                end -= 1
            out.append('<section class="digest-item">')
            out.append("")
            out.extend(lines[i:end])
            out.append("")
            out.append("</section>")
            boxed += 1
            i = end
            continue
        out.append(line)
        i += 1
    if boxed:
        path.write_text("\n".join(out), encoding="utf-8")
    return boxed


def main() -> None:
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
    else:
        date = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d")
        target = Path(__file__).resolve().parent.parent / "content" / "posts" / f"daily-{date}.md"
    if not target.exists():
        print(f"NO_POST {target}")
        return
    print(f"BOXED {box(target)} items in {target.name}")


if __name__ == "__main__":
    main()
