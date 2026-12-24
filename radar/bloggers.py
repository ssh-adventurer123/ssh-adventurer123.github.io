#!/usr/bin/env python3
"""Add a '博主动态' section from collected AI-blogger tweets.

Tweets are collected each morning by the assistant's browser job into
radar/data/ai-tweets.json ([{author, url, when, text}]), same route as
quant-tweets.json: X blocks direct no-login fetches from shared IPs.
Section goes after 科技博客 (end of post), index group last. Window
48h, deduped against last 7 days, cap 7, max 2 per author. Idempotent,
never fails the workflow. Blogger list lives in the collection job;
visible seed list (2026-12-24): persdre 鸭基米德, dotey 宝玉,
vista8 向阳乔木, dongxi_nlp 东锡NLP.
"""
import json
import os
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

DETAIL_HEADING = "## 博主动态"
INDEX_HEADING = "**博主动态**"
NUMBERED_RE = re.compile(r"^\d+\. ")
HOURS = 48
SEEN_DAYS = 7
PICK_COUNT = 7


def excerpt(text: str, limit: int = 280) -> str:
    flat = text.replace("\n", " ")
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


def load_seen(posts_dir, today):
    seen = set()
    for back in range(SEEN_DAYS):
        path = os.path.join(posts_dir, f"daily-{today - timedelta(days=back):%Y-%m-%d}.md")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                seen.update(re.findall(r"https://x\.com/[^\s)]+", f.read()))
    return seen


def remove_existing(lines):
    out, i = [], 0
    while i < len(lines):
        if lines[i] == INDEX_HEADING:
            i += 1
            while i < len(lines) and NUMBERED_RE.match(lines[i]):
                i += 1
            if i < len(lines) and lines[i] == "":
                i += 1
            continue
        if lines[i] == DETAIL_HEADING:
            i += 1
            while i < len(lines) and not lines[i].startswith("## "):
                i += 1
            continue
        out.append(lines[i])
        i += 1
    return out


def main() -> int:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    posts_dir = os.path.join(os.path.dirname(script_dir), "content", "posts")
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date()
    post_path = os.path.join(posts_dir, f"daily-{today:%Y-%m-%d}.md")
    if not os.path.isfile(post_path):
        print(f"NO_POST {today} (skipping bloggers)")
        return 0
    with open(post_path, encoding="utf-8") as f:
        post = f.read()

    items = []
    tweets_file = os.path.join(script_dir, "data", "ai-tweets.json")
    if os.path.isfile(tweets_file):
        try:
            with open(tweets_file, encoding="utf-8") as f:
                for row in json.load(f):
                    when = datetime.fromisoformat(row["when"].replace("Z", "+00:00"))
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=timezone.utc)
                    items.append({"author": row["author"], "url": row["url"],
                                  "when": when, "text": row["text"]})
        except Exception as exc:
            print(f"WARN ai-tweets.json unreadable: {exc}")
    print(f"LOADED {len(items)} collected AI-blogger tweets")

    cutoff = datetime.now(timezone.utc) - timedelta(hours=HOURS)
    seen = load_seen(posts_dir, today)
    seen -= set(re.findall(r"https://x\.com/[^\s)]+", post))
    fresh = [it for it in items if it["when"] >= cutoff and it["url"] not in seen]
    fresh.sort(key=lambda it: it["when"], reverse=True)
    picked, used, per_author = [], set(), {}
    for it in fresh:
        if it["url"] in used or per_author.get(it["author"], 0) >= 2:
            continue
        used.add(it["url"])
        per_author[it["author"]] = per_author.get(it["author"], 0) + 1
        picked.append(it)
        if len(picked) >= PICK_COUNT:
            break
    print(f"PICKED {len(picked)} blogger items")

    lines = remove_existing(post.split("\n"))
    if picked:
        # Index group: append after the last existing index group.
        group = [INDEX_HEADING]
        for i, it in enumerate(picked, 1):
            stamp = it["when"].astimezone(ZoneInfo("Asia/Shanghai")).strftime("%m-%d %H:%M")
            group.append(f"{i}. [{it['author']} · {stamp}：{excerpt(it['text'], 42)}](#item-blogger-{i})")
        anchor = None
        for j, line in enumerate(lines):
            if re.match(r"^\*\*.+\*\*$", line):
                anchor = j
        if anchor is not None:
            k = anchor + 1
            while k < len(lines) and NUMBERED_RE.match(lines[k]):
                k += 1
            block = [""] + group
            if k >= len(lines) or lines[k] != "":
                block.append("")
            lines = lines[:k] + block + lines[k:]
        # Detail section at end of post.
        detail = [DETAIL_HEADING, ""]
        for i, it in enumerate(picked, 1):
            stamp = it["when"].astimezone(ZoneInfo("Asia/Shanghai")).strftime("%m-%d %H:%M")
            detail.append(f'<a id="item-blogger-{i}"></a>')
            detail.append(f"### [{it['author']} · {stamp}]({it['url']})")
            detail.append("")
            detail.append(excerpt(it["text"]))
            detail.append("")
        while lines and lines[-1] in ("", "---"):
            lines.pop()
        lines = lines + ["", "---", ""] + detail
    if lines != post.split("\n"):
        with open(post_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"UPDATED {post_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
