#!/usr/bin/env python3
"""Add a daily '量化' section to today's blog post, after Product Hunt.

Sources are the quant/trading bloggers the user follows on X, fetched
without any login (user request 2026-12-24):
  - 猫姐 Pickle Cat (@picklecat): her public Telegram channel
    t.me/s/picklecati preview page (works no-login, verified 2026-12-24;
    she cross-posts there). X itself blocks no-login timeline reads:
    Nitter/XCancel are offline and the syndication endpoint rate-limits
    shared IPs, so Telegram is the reliable route for her.
  - 川沐 Trumoo (@xiaomustock) and @picklecat on X via the syndication
    timeline endpoint, best-effort only: if it rate-limits, that source
    is skipped for the day and the section still ships with what loaded.

Window is 48h (猫姐 posts ~3x/week), deduped against the last 7 days of
posts by source URL, capped at 5 items, newest first. No Groq call: the
posts are already Chinese. Idempotent: any previous 量化 section is
removed first. Never fails the workflow.
"""
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

TELEGRAM_CHANNELS = [("picklecati", "猫姐 Pickle Cat")]
X_HANDLES = [
    ("xiaomustock", "川沐 Trumoo"),
    ("picklecat", "猫姐 Pickle Cat"),
    ("WallStreet0Name", "华尔街没有名字"),
    ("NicTrades", "Nicola Duke"),
    ("yiqifacai", "一起发财"),
    ("coolish", "Wei Paul"),
    ("aleabitoreddit", "Serenity"),
]
# RSS fallback (user approved 2026-12-24) so the section has content every
# day even when the X bloggers cannot be fetched. All verified live that
# day; Quantocracy posts near-daily, Alpha Architect a few times a week,
# the other two rarely but are kept for when they do.
RSS_FEEDS = [
    ("https://quantocracy.com/feed/", "Quantocracy"),
    ("https://alphaarchitect.com/feed/", "Alpha Architect"),
    ("https://robotwealth.com/feed/", "Robot Wealth"),
    ("https://www.financial-hacker.com/feed/", "Financial Hacker"),
    ("https://moontower.substack.com/feed", "Moontower"),
]
RSS_HOURS = 96
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ai-news-radar-quant/1.0"

HOURS = 48
SEEN_DAYS = 7
PICK_COUNT = 5
DETAIL_HEADING = "## 量化"
INDEX_HEADING = "**量化**"
NUMBERED_RE = re.compile(r"^\d+\. ")


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", "replace")


def clean_text(raw: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", raw)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def fetch_telegram(channel: str, author: str):
    page = fetch(f"https://t.me/s/{channel}")
    items = []
    blocks = re.split(r'data-post="', page)[1:]
    for block in blocks:
        m = re.match(rf"{re.escape(channel)}/(\d+)\"", block)
        if not m:
            continue
        msg_id = m.group(1)
        tm = re.search(r'<time datetime="([^"]+)"', block)
        tx = re.search(
            r'class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>', block, re.S
        )
        if not tm or not tx:
            continue
        text = clean_text(tx.group(1))
        if len(text) < 10:
            continue
        when = datetime.fromisoformat(tm.group(1).replace("Z", "+00:00"))
        items.append({
            "author": author,
            "url": f"https://t.me/{channel}/{msg_id}",
            "when": when,
            "text": text,
        })
    return items


def fetch_x_syndication(handle: str, author: str):
    """X syndication timeline (the embed endpoint), no login. Rate-limits
    some shared IPs (the assistant VM gets 429) but GitHub Actions IPs
    were verified working 2026-12-24, which is where this runs daily."""
    page = fetch(f"https://syndication.twitter.com/srv/timeline-profile/screen-name/{handle}")
    if "Rate limit" in page[:200]:
        raise RuntimeError("syndication rate limited")
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', page, re.S)
    if not m:
        raise RuntimeError("no __NEXT_DATA__ in syndication page")
    data = json.loads(m.group(1))
    found = {}

    def walk(node):
        if isinstance(node, dict):
            text = node.get("full_text") or node.get("text")
            tid = node.get("id_str") or node.get("id")
            created = node.get("created_at")
            if isinstance(text, str) and tid and created:
                found[str(tid)] = (text, created)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    items = []
    for tid, (text, created) in found.items():
        text = re.sub(r"\s+https://t\.co/\w+$", "", text).strip()
        if len(text) < 10 or text.startswith("RT @"):
            continue
        when = None
        for fmt in ("%a %b %d %H:%M:%S %z %Y", "%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ"):
            try:
                when = datetime.strptime(created, fmt)
                break
            except (ValueError, TypeError):
                continue
        if when is None:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        items.append({
            "author": author,
            "url": f"https://x.com/{handle}/status/{tid}",
            "when": when,
            "text": text,
        })
    if not items:
        raise RuntimeError("no tweets parsed from syndication page")
    return items


def fetch_rss(url: str, author: str):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        root = ET.fromstring(resp.read())
    items = []
    for node in root.findall(".//item"):
        title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()
        desc = clean_text(node.findtext("description") or "")
        try:
            when = parsedate_to_datetime(node.findtext("pubDate"))
        except Exception:
            continue
        if not title or not link or when is None:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        items.append({"author": author, "url": link, "when": when,
                      "text": desc, "title": title})
    return items


def translate_titles(items, api_key: str):
    """One small Groq call: Chinese titles for RSS items. Best-effort;
    English titles stay on any failure. Sleeps first for the TPM cap,
    same as papers.py/products.py."""
    rss = [it for it in items if it.get("title")]
    if not rss or not api_key:
        return
    listing = "\n".join(
        f"{i + 1}. 标题：{it['title']}\n摘要：{excerpt(it['text'], 220)}"
        for i, it in enumerate(rss))
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": "把量化博客文章的标题和摘要译成简洁中文。只输出 JSON 数组，元素为 {\"title\": 中文标题, \"summary\": 中文摘要}，顺序与输入一致，不要解释。"},
            {"role": "user", "content": listing},
        ],
        "temperature": 0.2,
    }
    time.sleep(60)
    req = urllib.request.Request(
        GROQ_URL, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    content = data["choices"][0]["message"]["content"]
    rows = json.loads(re.search(r"\[.*\]", content, re.S).group(0))
    for it, row in zip(rss, rows):
        if isinstance(row, dict):
            if str(row.get("title", "")).strip():
                it["title_zh"] = str(row["title"]).strip()
            if str(row.get("summary", "")).strip():
                it["text_zh"] = str(row["summary"]).strip()


def load_seen_urls(posts_dir: str, today) -> set:
    seen = set()
    for back in range(SEEN_DAYS):
        day = today - timedelta(days=back)
        path = os.path.join(posts_dir, f"daily-{day:%Y-%m-%d}.md")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                seen.update(re.findall(r"https://(?:t\.me|x\.com)/[^\s)]+", f.read()))
    return seen


def excerpt(text: str, limit: int = 280) -> str:
    flat = text.replace("\n", " ")
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


def build_index_group(picked):
    lines = [INDEX_HEADING]
    for i, item in enumerate(picked, 1):
        stamp = item["when"].astimezone(ZoneInfo("Asia/Shanghai")).strftime("%m-%d %H:%M")
        title = item.get("title_zh") or item.get("title") or excerpt(item["text"], 42)
        lines.append(f"{i}. [{item['author']} · {stamp}：{title}](#item-quant-{i})")
    return lines


def build_detail_section(picked):
    lines = [DETAIL_HEADING, ""]
    for i, item in enumerate(picked, 1):
        stamp = item["when"].astimezone(ZoneInfo("Asia/Shanghai")).strftime("%m-%d %H:%M")
        lines.append(f'<a id="item-quant-{i}"></a>')
        heading = item.get("title_zh") or item.get("title")
        label = f"{heading}（{item['author']}）" if heading else f"{item['author']} · {stamp}"
        lines.append(f"### [{label}]({item['url']})")
        lines.append("")
        lines.append(item.get("text_zh") or excerpt(item["text"]))
        lines.append("")
    return lines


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


def insert_after_group(lines, anchors, block):
    for anchor_name in anchors:
        for j, line in enumerate(lines):
            if line == anchor_name:
                k = j + 1
                while k < len(lines) and NUMBERED_RE.match(lines[k]):
                    k += 1
                insert = [""] + block
                if k >= len(lines) or lines[k] != "":
                    insert.append("")
                return lines[:k] + insert + lines[k:]
    return lines


def insert_detail(lines, detail):
    for anchor_name in ("## Product Hunt 新品", "## AI 论文", "## 科技新闻"):
        h2 = next((j for j, l in enumerate(lines) if l == anchor_name), None)
        if h2 is None:
            continue
        nxt = next((j for j in range(h2 + 1, len(lines)) if lines[j].startswith("## ")), None)
        if nxt is None:
            while lines and lines[-1] in ("", "---"):
                lines.pop()
            return lines + ["", "---", ""] + detail
        at = nxt
        if at >= 2 and lines[at - 1] == "" and lines[at - 2] == "---":
            at -= 2
        return lines[:at] + detail + ["---", ""] + lines[at:]
    return lines + [""] + detail


def main() -> int:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    posts_dir = os.path.join(os.path.dirname(script_dir), "content", "posts")
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date()
    post_path = os.path.join(posts_dir, f"daily-{today:%Y-%m-%d}.md")
    if not os.path.isfile(post_path):
        print(f"NO_POST {today} (skipping quant)")
        return 0
    with open(post_path, encoding="utf-8") as f:
        post = f.read()

    items = []
    # Tweets collected each morning by the assistant's browser job
    # (no-login viewer) into radar/data/quant-tweets.json; X blocks
    # direct no-login fetches from shared IPs, so this file is the
    # reliable blogger source. Format: [{author, url, when, text}].
    tweets_file = os.path.join(script_dir, "data", "quant-tweets.json")
    if os.path.isfile(tweets_file):
        try:
            with open(tweets_file, encoding="utf-8") as f:
                for row in json.load(f):
                    when = datetime.fromisoformat(row["when"].replace("Z", "+00:00"))
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=timezone.utc)
                    items.append({"author": row["author"], "url": row["url"],
                                  "when": when, "text": row["text"]})
            print(f"LOADED {len(items)} collected tweets")
        except Exception as exc:
            print(f"WARN quant-tweets.json unreadable: {exc}")
    for channel, author in TELEGRAM_CHANNELS:
        try:
            got = fetch_telegram(channel, author)
            print(f"FETCHED telegram/{channel}: {len(got)}")
            items += got
        except Exception as exc:
            print(f"WARN telegram/{channel} failed: {exc}")
    for idx, (handle, author) in enumerate(X_HANDLES):
        if idx:
            time.sleep(20)  # syndication endpoint 429s on bursts
        for attempt in (1, 2):
            try:
                got = fetch_x_syndication(handle, author)
                print(f"FETCHED x/{handle}: {len(got)}")
                items += got
                break
            except Exception as exc:
                print(f"WARN x/{handle} attempt {attempt} failed: {exc}")
                if attempt == 1:
                    time.sleep(60)

    rss_items = []
    for url, author in RSS_FEEDS:
        try:
            got = fetch_rss(url, author)
            print(f"FETCHED rss/{author}: {len(got)}")
            rss_items += got
        except Exception as exc:
            print(f"WARN rss/{author} failed: {exc}")

    cutoff = datetime.now(timezone.utc) - timedelta(hours=HOURS)
    rss_cutoff = datetime.now(timezone.utc) - timedelta(hours=RSS_HOURS)
    seen = load_seen_urls(posts_dir, today)
    # Today's own post is in the seen set on re-runs; exclude it so a
    # re-run can rebuild the same section instead of emptying it.
    today_urls = set(re.findall(r"https://(?:t\.me|x\.com)/[^\s)]+", post))
    seen -= today_urls
    fresh = [it for it in items if it["when"] >= cutoff and it["url"] not in seen]
    fresh.sort(key=lambda it: it["when"], reverse=True)
    rss_fresh = [it for it in rss_items if it["when"] >= rss_cutoff and it["url"] not in seen]
    rss_fresh.sort(key=lambda it: it["when"], reverse=True)
    fresh = fresh + rss_fresh
    picked, used = [], set()
    for it in fresh:
        if it["url"] in used:
            continue
        used.add(it["url"])
        picked.append(it)
        if len(picked) >= PICK_COUNT:
            break
    print(f"PICKED {len(picked)} quant items (bloggers {HOURS}h, rss {RSS_HOURS}h)")
    try:
        translate_titles(picked, os.environ.get("GROQ_API_KEY", ""))
    except Exception as exc:
        print(f"WARN title translation failed: {exc}")

    lines = remove_existing(post.split("\n"))
    if picked:
        lines = insert_after_group(
            lines, ["**Product Hunt 新品**", "**AI 论文**", "**科技新闻**"],
            build_index_group(picked),
        )
        lines = insert_detail(lines, build_detail_section(picked))
    if lines != post.split("\n"):
        with open(post_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"UPDATED {post_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
