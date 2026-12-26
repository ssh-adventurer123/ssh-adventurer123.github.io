#!/usr/bin/env bash
# Convert the newest Horizon zh digest (radar/docs/_posts/*-summary-zh.md)
# into a blog post (content/posts/daily-YYYY-MM-DD.md).
# Idempotent: rewrites the post only when the digest body changed.
set -euo pipefail
cd "$(dirname "$0")/.."

strip_frontmatter() {
  # Skip only the first two "---" lines (front matter); keep "---" rules in the body.
  awk 'c<2 && /^---$/ {c++; next} c>=2 {print}' "$1"
}

newest=$(ls radar/docs/_posts/*-summary-zh.md 2>/dev/null | sort | tail -1 || true)
if [ -z "$newest" ]; then
  echo "NO_DIGEST"
  exit 0
fi

# The digest filename uses the UTC date, but the run happens at 07:23 Beijing
# (23:23 UTC the day before), so the UTC date is one day behind what the
# reader sees. Label the post with the Beijing date instead.
date=$(TZ=Asia/Shanghai date +%Y-%m-%d)
target="content/posts/daily-$date.md"
new_body=$(strip_frontmatter "$newest")

# Digest header: pill tabs + ON AIR intro card (styled by
# assets/css/extended/digest.css with PaperMod theme variables).
# Templated from the digest's own counts and top item; no extra model call.
counts=$(printf '%s\n' "$new_body" | sed -n 's/.*从 \([0-9]*\) 条内容中筛选出 \([0-9]*\) 条.*/\1 \2/p' | head -1)
total=${counts%% *}
picked=${counts##* }
top_title=$(printf '%s\n' "$new_body" | sed -n 's/^1\. \[\([^]]*\)\](#item-tech-news-1).*/\1/p' | head -1)
top_title=$(printf '%s' "$top_title" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g')
if [ -n "$counts" ] && [ "$total" != "$picked" ]; then
  intro="早上好，$date。今天从 $total 条内容里筛出 $picked 条重要资讯，先看科技新闻，再看论文和新品。"
else
  intro="早上好，$date。今天的重要资讯已经筛好，先看科技新闻，再看论文和新品。"
fi
if [ -n "$top_title" ]; then
  highlight="先看头条。$top_title"
else
  highlight="先看头条。今天的科技新闻都在下面。"
fi
header=$(cat <<EOF
<div class="digest-head">
<nav class="digest-tabs">
<a class="digest-tab is-active" href="#科技新闻"><span class="digest-dot"></span>早报 07:23</a>
<a class="digest-tab" href="#ai-论文">AI 论文</a>
<a class="digest-tab" href="#product-hunt-新品">Product Hunt</a>
<a class="digest-tab" href="#量化">量化</a>
<a class="digest-tab" href="#科技博客">科技博客</a>
<a class="digest-tab" href="#博主动态">博主动态</a>
</nav>
<div class="digest-actions"><a class="digest-action" href="/sources/">信源</a><a class="digest-action" href="/feed-in/">投喂</a></div>
<section class="digest-onair">
<div class="digest-onair-label">ON AIR · 开场与快讯精选</div>
<div class="digest-host">Wang · 总主持</div>
<p>$intro</p>
<div class="digest-highlight">$highlight</div>
<p class="digest-onair-taste">品味宪章：深水区 Agent 工程 / 多代理 / 推理成本账单 / 开源实测；冷却区 纯公关 / 跑分刷榜 / 标题党。</p>
</section>
</div>
EOF
)

# Build the full post and compare whole files: the front matter template
# adds its own blank line, so comparing bare bodies gives false positives.
tmp=$(mktemp)
{
  printf -- '---\ntitle: "每日AI动态 - %s"\ndate: %s\ncategories: ["daily-ai-news"]\n---\n\n' "$date" "$date"
  printf '%s\n\n' "$header"
  printf '%s\n' "$new_body"
} > "$tmp"

if [ -f "$target" ] && cmp -s "$tmp" "$target"; then
  rm -f "$tmp"
  echo "NO_CHANGE $date"
  exit 0
fi
mv "$tmp" "$target"
echo "WROTE $target"
