---
title: "投喂"
date: 2026-12-26
---

日报推什么由品味宪章决定。想纠偏就投喂一句，例如「多推 Agent 工程落地，少推跑分」「量子位太水了，降权」「加上某某博主」。写完点按钮，会打开 GitHub 新建一条记录，助手看到后改宪章，次日生效。也可以直接在聊天里跟助手说，效果一样。

<textarea id="feed-text" rows="4" style="width:100%;padding:10px;border-radius:8px;border:1px solid var(--border);background:var(--entry);color:var(--primary)" placeholder="例如：多推推理成本和真实账单，少推厂商通稿"></textarea>

<button id="feed-btn" style="margin-top:10px;padding:8px 20px;border-radius:8px;border:1px solid var(--border);background:var(--primary);color:var(--theme);cursor:pointer">投喂给日报</button>

<script>
document.getElementById('feed-btn').onclick = function () {
  var t = document.getElementById('feed-text').value.trim();
  if (!t) { alert('先写一句想看什么 / 不想看什么'); return; }
  var url = 'https://github.com/wrq-adventurer/wrq-adventurer.github.io/issues/new?title=' +
    encodeURIComponent('投喂：' + t.slice(0, 40)) + '&body=' + encodeURIComponent(t);
  window.open(url, '_blank');
};
</script>
