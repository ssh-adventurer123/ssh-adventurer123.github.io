---
title: "信源"
date: 2026-12-26
---

日报每天从这些源里选内容，再按品味宪章评分筛选。点「减少」删掉某个源，或在下面增加新源；提交后助手在下次生成前处理，次日生效。

<div style="display:flex;gap:8px;margin:12px 0"><input id="src-new" placeholder="增加信息源：名称或网址，例如 机器之心 / https://…" style="flex:1;padding:8px 10px;border-radius:8px;border:1px solid var(--border);background:var(--entry);color:var(--primary)"><button class="src-btn" onclick="addSrc()">增加</button></div>

## 新闻与博客（RSS）

- **Simon Willison**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：Simon Willison')">减少</button>
- **vLLM Blog**（科技博客） <button class="src-btn" onclick="srcFeed('删源：vLLM Blog')">减少</button>
- **Semianalysis**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：Semianalysis')">减少</button>
- **GitHub Trending**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：GitHub Trending')">减少</button>
- **OpenAI News**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：OpenAI News')">减少</button>
- **Google DeepMind Blog**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：Google DeepMind Blog')">减少</button>
- **Hugging Face Blog**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：Hugging Face Blog')">减少</button>
- **Anthropic News**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：Anthropic News')">减少</button>
- **Cloudflare Blog**（科技博客） <button class="src-btn" onclick="srcFeed('删源：Cloudflare Blog')">减少</button>
- **GitHub Engineering Blog**（科技博客） <button class="src-btn" onclick="srcFeed('删源：GitHub Engineering Blog')">减少</button>
- **Meta Engineering**（科技博客） <button class="src-btn" onclick="srcFeed('删源：Meta Engineering')">减少</button>
- **Latent Space**（科技博客） <button class="src-btn" onclick="srcFeed('删源：Latent Space')">减少</button>
- **量子位**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：量子位')">减少</button>
- **V2EX 科技讨论**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：V2EX 科技讨论')">减少</button>
- **少数派**（科技博客） <button class="src-btn" onclick="srcFeed('删源：少数派')">减少</button>
- **阮一峰科技周刊**（科技博客） <button class="src-btn" onclick="srcFeed('删源：阮一峰科技周刊')">减少</button>
- **Lex Fridman 播客**（科技博客） <button class="src-btn" onclick="srcFeed('删源：Lex Fridman 播客')">减少</button>
- **Dwarkesh Podcast**（科技博客） <button class="src-btn" onclick="srcFeed('删源：Dwarkesh Podcast')">减少</button>
- **Karpathy 博客**（科技博客） <button class="src-btn" onclick="srcFeed('删源：Karpathy 博客')">减少</button>

## 其他源

- **Hacker News**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：Hacker News')">减少</button>
- **GitHub（karpathy 动态、vLLM/SGLang 发布）**（科技新闻） <button class="src-btn" onclick="srcFeed('删源：GitHub（karpathy 动态、vLLM/SGLang 发布）')">减少</button>
- **arXiv 论文**（AI 论文） <button class="src-btn" onclick="srcFeed('删源：arXiv 论文')">减少</button>
- **Product Hunt**（Product Hunt） <button class="src-btn" onclick="srcFeed('删源：Product Hunt')">减少</button>
- **量化博主（川沐/猫姐/华尔街没有名字/Nicola Duke/一起发财/Wei Paul/Serenity）**（量化） <button class="src-btn" onclick="srcFeed('删源：量化博主（川沐/猫姐/华尔街没有名字/Nicola Duke/一起发财/Wei Paul/Serenity）')">减少</button>
- **AI 博主（鸭基米德/宝玉/向阳乔木/东锡NLP）**（博主动态） <button class="src-btn" onclick="srcFeed('删源：AI 博主（鸭基米德/宝玉/向阳乔木/东锡NLP）')">减少</button>

<style>
.src-btn{padding:2px 12px;border:1px solid var(--border);border-radius:8px;background:var(--entry);color:var(--primary);cursor:pointer;font-size:13px;box-shadow:0 2px 0 var(--border)}
</style>
<script>
function srcFeed(t){
  var url='https://github.com/wrq-adventurer/wrq-adventurer.github.io/issues/new?title='+
    encodeURIComponent('投喂：'+t)+'&body='+encodeURIComponent(t);
  window.open(url,'_blank');
}
function addSrc(){
  var v=document.getElementById('src-new').value.trim();
  if(!v){alert('先写要增加的信息源名称或网址');return;}
  srcFeed('增源：'+v);
}
</script>
