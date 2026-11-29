---
title: "第一步：分词，文本怎么变成数字"
date: 2026-11-27
categories: ["llm-study-notes"]
tags: ["LLM", "大模型", "学习笔记", "推理", "分词"]
description: "大模型推理第一步：分词。文本怎么变成 token，再变成 token ID。"
---

这是 [大模型推理](/posts/llm-study-notes-inference/) 的第一步，隶属于 [LLM 学习笔记](/posts/llm-study-notes/)。上一页是[先修](/posts/llm-study-notes-inference-prerequisites/)。

这一页不堆文字：每个概念先看图、点一点，文字只用来解释图里发生了什么。

## 先看全图：文本怎么变成数字

点下面任意一个 token，看它一路变成什么。

<div style="border:1px solid #888;padding:14px;border-radius:8px;">
<p style="font-size:18px;">猫 &nbsp;吃 &nbsp;鱼</p>
<div id="flow-tokens"></div>
<div id="flow-visual" style="margin-top:10px;"></div>
<p id="flow-explain">点一个 token 试试。</p>
</div>
<script>
(function(){
  var toks=[{t:'猫',id:12,vec:[0.2,-0.5,0.8,0.1]},{t:'吃',id:45,vec:[-0.3,0.6,0.2,0.9]},{t:'鱼',id:78,vec:[0.7,0.1,-0.4,0.3]}];
  var el=document.getElementById('flow-tokens');
  el.innerHTML=toks.map(function(x,i){return '<button data-i="'+i+'" style="padding:10px 18px;margin:4px;font-size:16px;cursor:pointer;border-radius:8px;">'+x.t+'</button>';}).join('');
  function matrixTable(cells, label){
    var html='<p style="margin:8px 0 4px;">'+label+'</p><table style="border-collapse:collapse;text-align:center;">';
    html+='<tr>'+cells.map(function(c){return '<td style="border:1px solid #888;padding:8px 14px;">'+c+'</td>';}).join('')+'</tr></table>';
    return html;
  }
  el.querySelectorAll('button').forEach(function(b){
    b.addEventListener('click', function(){
      var idx=+b.getAttribute('data-i'), x=toks[idx];
      var idRow=matrixTable(toks.map(function(y,i){return '<strong>'+y.id+'</strong><br><span style="font-size:12px;">'+y.t+'</span>';}), 'token ID 矩阵：1 行 × 3 列，每个格子是一个 token 的 ID');
      var shapeRow='<p style="margin:8px 0 4px;">输入形状：1 行 × 3 列（1 个样本，3 个 token）</p><table style="border-collapse:collapse;text-align:center;"><tr><td style="border:1px solid #888;padding:8px 14px;background:#dbeafe;">猫</td><td style="border:1px solid #888;padding:8px 14px;">吃</td><td style="border:1px solid #888;padding:8px 14px;">鱼</td></tr></table>';
      var vecHtml='<p style="margin:8px 0 4px;">“'+x.t+'”的词向量：4 行 × 1 列（4 维，演示用），正数蓝色，负数红色</p><table style="border-collapse:collapse;">';
      x.vec.forEach(function(v){
        var w=Math.round(Math.abs(v)*100);
        var color=v>=0?'#2563eb':'#dc2626';
        vecHtml+='<tr><td style="border:1px solid #888;padding:6px 10px;">'+v+'</td><td style="border:1px solid #888;padding:6px 10px;width:120px;"><span style="display:inline-block;height:12px;width:'+w+'px;background:'+color+';"></span></td></tr>';
      });
      vecHtml+='</table>';
      document.getElementById('flow-visual').innerHTML=idRow+shapeRow+vecHtml;
      document.getElementById('flow-explain').textContent='点的是“'+x.t+'”，它的 ID 是 '+x.id+'，在上面那张 1 行 × 3 列的 ID 矩阵里就是第 '+(idx+1)+' 格。';
    });
  });
})();
</script>

一句话：模型只认识数字。分词把文字变成 token，再把 token 变成整数 ID，模型才能处理。没有这一步，文本进不了模型。

## Token 是什么：不是字，也不是词

Token 是**子词**：比字大、比词小的一段文本。

- 常见词整个是一个 token，比如“吃”
- 罕见词会被拆成几个 token
- 所有 token 的集合叫**词表（vocab）**，词表大小 vocab_size 是词表里 token 的个数

### 演示：词表越大，序列越短

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<label>词表大小 <input id="vocab-size" type="range" min="100" max="32000" step="100" value="10000" style="width:220px;"> <span id="vocab-size-val">10000</span></label>
<p id="vocab-out"></p>
</div>
<script>
(function(){
  var s=document.getElementById('vocab-size');
  function render(){
    var v=+s.value;
    document.getElementById('vocab-size-val').textContent=v;
    var seq = v<1000 ? 18 : v<5000 ? 12 : v<15000 ? 8 : 6;
    var bar='█'.repeat(seq);
    document.getElementById('vocab-out').textContent='同一段话，词表 '+v+' 时大约需要 '+seq+' 个 token：'+bar+'。词表越大，能整块表示的词越多，序列越短。TinyStories 用 10,000，OpenWebText 用 32,000。';
  }
  s.addEventListener('input', render); render();
})();
</script>

## 从字符到字节：一个字占几个字节

文本进分词器前有三层：字符 → Unicode 码点 → UTF-8 字节。BBPE 不直接处理字符，在字节上学合并规则。

点下面三个字，看它们的字节。

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<button class="utf-btn" data-ch="A" style="padding:10px 16px;margin:4px;cursor:pointer;">A</button>
<button class="utf-btn" data-ch="你" style="padding:10px 16px;margin:4px;cursor:pointer;">你</button>
<button class="utf-btn" data-ch="😀" style="padding:10px 16px;margin:4px;cursor:pointer;">😀</button>
<p id="utf-out">点一个字。</p>
</div>
<script>
(function(){
  var data={'A':{code:65,bytes:[65]},'你':{code:20320,bytes:[228,189,160]},'😀':{code:128512,bytes:[240,159,152,128]}};
  document.querySelectorAll('.utf-btn').forEach(function(b){
    b.addEventListener('click', function(){
      var d=data[b.getAttribute('data-ch')];
      var boxes=d.bytes.map(function(x){return '<span style="display:inline-block;border:1px solid #888;border-radius:4px;padding:4px 8px;margin:2px;">'+x+'</span>';}).join('');
      document.getElementById('utf-out').innerHTML='“'+b.getAttribute('data-ch')+'”的 Unicode 码点是 '+d.code+'，UTF-8 占 '+d.bytes.length+' 个字节：'+boxes;
    });
  });
})();
</script>

记住这张图：ASCII 1 个字节，中文 3 个，emoji 4 个。字节级分词的基础单位是字节，只有 256 种可能，初始词表就是 0~255，任意文本都能覆盖，不会出现未知字符。这就是为什么用 UTF-8，不用 UTF-16 / UTF-32：后者基础单位更大、初始词表大得多，还浪费。

### 逐字节解码为什么是错的

一个中文占 3 个字节，单独一个字节解不出来。`b = "你".encode("utf-8")` 是 `[228, 189, 160]`，逐字节解码时第一个字节 228 就失败。正确做法是整个字节串一起解码：`b.decode("utf-8")`。一个怎么解都错的两字节序列：`b"\xff\xff"`，0xff 不是合法的 UTF-8 起始字节。

## BPE：高频的先合成一个 token

字节级分词能覆盖任意文本，但序列太长。BPE 反复合并最高频的相邻一对，用更大的词表换更短的序列。

### 演示：合并一步，看序列怎么变短

语料是 low、low、lower。点“合并一步”，出现次数最多的一对合成一个新 token。

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<button id="bpe-step" style="padding:6px 12px;cursor:pointer;">合并一步</button>
<button id="bpe-reset" style="padding:6px 12px;cursor:pointer;">重来</button>
<p id="bpe-out">当前：l o w | l o w | l o w e r</p>
</div>
<script>
(function(){
  var words=[['l','o','w'],['l','o','w'],['l','o','w','e','r']];
  var step=0;
  function render(){
    document.getElementById('bpe-out').textContent='第 '+step+' 轮：'+words.map(function(w){return w.join(' ');}).join(' | ');
  }
  function countPairs(){
    var c={};
    words.forEach(function(w){ for(var i=0;i<w.length-1;i++){ var p=w[i]+'+'+w[i+1]; c[p]=(c[p]||0)+1; } });
    var best=null, bestN=0;
    Object.keys(c).forEach(function(p){ if(c[p]>bestN || (c[p]===bestN && best!==null && p>best)){ bestN=c[p]; best=p; } });
    return {pair:best, n:bestN};
  }
  document.getElementById('bpe-step').addEventListener('click', function(){
    var r=countPairs();
    if(!r.pair){ document.getElementById('bpe-out').textContent='没有可合并的 pair 了。'; return; }
    var parts=r.pair.split('+');
    words=words.map(function(w){
      var out=[];
      for(var i=0;i<w.length;i++){
        if(i<w.length-1 && w[i]===parts[0] && w[i+1]===parts[1]){ out.push(parts[0]+parts[1]); i++; }
        else out.push(w[i]);
      }
      return out;
    });
    step++;
    document.getElementById('bpe-out').textContent='第 '+step+' 轮：合并了 "'+parts[0]+'" + "'+parts[1]+'"（出现 '+r.n+' 次），现在是 '+words.map(function(w){return w.join(' ');}).join(' | ');
  });
  document.getElementById('bpe-reset').addEventListener('click', function(){ words=[['l','o','w'],['l','o','w'],['l','o','w','e','r']]; step=0; render(); });
  render();
})();
</script>

第一轮 `l o` 和 `o w` 都出现 3 次，平局取字节序更大的 pair，所以先合并 `o w`。合并完再完整遍历所有片段、重新统计、再选、再合并，重复多轮，直到词表达到目标大小。

### 合并前先预分词：GPT-2 正则怎么切

BPE 只在每一段内部合并，绝不跨段。下面这句话，颜色不同就是不同的段。

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<p style="font-size:16px;"><span style="background:#dbeafe;padding:2px 4px;">some</span><span style="background:#fee2e2;padding:2px 4px;"> text</span><span style="background:#dcfce7;padding:2px 4px;"> that</span><span style="background:#fef3c7;padding:2px 4px;"> i</span><span style="background:#ede9fe;padding:2px 4px;">'ll</span><span style="background:#dbeafe;padding:2px 4px;"> pre</span><span style="background:#fee2e2;padding:2px 4px;">-</span><span style="background:#dcfce7;padding:2px 4px;">tokenize</span></p>
<p>规律：字母连在一起、数字连在一起、空格跟着后面的词走、缩写 <code>'ll</code> 单独成段。特殊 token 比如 <code>&lt;|endoftext|&gt;</code> 更早一步就被切出来，整体保留，不参与合并。</p>
</div>

<details>
<summary>想看代码：train_bpe 长什么样（点开）</summary>

```python
def train_bpe(input_path, vocab_size, special_tokens):
    # 1. 初始化词表：256 个基础字节 + 特殊 token
    # 2. 预分词：特殊 token 切分，再用 GPT-2 正则
    # 3. 合并循环：统计 pair → 选最高频 → 合并 → 再遍历替换
    # 返回 (vocab, merges)
    pass
```

TinyStories：`train_bpe("data/TinyStories/TinyStoriesV2-GPT4-train.txt", 10000, ["<|endoftext|>"])`
OpenWebText：`train_bpe("data/openwebtext/owt_train.txt", 32000, ["<|endoftext|>"])`
产物是 `vocab.json` 和 `merge.txt`，下一节载入它们做编码和解码。

</details>

## 编码和解码：来回走一遍

编码是文本 → token ID，解码是 token ID → 文本，是一条路的两个方向。下面用“猫 吃 鱼”一步一步走，点“下一步”看每一步发生了什么。

<div style="border:1px solid #888;padding:14px;border-radius:8px;">
<p id="ed-stage-label" style="font-weight:bold;">第 0 步 / 共 6 步：原始文本</p>
<div id="ed-progress" style="margin:8px 0;"></div>
<div id="ed-visual" style="min-height:90px;padding:10px;border:1px dashed #888;border-radius:6px;"></div>
<p id="ed-explain">一句话“猫 吃 鱼”，还没进分词器。</p>
<button id="ed-prev" style="padding:6px 12px;cursor:pointer;">← 上一步</button>
<button id="ed-next" style="padding:6px 12px;cursor:pointer;">下一步 →</button>
<button id="ed-reset" style="padding:6px 12px;cursor:pointer;">重来</button>
</div>
<script>
(function(){
  function chip(t, color, sub){
    return '<span style="display:inline-block;padding:8px 12px;margin:3px;border-radius:8px;background:'+color+';color:#fff;">'+t+(sub?'<br><span style="font-size:12px;">'+sub+'</span>':'')+'</span>';
  }
  function bytebox(n){
    return '<span style="display:inline-block;border:1px solid #888;border-radius:4px;padding:4px 6px;margin:2px;">'+n+'</span>';
  }
  var stages=[
    {title:'第 0 步 / 共 6 步：原始文本', visual:'<span style="font-size:20px;">猫 吃 鱼</span>', explain:'一句话“猫 吃 鱼”，还没进分词器。'},
    {title:'第 1 步 / 共 6 步：预分词', visual:chip('猫','#2563eb')+chip('吃','#dc2626')+chip('鱼','#059669'), explain:'预分词先把文本切成段：没有特殊 token，GPT-2 正则按字切开，得到 3 个段：猫、吃、鱼。BPE 只在每一段内部合并，绝不跨段。'},
    {title:'第 2 步 / 共 6 步：字节映射', visual:chip('猫','#2563eb','字节')+bytebox(231)+bytebox(140)+bytebox(171)+'<br>'+chip('吃','#dc2626','字节')+bytebox(229)+bytebox(144)+bytebox(131)+'<br>'+chip('鱼','#059669','字节')+bytebox(233)+bytebox(177)+bytebox(188), explain:'每个字变成 UTF-8 字节，再逐字节映射为基础 token ID。猫是 3 个字节 [231, 140, 171]，吃是 [229, 144, 131]，鱼是 [233, 177, 188]。一共 9 个字节。'},
    {title:'第 3 步 / 共 6 步：BPE 合并', visual:chip('猫','#2563eb','ID 12')+chip('吃','#dc2626','ID 45')+chip('鱼','#059669','ID 78'), explain:'在每一段里反复选 merges 中 rank 最小的相邻 pair 合并：猫的 3 个字节合成一个 token，ID 是 12；吃合成 45；鱼合成 78。9 个字节变成了 3 个 token。'},
    {title:'第 4 步 / 共 6 步：拼接成 ID 序列', visual:'<p style="margin:4px 0;">ID 矩阵：1 行 × 3 列</p><table style="border-collapse:collapse;text-align:center;"><tr><td style="border:1px solid #888;padding:8px 14px;background:#dbeafe;"><strong>12</strong><br><span style="font-size:12px;">猫</span></td><td style="border:1px solid #888;padding:8px 14px;"><strong>45</strong><br><span style="font-size:12px;">吃</span></td><td style="border:1px solid #888;padding:8px 14px;"><strong>78</strong><br><span style="font-size:12px;">鱼</span></td></tr></table><p style="margin:4px 0;">1 行是 1 个样本，3 列是 3 个 token，这张表就是模型收到的输入。</p>', explain:'把 3 段的 ID 拼在一起，得到上面这张 1 行 × 3 列的表。模型拿到的是这个整数表，不是文字。'},
    {title:'第 5 步 / 共 6 步：解码，走回去', visual:chip('12','#2563eb')+'→'+bytebox(231)+bytebox(140)+bytebox(171)+'<br>'+chip('45','#dc2626')+'→'+bytebox(229)+bytebox(144)+bytebox(131)+'<br>'+chip('78','#059669')+'→'+bytebox(233)+bytebox(177)+bytebox(188)+'<br><span style="font-size:18px;">→ 猫 吃 鱼</span>', explain:'解码反过来走：查词表把每个 ID 变回字节串，拼在一起，再用 UTF-8 解码成文本，又回到了“猫 吃 鱼”。非法字节用 errors="replace" 兜底。'},
    {title:'第 6 步 / 共 6 步：走完了', visual:'<span style="font-size:18px;">猫 吃 鱼 → 下面这张 1 行 × 3 列的 ID 表 → 猫 吃 鱼</span><table style="border-collapse:collapse;text-align:center;margin-top:8px;"><tr><td style="border:1px solid #888;padding:8px 14px;"><strong>12</strong><br><span style="font-size:12px;">猫</span></td><td style="border:1px solid #888;padding:8px 14px;"><strong>45</strong><br><span style="font-size:12px;">吃</span></td><td style="border:1px solid #888;padding:8px 14px;"><strong>78</strong><br><span style="font-size:12px;">鱼</span></td></tr></table>', explain:'编码和解码是一条路的两个方向：去的时候文字变数字，回的时候数字变文字。'}
  ];
  var i=0;
  var names=['原始','预分词','字节','合并','拼接','解码','走完'];
  function render(){
    document.getElementById('ed-stage-label').textContent=stages[i].title;
    document.getElementById('ed-visual').innerHTML=stages[i].visual;
    document.getElementById('ed-explain').textContent=stages[i].explain;
    document.getElementById('ed-progress').innerHTML=names.map(function(n,k){return '<span style="padding:3px 7px;margin:2px;border-radius:12px;background:'+(k===i?'#2563eb':'#ddd')+';color:'+(k===i?'#fff':'#000')+';font-size:12px;">'+n+'</span>';}).join('→');
  }
  document.getElementById('ed-next').addEventListener('click', function(){ if(i<stages.length-1){ i++; render(); } });
  document.getElementById('ed-prev').addEventListener('click', function(){ if(i>0){ i--; render(); } });
  document.getElementById('ed-reset').addEventListener('click', function(){ i=0; render(); });
  render();
})();
</script>

编码四步：预分词（特殊 token 先切出来）→ 字节映射（逐字节变基础 token ID）→ BPE 合并（选 merges 里 rank 最小的 pair 反复合）→ 拼接成完整 ID 序列。解码三步：查词表变回字节串 → 拼在一起 → UTF-8 解码成文本，非法字节用 `errors="replace"` 兜底。

<details>
<summary>想看代码：Tokenizer 类长什么样（点开）</summary>

```python
class Tokenizer:
    def __init__(self, vocab=None, merges=None, special_tokens=None):
        pass  # vocab：ID → 字节串；merges：按创建顺序的合并规则
    def from_files(self, vocab_filepath, merges_filepath, special_tokens=None):
        pass  # 载入 vocab.json 和 merge.txt
    def encode(self, text: str) -> list[int]:
        pass  # 文本 → token ID 列表
    def decode(self, ids: list[int]) -> str:
        pass  # token ID 列表 → 文本
```

</details>


## 编号之后：ID 怎么变成向量

分词到这里，文字已经变成了编号：“猫 吃 鱼”变成了 1 行 × 3 列的 ID 表 [12, 45, 78]。但编号只是词表里的位置，像学号。模型要做的是乘法、加法、点积，拿学号来算没有意义。

这一节回答：**怎么把一个编号，变成一个能参与计算、而且带着含义的向量？**答案是查一张表。这张表叫**嵌入表**，查出来的向量叫**词嵌入**。

下面这一节统一换成 TinyLM 的例子，词表 V = 6，嵌入维度 d = 4，词和编号固定如下，全节通用（和上面“猫 吃 鱼”的词表不是同一张表，数字不要混着看）：

| 词 | 我 | 爱 | 学 | AI | 推理 | &lt;eos&gt; |
| --- | --- | --- | --- | --- | --- | --- |
| 编号 id | 0 | 1 | 2 | 3 | 4 | 5 |

### 为什么不能直接用编号，也不能用独热向量

**（1）直接用编号：数字自带了假的大小和距离。**算一下距离：推理 − 爱 = 4 − 1 = **3**，AI − 爱 = 3 − 1 = **2**，推理 − AI = 4 − 3 = **1**。按编号看，“推理”和“AI”只差 1，很近；“爱”离它们很远。大小也一样假：推理的编号 4 是爱的编号 1 的 4 倍。这些关系完全是分词时编号的顺序碰巧造成的，没有任何语言上的意义。模型拿编号直接做乘法、加法，就会把这些虚假关系当真。

**（2）独热向量：平等得过了头，而且太长。**词表有 V 个 token，就用一个 V 维向量，第 id 位是 1，其余全是 0。TinyLM 里，“爱”（编号 1）就是 (0, 1, 0, 0, 0, 0)。这样所有 token 一律平等，没有谁大谁小。但任意两个不同的独热向量，点积都是 0：爱 · 学 = 0×0 + 1×0 + 0×1 + 0×0 + 0×0 + 0×0 = **0**，我 · 爱 = 1×0 + 0×1 + 0×0 + 0×0 + 0×0 + 0×0 = **0**，余弦相似度也是 0。在独热向量眼里，任意两个词的距离都一模一样，没有“相近”的概念。而且向量太长：Llama-3 的词表有 128256 个 token，每个独热向量就有 128256 维，几乎全是 0。

我们想要的折中是：**每个 token 一个不太长的向量（玩具模型是 4 维，大模型比如 4096 维），每一维都是可以调整的实数，意思相近的 token，向量也相近。**这就是下面要讲的嵌入表。

### 查表就是矩阵乘法

准备一张 V 行、d 列的表 E，叫嵌入表。第 i 行就是编号为 i 的 token 的向量。要把编号变成向量，就取出表里对应的那一行：

$x = E[id]$

**1. 准备两张表（形状先对上）**

左边是“爱”的独热向量 v，形状 1 × 6，只有第 1 列是 1，其余全是 0：

| v = | 0 | **1** | 0 | 0 | 0 | 0 |
| --- | --- | --- | --- | --- | --- | --- |

右边是嵌入表 E，形状 6 × 4：

|  | 第 1 列 | 第 2 列 | 第 3 列 | 第 4 列 |  |
| --- | --- | --- | --- | --- | --- |
| 第 0 行 | 0.7 | −0.6 | −0.9 | 0.3 | ← 我 |
| 第 1 行 | **−0.3** | **−0.1** | **−0.8** | **−0.2** | ← 爱 |
| 第 2 行 | 0.3 | −0.3 | 0.6 | 0.6 | ← 学 |
| 第 3 行 | 0.4 | 0.8 | 0.4 | −0.6 | ← AI |
| 第 4 行 | 0.7 | 0.3 | −0.8 | −0.4 | ← 推理 |
| 第 5 行 | −0.6 | 0.9 | 0.4 | 0.8 | ← &lt;eos&gt; |

形状检查：**(1 × 6) × (6 × 4) = (1 × 4)**，结果必然是一个 1 行 4 列的向量。

**2. 逐列点积计算（“行乘列”法则）**

矩阵乘法的规则是：用左边的“行”，去挨个点乘右边的“每一列”。因为右边有 4 列，我们就做 4 次点积，算出结果的 4 个数字。点按钮一格一格看：

<div style="border:1px solid #888;padding:14px;border-radius:8px;">
<button onclick="showMmStep(0)" style="padding:6px 12px;margin:2px;cursor:pointer;">第 1 个数</button>
<button onclick="showMmStep(1)" style="padding:6px 12px;margin:2px;cursor:pointer;">第 2 个数</button>
<button onclick="showMmStep(2)" style="padding:6px 12px;margin:2px;cursor:pointer;">第 3 个数</button>
<button onclick="showMmStep(3)" style="padding:6px 12px;margin:2px;cursor:pointer;">第 4 个数</button>
<button onclick="showMmStep(3)" style="padding:6px 12px;margin:2px;cursor:pointer;">全部完成</button>
<button onclick="resetMmSteps()" style="padding:6px 12px;margin:2px;cursor:pointer;">重置</button>
<div class="emb-mm-step" id="emb-mm-0" style="display:none;border:1px solid #ddd;border-radius:8px;padding:12px;margin:10px 0;"><strong>算结果第 1 个数（v 乘以 E 的第 1 列）：</strong><br>(0 × 0.7) + (<strong>1 × −0.3</strong>) + (0 × 0.3) + (0 × 0.4) + (0 × 0.7) + (0 × −0.6) = <strong>−0.3</strong><br>只有乘 1 的那一项留了下来，等于 E 第 1 行、第 1 列的数。</div>
<div class="emb-mm-step" id="emb-mm-1" style="display:none;border:1px solid #ddd;border-radius:8px;padding:12px;margin:10px 0;"><strong>算结果第 2 个数（v 乘以 E 的第 2 列）：</strong><br>(0 × −0.6) + (<strong>1 × −0.1</strong>) + (0 × −0.3) + (0 × 0.8) + (0 × 0.3) + (0 × 0.9) = <strong>−0.1</strong></div>
<div class="emb-mm-step" id="emb-mm-2" style="display:none;border:1px solid #ddd;border-radius:8px;padding:12px;margin:10px 0;"><strong>算结果第 3 个数（v 乘以 E 的第 3 列）：</strong><br>(0 × −0.9) + (<strong>1 × −0.8</strong>) + (0 × 0.6) + (0 × 0.4) + (0 × −0.8) + (0 × 0.4) = <strong>−0.8</strong></div>
<div class="emb-mm-step" id="emb-mm-3" style="display:none;border:1px solid #ddd;border-radius:8px;padding:12px;margin:10px 0;"><strong>算结果第 4 个数（v 乘以 E 的第 4 列）：</strong><br>(0 × 0.3) + (<strong>1 × −0.2</strong>) + (0 × 0.6) + (0 × −0.6) + (0 × −0.4) + (0 × 0.8) = <strong>−0.2</strong></div>
<div id="emb-mm-final" style="display:none;"><p>把这 4 个数拼起来，最终结果是 [−0.3, −0.1, −0.8, −0.2]。抬头对照一下上面矩阵 E 的第 1 行（爱）——<strong>一模一样，一个小数点都不差。</strong></p><p style="text-align:center;font-size:18px;"><strong>onehot(id) · E = E 的第 id 行</strong></p></div>
</div>
<script>
function showMmStep(i){
  var els=document.querySelectorAll('.emb-mm-step');
  els.forEach(function(e,j){ e.style.display = (j<=i) ? 'block':'none'; });
  document.getElementById('emb-mm-final').style.display = (i>=3) ? 'block':'none';
}
function resetMmSteps(){
  document.querySelectorAll('.emb-mm-step').forEach(function(e){ e.style.display='none'; });
  document.getElementById('emb-mm-final').style.display='none';
}
function showTrain(which){
  document.getElementById('emb-train-before').style.display = (which==='before') ? 'block':'none';
  document.getElementById('emb-train-after').style.display = (which==='after') ? 'block':'none';
}
</script>

**3. 推广到一整句话（多行同时乘）**

如果输入不是一个词，而是一句话，比如“我爱学 AI”（4 个词，编号 [0, 1, 2, 3]）：把 4 个词的独热向量上下叠在一起，变成一个 4 × 6 的大矩阵（每行一个词），乘以 6 × 4 的 E，得到 4 × 4 的 X。形状检查：**(4 × 6) × (6 × 4) = (4 × 4)**。

|  | 第 1 列 | 第 2 列 | 第 3 列 | 第 4 列 |  |
| --- | --- | --- | --- | --- | --- |
| 第 0 行 | 0.7 | −0.6 | −0.9 | 0.3 | ← 我 |
| 第 1 行 | −0.3 | −0.1 | −0.8 | −0.2 | ← 爱 |
| 第 2 行 | 0.3 | −0.3 | 0.6 | 0.6 | ← 学 |
| 第 3 行 | 0.4 | 0.8 | 0.4 | −0.6 | ← AI |

这张 X 和直接查表完全相同：第 0 行是 E 的第 0 行，第 1 行是 E 的第 1 行，依此类推。一句话有 s 个 token，查表的结果就是 s × d 的矩阵，每一行是一个 token 的向量。这就是模型真正的输入，后面所有的计算都从这里开始。

**这告诉我们两件事。第一，嵌入层就是一个线性层：没有偏置，输入是独热向量，权重矩阵就是 E。**所以它的参数可以和其他权重一样，用反向传播和梯度下降来训练。**第二，实际计算时从不真的去乘那个几乎全是 0 的独热向量。**那样做 V 倍的乘法，结果却只是取一行。直接取行，又快又省。反向传播时也一样：一个 token 的梯度只会加回到它自己那一行上。上面这句“我爱学 AI”里，只有第 0、1、2、3 行收到梯度，第 4 行（推理）和第 5 行（&lt;eos&gt;）这一步收不到梯度，原样不动。

### 嵌入是学出来的

TinyLM 的嵌入表是随机生成的，“我”的向量 (0.7, −0.6, −0.9, 0.3) 没有任何含义。嵌入里的“含义”从哪来？从训练来。

**在一份很小的语料上真正训练一个模型。**语料是 16 种简单的句子，有的重复几遍，一共 14 个不同的词（含句号）：小猫 吃 鱼 · 小狗 吃 骨头 · 我 吃 苹果 · 我 吃 香蕉 · 你 学 推理 · 我 喜欢 小猫 · 我 学 AI ……

模型的任务是：**看前两个词，预测下一个词。**比如看到“小猫 吃”，要预测“鱼”。它的结构是：两个词各查一次嵌入表（每个词 8 维），拼成 16 维，经过一个线性层和 ReLU，再经过一个线性层，得到 14 个词的打分，用交叉熵训练。下一讲会细讲这个“预测下一个词”的任务，这里只关心训练完以后，嵌入表变成了什么样。

**训练前后：最像的词变了。**点下面切换，看同一个词在训练前和训练后，和谁最像（余弦相似度，在 8 维里算的）：

<div style="border:1px solid #888;padding:14px;border-radius:8px;">
<button onclick="showTrain('before')" style="padding:6px 12px;margin:2px;cursor:pointer;">训练前</button>
<button onclick="showTrain('after')" style="padding:6px 12px;margin:2px;cursor:pointer;">训练后</button>
<div id="emb-train-before">
<table style="border-collapse:collapse;text-align:center;">
<tr><th style="border:1px solid #888;padding:6px 10px;">词</th><th style="border:1px solid #888;padding:6px 10px;">最像的第 1 个</th><th style="border:1px solid #888;padding:6px 10px;">第 2 个</th><th style="border:1px solid #888;padding:6px 10px;">第 3 个</th></tr>
<tr><th style="border:1px solid #888;padding:6px 10px;">苹果</th><td style="border:1px solid #888;padding:6px 10px;">学 0.67</td><td style="border:1px solid #888;padding:6px 10px;">香蕉 0.33</td><td style="border:1px solid #888;padding:6px 10px;">你 0.27</td></tr>
<tr><th style="border:1px solid #888;padding:6px 10px;">我</th><td style="border:1px solid #888;padding:6px 10px;">骨头 0.69</td><td style="border:1px solid #888;padding:6px 10px;">推理 0.47</td><td style="border:1px solid #888;padding:6px 10px;">吃 0.39</td></tr>
</table>
<p>训练前，嵌入是随机数，和“苹果”最像的是“学”，毫无道理；和“我”最像的是“骨头”，也是碰巧。</p>
</div>
<div id="emb-train-after" style="display:none;">
<table style="border-collapse:collapse;text-align:center;">
<tr><th style="border:1px solid #888;padding:6px 10px;">词</th><th style="border:1px solid #888;padding:6px 10px;">最像的第 1 个</th><th style="border:1px solid #888;padding:6px 10px;">第 2 个</th><th style="border:1px solid #888;padding:6px 10px;">第 3 个</th></tr>
<tr><th style="border:1px solid #888;padding:6px 10px;">苹果</th><td style="border:1px solid #888;padding:6px 10px;background:#ffe08a;">香蕉 0.99</td><td style="border:1px solid #888;padding:6px 10px;background:#ffe08a;">鱼 0.97</td><td style="border:1px solid #888;padding:6px 10px;background:#ffe08a;">AI 0.93</td></tr>
<tr><th style="border:1px solid #888;padding:6px 10px;">我</th><td style="border:1px solid #888;padding:6px 10px;background:#ffe08a;">你 0.64</td><td style="border:1px solid #888;padding:6px 10px;">骨头 0.33</td><td style="border:1px solid #888;padding:6px 10px;">推理 0.28</td></tr>
</table>
<p>训练后，和“苹果”最像的变成了“香蕉”“鱼”“AI”；和“我”最像的变成了“你”。</p>
</div>
</div>

**为什么会聚在一起。**苹果、香蕉、鱼、骨头、AI、推理在语料里的“作用”完全一样：都出现在句子的末尾，前面是“吃”“学”“喜欢”，后面跟着句号。模型用前两个词预测下一个词，当这些词作为前文出现时，下一个词都是句号，模型没有理由区分它们，于是它们的嵌入被推到了一起。“我”和“你”也类似：后面都可以接“吃”“喜欢”“学”，只是“我”更常学 AI、“你”更常学推理，所以相似但不完全相同。

有意思的是“小猫”和“小狗”并没有靠在一起。在这份语料里，小猫吃鱼，小狗吃骨头，作为前文时它们引出的下一个词不同，模型必须把它们区分开。

这就是嵌入的“含义”的本质：**两个词的嵌入相近，是因为它们在上下文中的作用相近。**语言学里有一句老话：要了解一个词，就看它周围的词（分布假说）。大模型在海量文本上训练，嵌入学到的是一种比我们这个小例子丰富得多的“作用”：词性、意思、情感色彩、领域……每一种都对应向量空间里的某些方向。


### 模型学到的就是统计规律

上面那个小模型是怎么训练的？**看前两个词，预测下一个词。**它的输出不是一个词，而是一个概率分布：词表里每个 token 各有一个概率，加起来是 1，也就是 $P$(下一个 token | 前面所有的 token)。点一个前缀，看模型给出的概率，和语料里数出来的频率对照一下：

<div style="border:1px solid #888;padding:14px;border-radius:8px;">
<button onclick="showFreq('f0')" style="padding:6px 12px;margin:2px;cursor:pointer;">。 。</button>
<button onclick="showFreq('f1')" style="padding:6px 12px;margin:2px;cursor:pointer;">我 吃</button>
<button onclick="showFreq('f2')" style="padding:6px 12px;margin:2px;cursor:pointer;">小猫 吃</button>
<button onclick="showFreq('f3')" style="padding:6px 12px;margin:2px;cursor:pointer;">我 学</button>
<button onclick="showFreq('f4')" style="padding:6px 12px;margin:2px;cursor:pointer;">你 学</button>
<div class="freq-panel" id="freq-f0" style="display:none;margin-top:10px;"><strong>前缀“。 。”（句子开头，前面不够两个词，用句号补齐）：</strong><br>模型：我 0.416、你 0.25、小猫 0.167<br>语料：24 句话里 10 句以“我”开头、6 句以“你”开头、4 句以“小猫”开头，也就是 10/24、6/24、4/24。</div>
<div class="freq-panel" id="freq-f1" style="margin-top:10px;"><strong>前缀“我 吃”：</strong><br>模型：苹果 0.501、香蕉 0.499<br>语料：“我 吃”后面是苹果 2 次、香蕉 2 次，也就是 2/4、2/4。</div>
<div class="freq-panel" id="freq-f2" style="display:none;margin-top:10px;"><strong>前缀“小猫 吃”：</strong><br>模型：鱼 1.0<br>语料：小猫只吃过鱼，3/3。</div>
<div class="freq-panel" id="freq-f3" style="display:none;margin-top:10px;"><strong>前缀“我 学”：</strong><br>模型：AI 0.667、推理 0.333<br>语料：“我学 AI”出现 2 次、“我学推理”1 次，也就是 2/3、1/3。</div>
<div class="freq-panel" id="freq-f4" style="display:none;margin-top:10px;"><strong>前缀“你 学”：</strong><br>模型：推理 0.666、AI 0.334<br>语料：和“我 学”正好反过来，“你学推理”2 次、“你学 AI”1 次，也就是 2/3、1/3。</div>
<p>模型给出的概率，几乎就是语料里的频率。训练的结果，是让模型记住了“什么后面跟着什么、跟多少次”的统计规律。</p>
</div>
<script>
function showFreq(id){
  document.querySelectorAll('.freq-panel').forEach(function(e){ e.style.display='none'; });
  document.getElementById('freq-'+id).style.display='block';
}
</script>

**这个小模型有个明显的局限：它只看最后两个词。**把前缀拼成“我 喜欢 小猫 。 小猫 吃”，更早的词全部变淡，它只看“小猫 吃”。如果语料里有“小猫 在 河边 吃”这样隔了几个词的句子，它就无能为力了。真实的大模型能看前面几千、几万甚至上百万个 token，这正是注意力机制要解决的问题，见第四步。

还有一点值得先记下：就算模型完全学会了这些频率，“我 吃”后面是苹果还是香蕉，仍然只能五五开，每次都要付出 $-\ln 0.5 \approx 0.69$ 的损失。语言本身就是不确定的，损失不可能降到 0。交叉熵和困惑度的具体算法，留给大模型训练那部分再算。


### 到了大模型里

Llama-3-8B 的嵌入表是 128256 × 4096，约 5.25 亿个参数，用 BF16 存约 0.98 GiB。每个 token 被表示成 4096 维空间里的一个点。

查表本身几乎不花计算：每个 token 只是从显存里读出 4096 个数，8 KiB。和后面动辄几千万次乘加的线性层相比，可以忽略不计。但整张表必须放在显存里，因为下一个 token 是什么，事先不知道。多卡推理用张量并行时，嵌入表通常也会按词表切开，分到各张卡上。

嵌入表还有一个“镜像”：模型最后的输出层要把一个 4096 维的向量变成 128256 个词的打分，它的权重也是 4096 × 128256。有的模型让这两张表共用同一份参数，叫**权重绑定**，能省下一份参数；Llama-3-8B 没有绑定，两张表各自训练，合起来约 10.5 亿个参数。权重绑定的细节见[第五步：拼成完整的模型](/posts/llm-study-notes-inference-full-model/)。

### 容易混淆的地方

1. **嵌入的单独一维一般没有明确的意思。**我们说“意思相近的词向量相近”，指的是整个向量的方向和距离，而不是“第 3 维代表动物”。训练只关心整体效果，含义通常分散在很多维度的组合里。
2. **同一个词，嵌入永远是同一个向量。**“苹果”不管出现在“我吃苹果”还是“苹果发布了新手机”里，查表查出来的都是同一行。区分这两种意思，是后面的注意力层的工作（见[第四步](/posts/llm-study-notes-inference-transformer-block/)）：它根据上下文，把每个词的向量改造成“在这句话里”的意思。
3. **嵌入里没有位置信息。**“我爱你”和“你爱我”查出来的是同一组向量，只是顺序不同。模型怎么知道谁在前、谁在后，要靠位置编码和 RoPE（见第四步）。

查完表为什么要乘 √d_model，以及训练时为什么要随机丢掉一些数，见[第三步：最基础的两个模块](/posts/llm-study-notes-inference-linear-embedding/)。


## 自测：分词过关了吗

先自己答，答完再对答案。

### 第 1 题

“猫 吃 鱼”分词后，输入形状是多少？

<details>
<summary>点开看解析和答案</summary>

3 个 token，输入是一张 1 行 × 3 列的表：

| 猫 | 吃 | 鱼 |
| --- | --- | --- |
| 12 | 45 | 78 |

1 行是 batch_size（1 个样本），3 列是 sequence_length（3 个 token）。模型拿到的是这张整数表，不是文字。

</details>

### 第 2 题

`A`、`你`、`😀` 各占几个 UTF-8 字节？

<details>
<summary>点开看解析和答案</summary>

`A` 占 1 个字节（65），`你` 占 3 个字节（228, 189, 160），`😀` 占 4 个字节（240, 159, 152, 128）。ASCII 1 个字节，中文 3 个，emoji 4 个。

</details>

### 第 3 题

BPE 合并时，频次最高的 pair 被合并后，下一步干什么？

<details>
<summary>点开看解析和答案</summary>

再次完整遍历所有片段，替换本轮选中的 pair，然后重新统计、再选、再合并，重复多轮，直到词表大小达到目标值。不是合并一次就完事。

</details>

### 第 4 题

特殊 token `<|endoftext|>` 会参与 BPE 合并吗？

<details>
<summary>点开看解析和答案</summary>

不会。它在预分词第一步就被切出来，整体保留、直接映射为对应 ID，不进入普通片段和 pair 统计，也不参与合并。

</details>

### 第 5 题

`decode` 时遇到非法 UTF-8 字节怎么办？

<details>
<summary>点开看解析和答案</summary>

用 `bytes.decode("utf-8", errors="replace")` 兜底，把解不出来的字节替换掉，而不是直接报错。编码时不会遇到这个问题，解码模型输出时才可能遇到。

</details>

全答得出来，分词就过了。

---

下一步：[第二步：Transformer 整体长什么样](/posts/llm-study-notes-inference-transformer-overview/)

回目录：[大模型推理](/posts/llm-study-notes-inference/)
