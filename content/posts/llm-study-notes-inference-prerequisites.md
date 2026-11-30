---
title: "先修"
date: 2026-11-27
categories: ["llm-study-notes"]
tags: ["LLM", "大模型", "学习笔记", "推理", "先修"]
description: "大模型推理的先修：数学、Python、PyTorch 与 Tensor 运算。"
---

这是 [大模型推理](/posts/llm-study-notes-inference/) 的先修，隶属于 [LLM 学习笔记](/posts/llm-study-notes/)。只讲推理要用的那部分，不讲训练。

先修要过五关，每关都有图和能点的演示，全部过完再进第一步分词：

| 关 | 内容 | 过关标准 |
| --- | --- | --- |
| 0.0 | 大模型基本工作原理 | 能说出输入怎么变成下一个词 |
| 0.1 | 数学基础 | 能算导数、梯度、向量点积、矩阵乘法、softmax，会看浮点误差和 FLOPs 账 |
| 0.2 | Python 基础 | 能看懂类、self、分片、循环 |
| 0.3 | PyTorch 基础 | 能看懂 tensor、shape、device、nn.Module |
| 1.2 | Tensor 基本运算 | 能说清 batch、sequence、head 各自管什么 |

## 0.0 大模型基本工作原理

大模型做一件事：输入一段文字，预测下一个词是什么。重复这个过程，就生成一整段话。

### 流程图：点每一个方块，看它在干什么

<style>
.flowbox{border:1px solid #888;border-radius:8px;padding:10px;margin:4px;display:inline-block;cursor:pointer;min-width:90px;text-align:center;}
.flowbox.on{background:#2563eb;color:#fff;}
.demo{border:1px solid #888;padding:12px;border-radius:8px;margin:12px 0;}
.cell{width:44px;height:34px;border:1px solid #888;display:inline-block;text-align:center;line-height:34px;margin:1px;cursor:pointer;background:#fff;}
.cell.hl{background:#fde68a;}
.cell.done{background:#dbeafe;}
.on{background:#2563eb;color:#fff;}
.bar{height:22px;background:#2563eb;border-radius:4px;}
.seg{display:inline-block;height:34px;line-height:34px;text-align:center;color:#fff;overflow:hidden;white-space:nowrap;font-size:12px;cursor:pointer;border-right:1px solid #fff;}
</style>
<div>
<span class="flowbox on" data-stage="0">输入文本<br>猫 吃 鱼</span> →
<span class="flowbox" data-stage="1">分词<br>猫 / 吃 / 鱼</span> →
<span class="flowbox" data-stage="2">Token ID<br>[12, 45, 78]</span> →
<span class="flowbox" data-stage="3">Transformer<br>N 层</span> →
<span class="flowbox" data-stage="4">Logits<br>每个词一个分数</span> →
<span class="flowbox" data-stage="5">解码<br>选下一个词</span>
</div>
<p id="flow-explain"><strong>输入文本：</strong>用户给一句话，比如“猫 吃 鱼”。模型一次只处理固定长度的序列，不是一整篇文章。</p>
<script>
(function(){
  var texts=[
    "<strong>输入文本：</strong>用户给一句话，比如“猫 吃 鱼”。模型一次只处理固定长度的序列，不是一整篇文章。",
    "<strong>分词：</strong>把文本切成 token。中文一个字常是一个 token，“猫 吃 鱼”是 3 个 token，序列长度 seq_len = 3。",
    "<strong>Token ID：</strong>每个 token 在词表里有一个编号，变成整数序列。输入形状是 (batch_size, sequence_length)，比如 (1, 3)。",
    "<strong>Transformer：</strong>模型主体，由 N 个 Transformer 块组成。每个块里有注意力（让 token 互相看）和 FFN（逐个 token 加工）。输出形状是 (batch_size, sequence_length, vocab_size)。",
    "<strong>Logits：</strong>每个位置对词表里每个词都打一个分数。推理时只看最后一个位置的分数分布。",
    "<strong>解码：</strong>从最后一个位置的分布里选出下一个词，拼回序列，再跑一遍，生成下下个词。重复直到生成结束符或达到长度上限。"
  ];
  document.querySelectorAll('.flowbox').forEach(function(b){
    b.addEventListener('click', function(){
      document.querySelectorAll('.flowbox').forEach(function(x){x.classList.remove('on');});
      b.classList.add('on');
      document.getElementById('flow-explain').innerHTML=texts[+b.getAttribute('data-stage')];
    });
  });
})();
</script>

### 形状总览：输入什么形状，输出什么形状

- 输入：`(batch_size, sequence_length)`，整数 token ID
- 输出：`(batch_size, sequence_length, vocab_size)`，每个位置的 next-token logits
- 推理：取最后一个位置的分数分布，采样生成下一个 token，拼接回序列后重复
- 结构：现代大模型统一用 decoder-only，CS336 版也是。每个 Transformer 块由两个子层组成，均采用 Pre-Norm（先归一化、再子层、再残差）

## 0.1 数学基础

### 函数

函数是一组输入到输出的映射关系。大模型本质就是一个超大规模的嵌套函数：输入 token，输出下一个 token 的概率。

例子：$f(x) = x^2$，输入 2 输出 4，输入 -2 输出 4。输入变，输出跟着变，这就是映射。

### 向量：一串有顺序的数

#### 演示 1：水果向量

<p>点下面的按钮，看水果向量怎么变。苹果是 (7, 4)：甜度 7、酸度 4。</p>
<div class="demo">
<button id="ch1-vec-apple">苹果 (7, 4)</button>
<button id="ch1-vec-sugar">加糖：苹果 + (2, 0)</button>
<button id="ch1-vec-water">兑水：0.5 × 苹果</button>
<button id="ch1-vec-new">新水果 (6, 5)</button>
<svg id="ch1-vec-svg" width="420" height="300" viewBox="0 0 420 300" style="display:block;margin-top:8px;background:#fafafa;border:1px solid #ddd;"></svg>
<p id="ch1-vec-out"></p>
</div>
<script>
(function(){
  var svg=document.getElementById('ch1-vec-svg');
  var out=document.getElementById('ch1-vec-out');
  var OX=30, OY=270, S=24;
  function px(x){return OX+x*S;} function py(y){return OY-y*S;}
  function arrow(x,y,color,wd){
    return '<line x1="'+OX+'" y1="'+OY+'" x2="'+px(x)+'" y2="'+py(y)+'" stroke="'+color+'" stroke-width="'+wd+'"/>'
      +'<circle cx="'+px(x)+'" cy="'+py(y)+'" r="5" fill="'+color+'"/>';
  }
  function draw(cur){
    var g='';
    for(var i=0;i<=10;i++){
      g+='<line x1="'+px(i)+'" y1="'+py(0)+'" x2="'+px(i)+'" y2="'+py(10)+'" stroke="#eee"/>';
      g+='<line x1="'+px(0)+'" y1="'+py(i)+'" x2="'+px(10)+'" y2="'+py(i)+'" stroke="#eee"/>';
    }
    g+='<line x1="'+px(0)+'" y1="'+py(0)+'" x2="'+px(10.5)+'" y2="'+py(0)+'" stroke="#333"/>';
    g+='<line x1="'+px(0)+'" y1="'+py(0)+'" x2="'+px(0)+'" y2="'+py(10.5)+'" stroke="#333"/>';
    g+='<text x="'+(px(10.5)+4)+'" y="'+(py(0)+4)+'">甜度</text>';
    g+='<text x="'+(px(0)+4)+'" y="'+(py(10.5)-4)+'">酸度</text>';
    g+=arrow(7,4,'#93c5fd',2);
    g+='<text x="'+(px(7)+6)+'" y="'+(py(4)-6)+'" fill="#2563eb">苹果 (7, 4)</text>';
    if(cur){ g+=arrow(cur[0],cur[1],'#16a34a',3); g+='<text x="'+(px(cur[0])+6)+'" y="'+(py(cur[1])+14)+'" fill="#16a34a">'+cur[2]+'</text>'; }
    svg.innerHTML=g;
  }
  function show(txt,cur){ draw(cur); out.innerHTML=txt; }
  document.getElementById('ch1-vec-apple').addEventListener('click',function(){
    show('<b>苹果 (7, 4)</b>：长度 |v| = √(7² + 4²) = √65 ≈ <b>8.06</b>。长度描述“味道有多浓”。',null);
  });
  document.getElementById('ch1-vec-sugar').addEventListener('click',function(){
    show('<b>加糖</b>：(7, 4) + (2, 0) = (7+2, 4+0) = <b>(9, 4)</b>。对应分量相加，甜度从 7 变成 9，酸度还是 4。长度 √(9²+4²)=√97≈9.85。',[9,4,'加糖后 (9, 4)']);
  });
  document.getElementById('ch1-vec-water').addEventListener('click',function(){
    show('<b>兑水</b>：0.5 × (7, 4) = <b>(3.5, 2)</b>。每个分量都乘 0.5，方向不变，长度变成原来的一半：√(3.5²+2²)=√16.25≈4.03。k 是负数时箭头会翻向反方向；k=0 时变成零向量。',[3.5,2,'兑水后 (3.5, 2)']);
  });
  document.getElementById('ch1-vec-new').addEventListener('click',function(){
    show('<b>新水果 (6, 5)</b>：长度 √(6²+5²)=√61≈<b>7.81</b>。离苹果的距离：横向差 6−7=−1，纵向差 5−4=1，距离 √((−1)²+1²)=√2≈<b>1.41</b>，比离其他水果都近，所以它“尝起来最像苹果”。',[6,5,'新水果 (6, 5)']);
  });
  show('<b>苹果 (7, 4)</b>：长度 |v| = √(7² + 4²) = √65 ≈ <b>8.06</b>。长度描述“味道有多浓”。',null);
})();
</script>
<p>现在可以给向量下定义了：<b>n 个数按固定顺序排成一串，就叫一个 n 维向量</b>，写成 <i><b>v</b></i> = (<i>v</i><sub>1</sub>, <i>v</i><sub>2</sub>, …, <i>v</i><sub><i>n</i></sub>)。分量的个数 n 叫维度。数字的顺序是固定的：(7, 4) 和 (4, 7) 是两种完全不同的水果。向量可以画成点，也可以画成从原点出发的箭头，说的是同一件事。</p>
<p>向量有两种最基本的运算：<b>加法</b>是对应分量相加，几何上是把第二个箭头接在第一个箭头的末端；<b>数乘</b>是每个分量都乘以同一个数 k，方向不变、长度变成原来的 |k| 倍。向量长度的公式是 |<i><b>v</b></i>| = √(<i>v</i><sub>1</sub>² + <i>v</i><sub>2</sub>² + … + <i>v</i><sub><i>n</i></sub>²)，就是勾股定理推广到 n 维。</p>
<p>从 2 维到 4096 维，规则一个字都不用改。大模型给词表里的每个词分配一个向量，TinyLM 只有 6 个词、每个词 4 维；Llama-3-8B 里每个词是 4096 维的向量。换一个角度看向量，它还要占显存：</p>
<table><thead><tr><th>场景</th><th>算式</th><th>结果</th></tr></thead><tbody>
<tr><td>一个 4096 维向量（BF16，每数 2 字节）</td><td>4096 × 2 字节</td><td>8192 字节 = <b>8 KiB</b></td></tr>
<tr><td>一段 1000 个词的输入</td><td>1000 × 8192 字节</td><td>≈ <b>7.8 MiB</b></td></tr>
<tr><td>词表里每个词一个向量</td><td>128256 × 4096 × 2 字节</td><td>≈ <b>0.98 GiB</b></td></tr>
</tbody></table>
<p>还有一个容易混淆的点：<b>“4096 维向量”在 NumPy 里是“1 维数组”</b>。向量的维度说的是它有几个分量；数组的维数说的是它有几个轴。一个 4096 维的向量是形状为 (4096,) 的一维数组；而词向量表 E 是二维数组，形状 (6, 4)。</p>
#### 演示 2：向量点积，一项一项算

$a = [1, 2, 3]$，$b = [4, 5, 6]$，点积 $a \cdot b = 1\times4 + 2\times5 + 3\times6 = 32$。点积越大，两个向量越“像”，这就是注意力分数的雏形。

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<p>a = [1, 2, 3]，b = [4, 5, 6]。点一项，算一项。</p>
<button class="dot-term" data-v="4" style="padding:8px 12px;margin:2px;cursor:pointer;">1×4 = 4</button>
<button class="dot-term" data-v="10" style="padding:8px 12px;margin:2px;cursor:pointer;">2×5 = 10</button>
<button class="dot-term" data-v="18" style="padding:8px 12px;margin:2px;cursor:pointer;">3×6 = 18</button>
<p id="dot-out">还没点。点积是三项加起来。</p>
</div>
<script>
(function(){
  var sum=0, n=0;
  document.querySelectorAll('.dot-term').forEach(function(b){
    b.addEventListener('click', function(){
      if(b.disabled) return;
      b.disabled=true; b.style.opacity=0.5;
      sum+=+b.getAttribute('data-v'); n++;
      document.getElementById('dot-out').textContent = n<3 ? '已算 '+n+' 项，累计 '+sum+'，还差 '+(3-n)+' 项。' : 'a · b = 4 + 10 + 18 = 32。点积越大，两个向量越“像”，这就是注意力分数的雏形。';
    });
  });
})();
</script>


### 点积与余弦相似度：方向比长度更重要

#### 演示 3：三篇文章

<p>点按钮比较哪一对更像。左边的数是距离，右边的数是余弦相似度，看两种量法给出的答案一不一样。</p>
<div class="demo">
<table><thead><tr><th>文章</th><th>“GPU”出现次数</th><th>“美食”出现次数</th><th>向量</th></tr></thead><tbody>
<tr><td>GPU 短文</td><td>4</td><td>1</td><td>(4, 1)</td></tr>
<tr><td>GPU 长文</td><td>12</td><td>3</td><td>(12, 3)</td></tr>
<tr><td>美食文章</td><td>1</td><td>5</td><td>(1, 5)</td></tr>
</tbody></table>
<button id="ch1-sim-sl">短文 ↔ 长文</button>
<button id="ch1-sim-sf">短文 ↔ 美食文</button>
<p id="ch1-sim-out"></p>
</div>
<script>
(function(){
  var out=document.getElementById('ch1-sim-out');
  document.getElementById('ch1-sim-sl').addEventListener('click',function(){
    out.innerHTML='<b>短文 (4, 1) ↔ 长文 (12, 3)：</b>距离 √((4−12)²+(1−3)²)=√68≈<b>8.25</b>；余弦相似度 51÷(√17×√153)=51÷51=<b>1.0</b>。长文只是短文的 3 倍：(12, 3)=3×(4, 1)，方向完全相同。';
  });
  document.getElementById('ch1-sim-sf').addEventListener('click',function(){
    out.innerHTML='<b>短文 (4, 1) ↔ 美食文 (1, 5)：</b>距离 √((4−1)²+(1−5)²)=√25=<b>5</b>；余弦相似度 9÷(√17×√26)≈9÷21.02≈<b>0.43</b>。按距离量，短文离美食文（5）比离长文（8.25）更近——和常识正好相反，因为距离把“文章长短”也算成了差别。';
  });
  out.innerHTML='<b>短文 (4, 1) ↔ 长文 (12, 3)：</b>距离 √((4−12)²+(1−3)²)=√68≈<b>8.25</b>；余弦相似度 51÷(√17×√153)=51÷51=<b>1.0</b>。长文只是短文的 3 倍：(12, 3)=3×(4, 1)，方向完全相同。';
})();
</script>
<p>判断两篇文章“讲的是不是同一件事”，真正有用的信息是<b>箭头的方向</b>，而不是长短。方向一致，说明各个关键词出现的比例一致；长短不同，只说明文章篇幅不同。量方向的办法是夹角 θ：θ=0° 时完全同向，θ=90° 时互相垂直（毫不相关），θ=180° 时方向完全相反。直接量角度不方便，点积只用乘法和加法就把夹角的信息算出来了。</p>
<p><b>点积</b>的定义：对应分量相乘，再全部加起来。<i><b>a</b></i>·<i><b>b</b></i> = <i>a</i><sub>1</sub><i>b</i><sub>1</sub> + <i>a</i><sub>2</sub><i>b</i><sub>2</sub> + … + <i>a</i><sub><i>n</i></sub><i>b</i><sub><i>n</i></sub>。结果是<b>一个数</b>，不是向量。点积和夹角的关系是这一讲的核心：</p>
<p style="text-align:center;font-size:18px;"><i><b>a</b></i>·<i><b>b</b></i> = |<i><b>a</b></i>| |<i><b>b</b></i>| cos θ</p>
<p>推导只用三步。第一步，对 <i><b>a</b></i>、<i><b>b</b></i> 和第三条边 |<i><b>a</b></i> − <i><b>b</b></i>| 组成的三角形用余弦定理：|<i><b>a</b></i> − <i><b>b</b></i>|² = |<i><b>a</b></i>|² + |<i><b>b</b></i>|² − 2|<i><b>a</b></i>||<i><b>b</b></i>|cos θ。第二步，换一种方法算左边：长度的平方就是各分量平方之和，展开 (<i>a</i><sub>1</sub>−<i>b</i><sub>1</sub>)² + (<i>a</i><sub>2</sub>−<i>b</i><sub>2</sub>)²，归类后得到 |<i><b>a</b></i>|² + |<i><b>b</b></i>|² − 2(<i><b>a</b></i>·<i><b>b</b></i>)。第三步，两个式子左边一样、|<i><b>a</b></i>|² + |<i><b>b</b></i>|² 也一样，于是 2(<i><b>a</b></i>·<i><b>b</b></i>) = 2|<i><b>a</b></i>||<i><b>b</b></i>|cos θ，两边除以 2 就得到了结论。几何上，|<i><b>b</b></i>|cos θ 是 <i><b>b</b></i> 在 <i><b>a</b></i> 方向上的“影子长度”（投影），所以点积就是“<i><b>a</b></i> 的长度 × <i><b>b</b></i> 在 <i><b>a</b></i> 上的投影”。点积为 0 表示互相垂直，点积为负表示大致反向。</p>
<p>想只比较方向，就把长度的影响除掉，得到<b>余弦相似度</b>：cos θ = (<i><b>a</b></i>·<i><b>b</b></i>) ÷ (|<i><b>a</b></i>| |<i><b>b</b></i>|)，取值范围是 −1 到 1：1 表示方向完全相同，0 表示互相垂直，−1 表示方向完全相反。不管向量本身有多长，结果都落在这个范围里。</p>
#### 演示 4：在 TinyLM 的词向量上算一遍
<p>“我”= (0.7, −0.6, −0.9, 0.3)，“推理”= (0.7, 0.3, −0.8, −0.4)。点“下一步”，一项一项算点积，再算余弦相似度。</p>
<div class="demo">
<button id="ch1-dot-play">▶ 播放</button>
<button id="ch1-dot-next">下一步</button>
<button id="ch1-dot-all">全部完成</button>
<button id="ch1-dot-reset">重置</button>
<p id="ch1-dot-steps"></p>
<p id="ch1-dot-out">还没开始。点“下一步”，先算第一个分量的乘积。</p>
</div>
<script>
(function(){
  var steps=[
    '第 1 步：0.7 × 0.7 = <b>0.49</b>',
    '第 2 步：(−0.6) × 0.3 = <b>−0.18</b>，目前小计 0.49 − 0.18 = 0.31',
    '第 3 步：(−0.9) × (−0.8) = <b>0.72</b>，目前小计 0.31 + 0.72 = 1.03',
    '第 4 步：0.3 × (−0.4) = <b>−0.12</b>，加起来：点积 = 0.49 − 0.18 + 0.72 − 0.12 = <b>0.91</b>',
    '第 5 步：算两个长度。|我| = √(0.49+0.36+0.81+0.09) = √1.75 ≈ <b>1.32</b>；|推理| = √(0.49+0.09+0.64+0.16) = √1.38 ≈ <b>1.17</b>',
    '第 6 步：余弦相似度 = 0.91 ÷ (1.32 × 1.17) ≈ <b>0.59</b>，夹角约 <b>54°</b>。'
  ];
  var idx=0, timer=null;
  var box=document.getElementById('ch1-dot-steps');
  var out=document.getElementById('ch1-dot-out');
  var playBtn=document.getElementById('ch1-dot-play');
  function render(){
    box.innerHTML=steps.slice(0,idx).map(function(s,i){return '<div style="padding:4px 8px;margin:2px 0;background:'+(i===idx-1?'#fde68a':'#f4f4f4')+';border-radius:4px;">'+s+'</div>';}).join('');
    out.textContent = idx===0 ? '还没开始。点“下一步”，先算第一个分量的乘积。' : (idx<steps.length ? '已算到第 '+idx+' 步，共 6 步。' : '算完了：“我”和“推理”的点积是 0.91，余弦相似度约 0.59。');
  }
  function stop(){ if(timer){clearInterval(timer); timer=null; playBtn.textContent='▶ 播放';} }
  playBtn.addEventListener('click',function(){
    if(timer){ stop(); return; }
    playBtn.textContent='⏸ 暂停';
    timer=setInterval(function(){ if(idx>=steps.length){stop();return;} idx++; render(); },900);
  });
  document.getElementById('ch1-dot-next').addEventListener('click',function(){ stop(); if(idx<steps.length){idx++; render();} });
  document.getElementById('ch1-dot-all').addEventListener('click',function(){ stop(); idx=steps.length; render(); });
  document.getElementById('ch1-dot-reset').addEventListener('click',function(){ stop(); idx=0; render(); });
  render();
})();
</script>
#### 演示 5：6×6 相似度表

<p>6 个词两两之间的余弦相似度，点任意一格，看是哪两个词、值是多少。</p>
<div class="demo">
<table id="ch1-cos-table"></table>
<p id="ch1-cos-out">点一格。比如“我”和“推理”是 0.59。</p>
</div>
<script>
(function(){
  var words=['我','爱','学','AI','推理','<eos>'];
  var M=[[1,0.44,0.02,-0.49,0.59,-0.58],[0.44,1,-0.79,-0.39,0.46,-0.31],[0.02,-0.79,1,-0.22,-0.54,0.2],[-0.49,-0.39,-0.22,1,0.33,0.1],[0.59,0.46,-0.54,0.33,1,-0.48],[-0.58,-0.31,0.2,0.1,-0.48,1]];
  var t=document.getElementById('ch1-cos-table');
  var out=document.getElementById('ch1-cos-out');
  var html='<thead><tr><th></th>';
  words.forEach(function(w){ html+='<th>'+w+'</th>'; });
  html+='</tr></thead><tbody>';
  M.forEach(function(row,i){
    html+='<tr><th>'+words[i]+'</th>';
    row.forEach(function(v,j){
      var bg = i===j ? '#dbeafe' : (v>0.3 ? '#dcfce7' : (v<-0.3 ? '#fee2e2' : '#fff'));
      html+='<td class="ch1-cos-cell" data-i="'+i+'" data-j="'+j+'" style="background:'+bg+';cursor:pointer;text-align:center;">'+v+'</td>';
    });
    html+='</tr>';
  });
  html+='</tbody>';
  t.innerHTML=html;
  t.addEventListener('click',function(e){
    var c=e.target.closest('.ch1-cos-cell'); if(!c) return;
    var i=+c.getAttribute('data-i'), j=+c.getAttribute('data-j');
    out.innerHTML='“'+words[i]+'”和“'+words[j]+'”的余弦相似度是 <b>'+M[i][j]+'</b>。'+(i===j?'每个词和自己的方向当然完全相同。':(M[i][j]>0?'方向大致相同。':(M[i][j]<0?'方向大致相反。':'几乎没关系。')));
  });
})();
</script>
<p>这张表有三个特点：对角线上全是 1；表是对称的，“我”对“推理”和“推理”对“我”是同一个数，因为点积交换顺序结果不变；有些格子是负数，比如“我”和“AI”是 −0.49，说明这两个向量大致反向。但要提醒一句：<b>这些数字目前没有语义上的意义</b>。TinyLM 的词向量是随机生成的，还没有经过训练，“我”和“推理”余弦相似度高只是巧合。经过训练的模型里，意思相近的词，余弦相似度会明显更高。</p>
<p><b>大模型为什么偏爱点积？</b>第一是便宜：一个 d 维的点积只要 d 次乘法和 d−1 次加法，约 2d 次运算，4096 维算一次约 8192 次，没有开方也没有除法。第二是适合成批计算：矩阵乘法本质上就是一大张点积表，GPU 上有专门的硬件单元做这件事。第三是长度有时也是信息：注意力机制用点积给“每个词该关注哪些词”打分，向量的长度也会影响打分，模型会在训练中学会利用这一点。计算量会以一种很有意思的方式增长：注意力里每个词都要和每个词做一次点积，输入 s=1000 个词时，每层要算 1000² × 32 个头 × 2 × 128 ≈ <b>8.2×10⁹ FLOPs</b>，32 层约 <b>2.6×10¹¹ FLOPs</b>。输入长度变成 10 倍，点积个数变成 100 倍，因为它和 s² 成正比——长文本推理又慢又贵，这里埋下了第一个伏笔。</p>
### 矩阵乘法

矩阵是二维数字表格，对应模型权重。数据通过矩阵乘法完成特征变换，是 Transformer 的运算基础。

#### 演示 6：矩阵乘法，点结果格子看它怎么来

<div id="matmul-demo" style="border:1px solid #888;padding:12px;border-radius:8px;">
<p>A (2×3) × B (3×2) = C (2×2)。点 C 里任意一格，看它是怎么算的。</p>
<div id="matmul-grid"></div>
<p id="matmul-explain">点一格试试。</p>
</div>
<script>
(function(){
  var A=[[1,2,3],[4,5,6]], B=[[1,0],[0,1],[1,1]];
  var C=[[0,0],[0,0]];
  for(var i=0;i<2;i++) for(var j=0;j<2;j++){ var s=0; for(var k=0;k<3;k++) s+=A[i][k]*B[k][j]; C[i][j]=s; }
  var el=document.getElementById('matmul-grid');
  var html='<table style="border-collapse:collapse;text-align:center;">';
  html+='<tr><td>A =</td>'+A.map(function(r){return '<td style="border:1px solid #888;padding:4px 8px;">'+r.join(', ')+'</td>';}).join('')+'</tr>';
  html+='<tr><td>B =</td>'+B.map(function(r){return '<td style="border:1px solid #888;padding:4px 8px;">'+r.join(', ')+'</td>';}).join('')+'</tr></table>';
  html+='<p>C =</p><table style="border-collapse:collapse;text-align:center;">';
  for(var i=0;i<2;i++){ html+='<tr>'; for(var j=0;j<2;j++){ html+='<td><button data-i="'+i+'" data-j="'+j+'" style="padding:8px 14px;margin:2px;cursor:pointer;">'+C[i][j]+'</button></td>'; } html+='</tr>'; }
  html+='</table>';
  el.innerHTML=html;
  el.querySelectorAll('button').forEach(function(b){
    b.addEventListener('click', function(){
      var i=+b.getAttribute('data-i'), j=+b.getAttribute('data-j');
      var parts=[]; for(var k=0;k<3;k++) parts.push(A[i][k]+'×'+B[k][j]);
      document.getElementById('matmul-explain').textContent='C['+i+']['+j+'] = '+parts.join(' + ')+' = '+C[i][j]+'。行 i 和列 j 逐项相乘再相加。';
    });
  });
})();
</script>


### 线性变换：矩阵对空间做了什么

#### 演示 7：线性变换

<p>点下面的预设，看整个平面怎么变。浅灰色是原来的方格，绿色是变换后的网格，绿色箭头是 (1, 0) 的新位置（W 的第 1 行），琥珀色箭头是 (0, 1) 的新位置（W 的第 2 行），浅绿色是单位正方形变换后的样子，字母 F 用来看清平面有没有被翻转。</p>
<div class="demo">
<button class="ch1-lt-preset" data-w="2,0,0,1" data-name="横向拉伸">横向拉伸</button>
<button class="ch1-lt-preset" data-w="0.866,0.5,-0.5,0.866" data-name="旋转 30°">旋转 30°</button>
<button class="ch1-lt-preset" data-w="1,0,1,1" data-name="剪切">剪切</button>
<button class="ch1-lt-preset" data-w="-1,0,0,1" data-name="镜像">镜像</button>
<button class="ch1-lt-preset" data-w="1,0.5,2,1" data-name="压扁">压扁</button>
<svg id="ch1-lt-svg" width="420" height="360" viewBox="0 0 420 360" style="display:block;margin-top:8px;background:#fafafa;border:1px solid #ddd;"></svg>
<p id="ch1-lt-out"></p>
</div>
<script>
(function(){
  var svg=document.getElementById('ch1-lt-svg');
  var out=document.getElementById('ch1-lt-out');
  var OX=210, OY=180, S=55;
  function T(x,y,W){ return [x*W[0]+y*W[2], x*W[1]+y*W[3]]; }
  function P(p){ return (OX+p[0]*S)+','+(OY-p[1]*S); }
  function draw(W,name){
    var g='';
    for(var i=-3;i<=3;i++){
      var a=T(i,-3,W), b=T(i,3,W), c=T(-3,i,W), d=T(3,i,W);
      g+='<line x1="'+(OX+a[0]*S)+'" y1="'+(OY-a[1]*S)+'" x2="'+(OX+b[0]*S)+'" y2="'+(OY-b[1]*S)+'" stroke="#e5e7eb"/>';
      g+='<line x1="'+(OX+c[0]*S)+'" y1="'+(OY-c[1]*S)+'" x2="'+(OX+d[0]*S)+'" y2="'+(OY-d[1]*S)+'" stroke="#e5e7eb"/>';
    }
    var sq=[T(0,0,W),T(1,0,W),T(1,1,W),T(0,1,W)].map(P).join(' ');
    g+='<polygon points="'+sq+'" fill="#bbf7d0" fill-opacity="0.6" stroke="#16a34a"/>';
    var F=[[0.2,0.2],[0.2,1.6],[0.9,1.6],[0.9,1.35],[0.45,1.35],[0.45,1.0],[0.8,1.0],[0.8,0.75],[0.45,0.75],[0.45,0.2]].map(function(p){return P(T(p[0],p[1],W));}).join(' ');
    g+='<polygon points="'+F+'" fill="#2563eb" fill-opacity="0.5"/>';
    var r1=T(1,0,W), r2=T(0,1,W);
    g+='<line x1="'+OX+'" y1="'+OY+'" x2="'+(OX+r1[0]*S)+'" y2="'+(OY-r1[1]*S)+'" stroke="#16a34a" stroke-width="3"/>';
    g+='<line x1="'+OX+'" y1="'+OY+'" x2="'+(OX+r2[0]*S)+'" y2="'+(OY-r2[1]*S)+'" stroke="#d97706" stroke-width="3"/>';
    g+='<circle cx="'+(OX+r1[0]*S)+'" cy="'+(OY-r1[1]*S)+'" r="5" fill="#16a34a"/>';
    g+='<circle cx="'+(OX+r2[0]*S)+'" cy="'+(OY-r2[1]*S)+'" r="5" fill="#d97706"/>';
    g+='<text x="'+(OX+r1[0]*S+8)+'" y="'+(OY-r1[1]*S)+'">W 第 1 行 ('+r1[0].toFixed(2)+', '+r1[1].toFixed(2)+')</text>';
    g+='<text x="'+(OX+r2[0]*S+8)+'" y="'+(OY-r2[1]*S+14)+'">W 第 2 行 ('+r2[0].toFixed(2)+', '+r2[1].toFixed(2)+')</text>';
    svg.innerHTML=g;
    var det=(W[0]*W[3]-W[1]*W[2]);
    out.innerHTML='<b>'+name+'</b>：W = [['+W[0]+', '+W[1]+'], ['+W[2]+', '+W[3]+']]，行列式 det W = '+det.toFixed(2)+'，单位正方形的面积变成原来的 <b>'+Math.abs(det).toFixed(2)+' 倍</b>。'+(det===0?'压扁了：整个平面被压成一条线，原来不同的点可能落到同一个位置上，信息不可逆地丢失了。':(det<0?'行列式是负数：面积大小没变，但平面被翻了过来，F 变成了反写的样子。':''));
  }
  document.querySelectorAll('.ch1-lt-preset').forEach(function(b){
    b.addEventListener('click',function(){
      document.querySelectorAll('.ch1-lt-preset').forEach(function(x){x.classList.remove('on');});
      b.classList.add('on');
      var W=b.getAttribute('data-w').split(',').map(Number);
      draw(W,b.getAttribute('data-name'));
    });
  });
  draw([2,0,0,1],'横向拉伸');
})();
</script>
<p>关键就一句话：<b>只要知道 (1, 0) 和 (0, 1) 被送到了哪里，整个平面的变换就完全确定了</b>，而这两个位置就写在 W 的两行里。因为任何一个向量 (x<sub>1</sub>, x<sub>2</sub>) 都可以写成 x<sub>1</sub>·(1, 0) + x<sub>2</sub>·(0, 1)，变换后就是 x<sub>1</sub>·(W 的第 1 行) + x<sub>2</sub>·(W 的第 2 行)。原来是“横走 1 步、竖走 1 步”到达 (1, 1)，现在变成“沿 (2, 1) 走 1 步、沿 (0, 1) 走 1 步”，到达 (2, 2)。</p>
<p>满足下面几条的变换叫<b>线性变换</b>：原点不动；直线还是直线，不会被掰弯；平行线还是平行线，间距还是均匀的。每一个线性变换都可以写成一个矩阵，所以“线性变换”和“矩阵”可以看成同一件事的两种说法。几种典型变换：横向拉伸是只沿坐标轴拉伸；旋转 30° 是整个平面绕原点转，形状和大小都不变；剪切是越往上的点被往右推得越多，像把一叠扑克牌往右推；镜像是整个平面左右翻转；压扁是两行落在同一条直线上，整个平面被压成一条线。</p>
<p><b>行列式</b>告诉我们面积变了多少倍：对 2×2 的矩阵 [[a, b], [c, d]]，det W = a·d − b·c。拉伸是 2，旋转和剪切都是 1，镜像是 −1，压扁是 0。行列式为 0 = 被压扁 = 信息丢失，这个直觉很有用。</p>
<p><b>顺序很重要。</b>先用矩阵 A 变换一次，再用 B 变换一次，等于用一个矩阵 A·B 做一次变换。但先做哪个、后做哪个，结果不一样：设 S 是横向拉伸 2 倍，R 是逆时针旋转 90°。先拉伸、再旋转：(1, 0) 先变成 (2, 0)，再转成 <b>(0, 2)</b>；先旋转、再拉伸：(1, 0) 先转成 (0, 1)，横向拉伸对纵轴上的点不起作用，还是 <b>(0, 1)</b>。所以 S·R ≠ R·S，这就是上一节“XW 和 WX 一般不相等”的几何解释。</p>
<p>回到 4096 维：前面的结论在任何维度下都成立。<b>W 的第 i 行，就是第 i 个坐标方向被变换后的位置；一个向量变换后的结果，就是把 W 的各行按这个向量的分量加权相加。</b>验证一下：“我”的向量是 (0.7, −0.6, −0.9, 0.3)，0.7×(W 第 1 行) − 0.6×(W 第 2 行) − 0.9×(W 第 3 行) + 0.3×(W 第 4 行)，只看第一个分量：0.7×(−0.4) − 0.6×(−0.7) − 0.9×0.3 + 0.3×(−0.7) = −0.28 + 0.42 − 0.27 − 0.21 = −0.34，和上一节“行乘列”算的一样。两种看法算的是同一件事，只是分组方式不同。</p>

### 指数、对数与 softmax：分数怎么变成概率

#### 演示 8：把分数变成概率

<p>TinyLM 读到“我”之后，给 6 个词打了分。点“下一步”，一步一步把分数变成概率；再点温度按钮，看分布变尖还是变平。</p>
<div class="demo">
<button id="ch1-sm-play">▶ 播放</button>
<button id="ch1-sm-next">下一步</button>
<button id="ch1-sm-all">全部完成</button>
<button id="ch1-sm-reset">重置</button>
<span style="margin-left:12px;">温度 T = </span>
<button class="ch1-sm-temp" data-t="0.5">0.5</button>
<button class="ch1-sm-temp on" data-t="1">1</button>
<button class="ch1-sm-temp" data-t="2">2</button>
<table><thead><tr><th>词</th><th>打分 z</th><th>e<sup>z</sup></th><th>概率 p</th></tr></thead><tbody id="ch1-sm-body"></tbody></table>
<p id="ch1-sm-out">打分是：我 1.64、爱 0.83、学 −0.39、AI −0.17、推理 −0.46、&lt;eos&gt; 0.37。点“下一步”，先对每个分数取指数。</p>
</div>
<script>
(function(){
  var words=['我','爱','学','AI','推理','<eos>'];
  var z=[1.64,0.83,-0.39,-0.17,-0.46,0.37];
  var T=1, idx=0, timer=null;
  var body=document.getElementById('ch1-sm-body');
  var out=document.getElementById('ch1-sm-out');
  var playBtn=document.getElementById('ch1-sm-play');
  function probs(){
    var e=z.map(function(v){return Math.exp(v/T);});
    var s=e.reduce(function(a,b){return a+b;},0);
    return {e:e, s:s, p:e.map(function(v){return v/s;})};
  }
  function render(){
    var r=probs();
    var html='';
    for(var i=0;i<6;i++){
      html+='<tr><td>'+words[i]+'</td><td>'+z[i]+'</td><td>'+(idx>=1?r.e[i].toFixed(3):'')+'</td><td>'+(idx>=2?r.p[i].toFixed(4):'')+'</td></tr>';
    }
    html+='<tr><td>总和</td><td></td><td>'+(idx>=1?r.s.toFixed(3):'')+'</td><td>'+(idx>=2?'1.0000':'')+'</td></tr>';
    body.innerHTML=html;
    if(idx===0) out.textContent='打分是：我 1.64、爱 0.83、学 −0.39、AI −0.17、推理 −0.46、<eos> 0.37。点“下一步”，先对每个分数取指数。';
    else if(idx===1) out.innerHTML='第 1 步：取指数。e<sup>1.64</sup>≈5.155、e<sup>0.83</sup>≈2.293、e<sup>−0.39</sup>≈0.677、e<sup>−0.17</sup>≈0.844、e<sup>−0.46</sup>≈0.631、e<sup>0.37</sup>≈1.448，总和 11.048（T=1 时）。';
    else out.innerHTML='第 2 步：除以总和，得到概率：我 <b>'+r.p[0].toFixed(4)+'</b>、爱 '+r.p[1].toFixed(4)+'、学 '+r.p[2].toFixed(4)+'、AI '+r.p[3].toFixed(4)+'、推理 '+r.p[4].toFixed(4)+'、<eos> '+r.p[5].toFixed(4)+'，六个数加起来正好是 1。“我”的分数最高，概率也最高，接近一半。';
  }
  function stop(){ if(timer){clearInterval(timer); timer=null; playBtn.textContent='▶ 播放';} }
  playBtn.addEventListener('click',function(){
    if(timer){ stop(); return; }
    playBtn.textContent='⏸ 暂停';
    timer=setInterval(function(){ if(idx>=2){stop();return;} idx++; render(); },1000);
  });
  document.getElementById('ch1-sm-next').addEventListener('click',function(){ stop(); if(idx<2){idx++; render();} });
  document.getElementById('ch1-sm-all').addEventListener('click',function(){ stop(); idx=2; render(); });
  document.getElementById('ch1-sm-reset').addEventListener('click',function(){ stop(); idx=0; render(); });
  document.querySelectorAll('.ch1-sm-temp').forEach(function(b){
    b.addEventListener('click',function(){
      document.querySelectorAll('.ch1-sm-temp').forEach(function(x){x.classList.remove('on');});
      b.classList.add('on');
      T=parseFloat(b.getAttribute('data-t'));
      idx=2; render();
      var r=probs();
      out.innerHTML='温度 T='+T+'：我 的概率是 <b>'+r.p[0].toFixed(3)+'</b>。'+(T<1?'T<1 时分数差距被放大，分布变尖，T 趋近 0 时最高分的词概率趋近 1，相当于只选最高分。':(T>1?'T>1 时分数差距被缩小，分布变平，T 很大时所有词的概率趋于相等。':'T=1 是原始的 softmax。'));
    });
  });
  render();
})();
</script>
<p><b>为什么非要用指数 e<sup>x</sup>？</b>假设模型给三个词打的分是 (−1, 1, 2)，想把它们变成加起来等于 1 的正数。三个“看起来更简单”的方案都不行：<b>直接除以总和</b>，−1+1+2=2，除完变成 (−0.5, 0.5, 1.0)，有负数，不是概率，总和恰好是 0 时还要除以 0；<b>先全部减去最小值再除</b>，变成 (0, 2, 3) 再除以 5 得到 (0, 0.4, 0.6)，最小值 −1 的概率被硬生生变成了 0，以后再也没有被抽中的可能；<b>全部平方再除</b>，负分 −10 平方完变成 100，比 +2 还大，大小顺序全乱了。指数函数 e<sup>x</sup>（e≈2.718）恰好一次性满足所有条件：永远是正数（哪怕分数再低，概率也只是接近 0，永远不会变成绝对的 0）；单调递增，绝不会打乱分数的大小顺序；增长很快，分数差 1 概率就差 2.7 倍，分数差 3 概率差 20 倍，让高分选项脱颖而出；加法变乘法（e<sup>a+b</sup> = e<sup>a</sup>·e<sup>b</sup>），所有分数同时加上一个常数，算出来的概率完全不变。</p>
<p>softmax 只有两步：<b>先对每个分数取指数，再除以所有指数的总和</b>。p<sub>i</sub> = e<sup>z<sub>i</sub></sup> ÷ (e<sup>z<sub>1</sub></sup> + … + e<sup>z<sub>n</sub></sup>)。取指数让每个数变成正数且保持大小顺序，除以总和让它们加起来正好等于 1。温度就是在取指数之前先把所有分数除以一个正数 T：T&lt;1 分布变尖，T&gt;1 分布变平，T=0.5 时“我”的概率从 0.467 升到 0.749，T=2 时降到 0.302。</p>
<p><b>对数：把乘法变回加法。</b>ln x 是 e<sup>x</sup> 的反函数，最有用的性质是 ln(a·b) = ln a + ln b。为什么要费劲把乘法变成加法？因为很多个小于 1 的概率相乘，结果会小到计算机表示不了。比如一句话有 4 个词，概率分别是 0.4666、0.2、0.1、0.05，相乘得 0.000467，取对数相加得 −7.67，再取指数又回到 0.000467。如果是 1000 个词、每个词的概率是 0.01，1000 个 0.01 相乘的真实结果是 10<sup>−2000</sup>，可计算机的浮点数最小只能表示到 10<sup>−308</sup> 左右，直接连乘算出来直接变成 0（下溢）；而取对数相加是 1000 × (−4.6052) = −4605.2，算得清清楚楚。所以模型训练时算的几乎都是<b>对数概率</b>。</p>
<p><b>防溢出：</b>如果分数很大，比如 z=[1000, 999]，计算机直接算 e<sup>1000</sup>，早就超出了浮点数能表示的最大范围，直接变成无穷大 inf，inf/inf 就得到报错的 NaN。利用平移不变性，在取指数之前先把每个分数都减去这组分数里的最大值 z<sub>max</sub>：最大的那个数变成 0（e<sup>0</sup>=1），其余数全变成负数，指数都在 0 到 1 之间，绝对不会溢出，而最终算出来的概率一模一样。softmax([1000, 999]) 减去最大值 1000 后变成 softmax([0, −1])，稳稳算出 [0.7311, 0.2689]。所有深度学习框架的底层都是这样实现 softmax 的。</p>
<p>softmax 在大模型里有两处用途：<b>输出层</b>对整个词表（Llama-3 有 128256 个词）做一次 softmax，得到下一个词的概率；<b>注意力</b>里每一行做一次 softmax，每个 token 对所有 token 的权重加起来等于 1。</p>

### 概率与采样：切尺子法

#### 演示 9：切尺子法

<p>下面是一根 1 米长的尺子，按每个词的概率切成 6 段。点“抽一次”，随机扎一针 u，落在谁的段里就选谁；点“抽很多次”，看各词被选中的频率怎么一点点接近概率。</p>
<div class="demo">
<div id="ch1-ruler" style="display:flex;width:100%;border:1px solid #888;border-radius:4px;overflow:hidden;"></div>
<p id="ch1-ruler-labels" style="font-size:13px;color:#555;"></p>
<button id="ch1-draw-once">抽一次</button>
<button id="ch1-draw-10">抽 10 次</button>
<button id="ch1-draw-100">抽 100 次</button>
<button id="ch1-draw-10000">抽 10000 次</button>
<button id="ch1-draw-reset">清零</button>
<p id="ch1-draw-out">还没抽。尺子上的 6 段分别是：我 [0, 0.4666)、爱 [0.4666, 0.6742)、学 [0.6742, 0.7355)、AI [0.7355, 0.8119)、推理 [0.8119, 0.869)、&lt;eos&gt; [0.869, 1.0]。</p>
<table><thead><tr><th>词</th><th>概率</th><th>已抽次数</th><th>频率</th></tr></thead><tbody id="ch1-draw-body"></tbody></table>
</div>
<script>
(function(){
  var words=['我','爱','学','AI','推理','<eos>'];
  var p=[0.4666,0.2076,0.0613,0.0764,0.0571,0.131];
  var colors=['#2563eb','#16a34a','#d97706','#7c3aed','#db2777','#0891b2'];
  var cdf=[0.4666,0.6742,0.7355,0.8119,0.869,1.0];
  var counts=[0,0,0,0,0,0], total=0;
  var ruler=document.getElementById('ch1-ruler');
  var labels=document.getElementById('ch1-ruler-labels');
  var out=document.getElementById('ch1-draw-out');
  var body=document.getElementById('ch1-draw-body');
  var html='';
  for(var i=0;i<6;i++){
    html+='<div class="seg" data-i="'+i+'" style="width:'+(p[i]*100).toFixed(2)+'%;background:'+colors[i]+';" title="'+words[i]+' '+p[i]+'">'+words[i]+'</div>';
  }
  ruler.innerHTML=html;
  labels.textContent='从左到右：我 0.4666、爱 0.2076、学 0.0613、AI 0.0764、推理 0.0571、<eos> 0.131。';
  function sample(u){
    for(var i=0;i<6;i++){ if(u<cdf[i]) return i; }
    return 5;
  }
  function render(){
    var h='';
    for(var i=0;i<6;i++){
      h+='<tr><td>'+words[i]+'</td><td>'+p[i]+'</td><td>'+counts[i]+'</td><td>'+(total? (counts[i]/total).toFixed(3):'—')+'</td></tr>';
    }
    body.innerHTML=h;
  }
  function draw(n){
    var last=-1, lastU=0;
    for(var k=0;k<n;k++){ lastU=Math.random(); last=sample(lastU); counts[last]++; total++; }
    render();
    out.innerHTML='这一次 u = '+lastU.toFixed(4)+'，落在第 '+(last+1)+' 段，选中了 <b>'+words[last]+'</b>。共抽了 '+total+' 次。'+(total>=10000?'抽得越多，频率越接近概率：抽 10000 次时“我”的频率约 0.468，和真实概率 0.4666 只差千分之几。':(total>=100?'抽 100 次时“我”的频率约 0.42，大致接近了。':(total>=10?'抽 10 次时“我”的频率约 0.3，和概率差得很远，AI 可能一次都没抽到。':'')));
  }
  document.getElementById('ch1-draw-once').addEventListener('click',function(){ draw(1); });
  document.getElementById('ch1-draw-10').addEventListener('click',function(){ draw(10); });
  document.getElementById('ch1-draw-100').addEventListener('click',function(){ draw(100); });
  document.getElementById('ch1-draw-10000').addEventListener('click',function(){ draw(10000); });
  document.getElementById('ch1-draw-reset').addEventListener('click',function(){
    counts=[0,0,0,0,0,0]; total=0; render();
    out.textContent='已清零。点“抽一次”，看 u 落在哪一段。';
  });
  ruler.addEventListener('click',function(e){
    var s=e.target.closest('.seg'); if(!s) return;
    var i=+s.getAttribute('data-i');
    out.innerHTML='“'+words[i]+'”占 ['+(i?cdf[i-1]:0)+', '+cdf[i]+') 这一段，长度 '+p[i]+'，正好等于它的概率。u 落进这一段的概率，就是这一段的长度。';
  });
  render();
})();
</script>
<p>一个<b>概率分布</b>说的是：一件事有哪几种可能的结果，每种结果的可能性有多大。它必须满足两个条件：每个概率都在 0 到 1 之间；所有概率加起来正好等于 1。计算机能直接提供的随机数，是 [0, 1) 上均匀分布的随机数 u，落在 0 到 1 之间任何一个位置的可能性都完全相等。怎么用它按指定的概率去抽词？想象一根 1 米长的尺子，按每个词的概率依次切成 6 段，谁的概率大、谁占的线段就长；然后闭着眼睛往尺子上随机扎一针 u，扎到哪一段就选哪个词：先算累积概率，“我”占 [0, 0.4666)，“我+爱”到 0.6742，再加“学”到 0.7355，再加 AI 到 0.8119，再加“推理”到 0.869，全部加完正好到 1；u=0.3 落在第一段选“我”，u=0.7 落在第三段选“学”，u=0.95 落在最后一段选“&lt;eos&gt;”。这个办法在数学上叫逆变换采样，是所有采样器的底层原理。</p>
<p>单独抽一次，结果是随机的。可抽很多次之后，每个词被选中的<b>频率</b>（实际出现的次数 ÷ 总次数）会越来越接近它原本的<b>概率</b>，这叫<b>大数定律</b>。用固定的随机种子抽三组：抽 10 次，“我”的频率 0.3，“爱”0.3，AI 一次都没抽到，和概率差得很远；抽 100 次，“我”0.42，“爱”0.19，大致接近了；抽 10000 次，“我”0.468，“爱”0.206，和真实概率只差千分之几。这提醒我们：用模型生成一次回答，看到的只是一次抽样的偶然结果，不能代表模型的全部能力。</p>
<p>计算机里的“随机数”其实是用一个确定的数学公式算出来的一串数，只是看起来没有规律，叫<b>伪随机数</b>。公式的起点叫<b>随机种子</b>。种子相同，算出来的随机数序列就完全相同，抽样结果也就一模一样。调试、复现实验时固定种子非常有用；在线推理服务里一般每个请求用不同的种子，有的 API 允许用户自己指定 seed，以便复现同一个回答。还有两个容易混淆的点：<b>概率高不等于一定被选中</b>，“我”的概率 0.47 的意思是大约一半的时候被选中，另一半选的是别的词；<b>频率不等于概率</b>，频率是抽样的统计结果，会随抽样次数波动，概率是分布本身的性质。</p>
<h4>分布有多“不确定”：熵</h4>
<p>有的分布很确定（一个词占了 99%，几乎没有悬念），有的分布很分散（6 个词概率都差不多，完全猜不到下一个是啥）。怎么用一个数衡量这种“不确定程度”？信息论里用的是<b>熵</b>：H = −Σ p<sub>i</sub> ln p<sub>i</sub>。−ln p<sub>i</sub> 可以理解成“看到结果 i 时有多吃惊”（概率越小越吃惊），把每种结果的吃惊程度按它出现的概率加权平均，就是“平均有多吃惊”，也就是熵。只有一个词可能（p=1，其余为 0）时，熵为 0，毫无悬念；n 个词完全均匀时，熵最大，等于 ln n。上面这组 6 个词的分布，熵是 <b>1.479</b>，最大可能是 ln 6 = 1.792，说明它比较分散、模型对下一个词并不笃定。</p>
#### 演示 10：熵的对比条

<div class="demo">
<div style="display:flex;align-items:center;gap:8px;"><span style="width:180px;">这组分布的熵 1.479</span><div class="bar" style="width:330px;"></div></div>
<div style="display:flex;align-items:center;gap:8px;margin-top:6px;"><span style="width:180px;">6 个词均匀时最大 ln6=1.792</span><div class="bar" style="width:400px;background:#93c5fd;"></div></div>
<div style="display:flex;align-items:center;gap:8px;margin-top:6px;"><span style="width:180px;">只有一个词时熵为 0</span><div class="bar" style="width:2px;"></div></div>
</div>

### 浮点数与精度：数在计算机里怎么存

#### 演示 11：同一个数，不同格式

<p>点下面的按钮，看同一个数在不同格式下实际存成了什么。</p>
<div class="demo">
<button class="ch1-fp-num" data-n="0.1">0.1</button>
<button class="ch1-fp-num" data-n="pi">π</button>
<button class="ch1-fp-num" data-n="70000">70000</button>
<button class="ch1-fp-num" data-n="1e-8">10<sup>−8</sup></button>
<p id="ch1-fp-out">点一个数。比如 0.1 在 FP32 里存成 0.1000000015，在 FP16 里是 0.0999755859，在 BF16 里是 0.1000976562。</p>
</div>
<script>
(function(){
  var out=document.getElementById('ch1-fp-out');
  var data={
    '0.1':'<b>0.1：</b>FP32 存成 <b>0.1000000015</b>，FP16 存成 <b>0.0999755859</b>，BF16 存成 <b>0.1000976562</b>。为什么不精确等于 0.1？因为 0.1 在二进制里是无限循环小数（就像十进制里的 1/3=0.3333…），23 位尾数只能截到这里，误差约 1.5×10<sup>−9</sup>。',
    'pi':'<b>π：</b>FP32 存成 3.1415927410，FP16 和 BF16 都存成 <b>3.140625</b>。单个数的误差看起来不大，但上百亿次运算会一步步累积。',
    '70000':'<b>70000：</b>FP16 直接<b>溢出</b>成 inf（FP16 最大只能到 65504），BF16 是 <b>70144</b>（虽然粗糙，但没溢出）。训练时如果某个中间结果溢出成 inf，后面一乘一除就全变成报错的 NaN，整次训练直接报废。',
    '1e-8':'<b>10<sup>−8</sup>：</b>FP16 <b>下溢</b>成 0，BF16 还能存成 1.001×10<sup>−8</sup>。很小的梯度一旦下溢成 0，参数就再也收不到更新信号了。'
  };
  document.querySelectorAll('.ch1-fp-num').forEach(function(b){
    b.addEventListener('click',function(){
      document.querySelectorAll('.ch1-fp-num').forEach(function(x){x.classList.remove('on');});
      b.classList.add('on');
      out.innerHTML=data[b.getAttribute('data-n')];
    });
  });
})();
</script>
<table><thead><tr><th>格式</th><th>总位数</th><th>指数位</th><th>尾数位</th><th>最大值</th><th>1 附近的间隔</th></tr></thead><tbody>
<tr><td>FP32</td><td>32</td><td>8</td><td>23</td><td>3.4×10<sup>38</sup></td><td>1.19×10<sup>−7</sup></td></tr>
<tr><td>FP16</td><td>16</td><td>5</td><td>10</td><td>65504</td><td>9.77×10<sup>−4</sup></td></tr>
<tr><td>BF16</td><td>16</td><td>8</td><td>7</td><td>3.4×10<sup>38</sup></td><td>7.81×10<sup>−3</sup></td></tr>
<tr><td>FP8 E4M3</td><td>8</td><td>4</td><td>3</td><td>448</td><td>0.125</td></tr>
<tr><td>FP4 E2M1</td><td>4</td><td>2</td><td>1</td><td>6</td><td>0.5</td></tr>
</tbody></table>
<p><b>浮点数是怎么存的？</b>思路和中学的科学计数法完全一样：把一个数写成“有效数字 × 底数的若干次方”，让小数点可以“浮动”。计算机用二进制，任何一个非零二进制数总能写成 1.xxxx × 2<sup>指数</sup> 的形式，既然小数点前面永远是 1，那就干脆省掉不存，只存小数点后面的部分。于是<b>一个浮点数拆成三段来存：符号（1 位）、指数（若干位）、尾数（若干位）</b>。指数可正可负，为了不用额外再存一个正负号，硬件约定把实际指数加上一个固定的偏移量 bias（比如 8 位指数时 bias=127），统一存成非负整数；读出来时再减去 bias。拼起来，一个浮点数代表的值就是 (−1)<sup>符号</sup> × (1 + 尾数 ÷ 2<sup>尾数位数</sup>) × 2<sup>指数 − bias</sup>。</p>
#### 演示 12：0.1 的 FP32 位表示

<p>点一段看它是什么。</p>
<div class="demo">
<button class="ch1-bit" data-t="符号位是 0，表示正数。">符号 0</button>
<button class="ch1-bit" data-t="指数位是 01111011，十进制 123，减去 bias 127 得 −4。">指数 01111011</button>
<button class="ch1-bit" data-t="23 位尾数是 10011001100110011001101，算出来是 1.6000000238 × 2<sup>−4</sup> = 0.1000000015。">尾数 10011001100110011001101</button>
<p id="ch1-bit-out">0.1 的 FP32 一共 32 位：0 | 01111011 | 10011001100110011001101。点一段，看它是什么意思。</p>
</div>
<script>
(function(){
  var out=document.getElementById('ch1-bit-out');
  document.querySelectorAll('.ch1-bit').forEach(function(b){
    b.addEventListener('click',function(){
      document.querySelectorAll('.ch1-bit').forEach(function(x){x.classList.remove('on');});
      b.classList.add('on');
      out.innerHTML=b.getAttribute('data-t');
    });
  });
})();
</script>
<p>记住两条核心规律：<b>尾数位决定精度（有多准）</b>。尾数有 m 位，在 1 到 2 之间，每相邻两个能表示的数相差 2<sup>−m</sup>，这叫机器精度。数每翻一倍，相邻两数的绝对间隔也跟着翻一倍，但相对误差最多始终是半个间隔。FP32 有 7 位左右的十进制有效数字，FP16 约 3 位，BF16 只有 2 到 3 位。<b>指数位决定范围（能装多大）</b>。FP16 的指数只有 5 位，最大只能到 65504；而 BF16 的指数和 FP32 一样是 8 位，最大能到 3.4×10<sup>38</sup>。FP16 和 BF16 同为 16 位，设计哲学截然不同：FP16 精度更高，但上限太低容易爆掉；BF16 直接把 FP32 的后 16 位尾数粗暴砍掉，保留完整的 8 位指数——牺牲一点精度，换来和 FP32 一样宽广的范围，而且和 FP32 互转极其简单。</p>
<p><b>三个翻车现场：</b></p>
<ul>
<li><b>溢出（overflow）。</b>超过最大值的数无法表示，变成无穷大 inf。70000 在 FP16 里直接溢出成 inf，在 BF16 里是 70144。</li>
<li><b>下溢（underflow）。</b>太接近 0 的数无法表示，直接变成 0。10<sup>−8</sup> 在 FP16 里下溢成 0，BF16 里还能存成 1.001×10<sup>−8</sup>。</li>
<li><b>大数吃小数。</b>两个大小悬殊的数相加，小的那个会被直接“吞掉”。数越大，相邻两个浮点数的间隔也越大。在 FP16 里，到了 32 附近，相邻两数的间隔是 32×2<sup>−10</sup>=0.03125，此时把 0.01 加到 32 上，32.01 离 32 比离下一个格子 32.03125 更近，硬件四舍五入又退回 32。把 0.01 在 FP16 里一个个加 10000 次（正确答案 100），结果永远卡死在 <b>32.0</b>；而用 FP32 算，得到 100.003。</li>
</ul>
<p><b>混合精度：为什么还要存一份 FP32。</b>大模型训练用 BF16 做前向和反向（快、省显存），但参数的更新往往很小：学习率乘以梯度，可能只有 10<sup>−4</sup>、10<sup>−5</sup>。在 1.0 附近，BF16 的间隔是 2<sup>−7</sup>≈0.0078，一个 0.0001 的更新加上去，不到半个格子，直接被“大数吃小数”吞掉了。一个权重 1.0，每一步加 0.0001，加 1000 次，应该变成 1.1。用 BF16 存权重，结果一直是 <b>1.0</b>，一步也没动；用 FP32 存，得到 <b>1.1000</b>。所以混合精度训练要另存一份 <b>FP32 的主权重</b>：前向和反向计算用 BF16 加速，算出来的梯度更新先加在 FP32 的主权重上，再转成 BF16 给下一步前向用。</p>
<p><b>推理为什么能用更低的精度？</b>推理没有微小的更新累积，只需要把前向的每一步算准。实践表明，权重和激活用 BF16、FP8，甚至 4 位（INT4 / FP4），只要配合合适的“分组缩放”，模型的效果几乎不掉。位数减半，显存占用和从显存搬运的字节数直接减半，GPU 的计算吞吐也翻倍。这是大模型推理优化最核心的手段之一，接第七步的量化。</p>

### 计算量与 FLOPs：先学会算账

#### 演示 13：FLOPs 计算器

<p>输入矩阵的尺寸，算一次矩阵乘法要做多少次运算；也可以直接点预设。</p>
<div class="demo">
<label>s（token 数）<input id="ch1-flop-s" type="number" value="4" style="width:70px;"></label>
<label>k（输入维度）<input id="ch1-flop-k" type="number" value="4" style="width:70px;"></label>
<label>n（输出维度）<input id="ch1-flop-n" type="number" value="4" style="width:70px;"></label>
<button id="ch1-flop-calc">算一算</button>
<button class="ch1-flop-preset" data-s="4" data-k="4" data-n="4">TinyLM [4,4]@[4,4]</button>
<button class="ch1-flop-preset" data-s="4" data-k="4" data-n="8">线性层 [4,4]@[4,8]</button>
<p id="ch1-flop-out">TinyLM 的 [4, 4] @ [4, 4]：按 2mnk 估算是 2×4×4×4=<b>128 FLOPs</b>。精确数一数是 112：乘法 64 次，加法 48 次（每格 k 个乘积只需要加 k−1 次）。</p>
</div>
<script>
(function(){
  var out=document.getElementById('ch1-flop-out');
  function calc(s,k,n){
    var est=2*s*k*n;
    var mul=s*k*n, add=s*n*(k-1);
    out.innerHTML='['+s+', '+k+'] @ ['+k+', '+n+']：按 2mnk 估算是 2×'+s+'×'+k+'×'+n+'=<b>'+est.toLocaleString()+' FLOPs</b>。精确数一数：乘法 '+mul.toLocaleString()+' 次，加法 '+add.toLocaleString()+' 次，合计 '+(mul+add).toLocaleString()+' 次。估算和精确数的差别，是每格少算了一次加法；当 k 变成几千时，4096 和 4095 的这点差别完全可以忽略。';
  }
  document.getElementById('ch1-flop-calc').addEventListener('click',function(){
    var s=+document.getElementById('ch1-flop-s').value||0;
    var k=+document.getElementById('ch1-flop-k').value||0;
    var n=+document.getElementById('ch1-flop-n').value||0;
    calc(s,k,n);
  });
  document.querySelectorAll('.ch1-flop-preset').forEach(function(b){
    b.addEventListener('click',function(){
      var s=+b.getAttribute('data-s'), k=+b.getAttribute('data-k'), n=+b.getAttribute('data-n');
      document.getElementById('ch1-flop-s').value=s;
      document.getElementById('ch1-flop-k').value=k;
      document.getElementById('ch1-flop-n').value=n;
      calc(s,k,n);
      if(n===8){ out.innerHTML+=' 线性层 [4, 4] @ [4, 8]：估算 256，精确数是 224，再加偏置 4×8=32 次加法。偏置、激活函数这类逐元素运算，和动辄几千万次的矩阵乘法相比小到可以忽略。'; }
    });
  });
})();
</script>
<p><b>FLOPs 和 FLOPS 是两回事。</b>FLOP 是一次基本的浮点运算：做一次加法，或者做一次乘法。一个任务总共要做多少次浮点运算，叫它的<b>计算量</b>，单位写作 <b>FLOPs</b>（复数，注意结尾是小写 s）。硬件每秒钟能做多少次浮点运算，叫<b>算力</b>，单位写作 <b>FLOPS</b>（FLOP per second，注意结尾是大写 S）。一张 H100 的 BF16 稠密算力约 989 TFLOPS，即每秒钟能做 989 万亿次浮点运算。两者相除，就是不考虑任何等待时的理想计算时间：<b>理想时间 ≈ 计算量（FLOPs）÷ 算力（FLOPS）</b>。之所以说是“理想”，是因为硬件很少能一直满负荷计算。</p>
<p><b>矩阵乘法：2mnk。</b>[m, k] @ [k, n] 的结果矩阵有 m×n 格，每一格都要做一次 k 维点积：先把 k 对数分别相乘（k 次乘法），再把这 k 个乘积加起来。实际估算时，为了方便，通常把一次乘法加一次加法（一次乘加）算成 2 次运算，于是整个矩阵乘法的计算量就是 <b>2·m·n·k FLOPs</b>。</p>
<p><b>推广到整个模型：2N。</b>大模型的计算几乎全在线性层的矩阵乘法里。当模型处理 1 个 token 时，它的向量 [1, d] 乘以一个 [d, d<sub>out</sub>] 的权重矩阵，套用 2mnk 就是 2×1×d×d<sub>out</sub> 次运算，而 d×d<sub>out</sub> 正好就是这个权重矩阵的参数个数。所以 <b>1 个 token 前向走一遍，约 2N 次运算</b>，N 是模型的参数量（嵌入表除外，因为查嵌入表只是按编号取一行，不做乘法）。Llama-3-8B 有 80.3 亿参数，去掉 5.3 亿的嵌入表，是 75.0 亿，所以每个 token 约 2×75.0 亿 = <b>15.0 GFLOP</b>。这里还没算注意力里 q 和 k、权重和 v 的乘法：上下文 2048 时，每个 token 大约多算 1.07 GFLOP，占 7%。上下文越长，这部分占的比例就越大。</p>
<p><b>从计算量到时间：为什么算得快却跑得慢。</b>H100 按 989 TFLOPS 算：处理一段 1000 个 token 的提示，计算量 1000×15.0 GFLOP=15.0 TFLOP，满算力只要 <b>15.2 毫秒</b>；生成 1 个 token，计算量 15.0 GFLOP，满算力只要 <b>15.2 微秒</b>。可实际上，在 H100 上生成 1 个 token 要花好几毫秒，比这个估算慢了上百倍。为什么？因为计算器里还有另一笔账：<b>搬运数据的时间</b>。生成 1 个 token 时，只做了 15.0 GFLOP 的计算，却要把 Llama-3-8B 的 16 GB 权重全部从显存里读进计算单元一遍。GPU 算得极快，但从显存搬数据的通道带宽有限（H100 约 3.35 TB/s，读 16 GB 就要约 4.8 毫秒），计算单元 99% 的时间都在干等数据搬过来。计算量只是故事的一半，另一半是数据搬运——第七步已经讲过这笔账。</p>
<p><b>估算的套路。</b>看到一个新模型，先问参数量 N：推理每个 token 约 2N。再除以硬件的算力和利用率，就立刻得到了时间的量级。这个粗算在后面会用无数次。稀疏的模型要看激活参数：MoE 模型每个 token 只挑一部分专家来算，DeepSeek-V3 总共 6710 亿参数，每个 token 只激活约 370 亿，计算量就按 370 亿来算。还有一点要分清：<b>参数量 ≠ 计算量</b>。参数量是存多少个数，计算量是算多少次。一个 token 的计算量约是参数量的 2 倍；处理 s 个 token，就是 2N×s。</p>
<p>训练每个 token 约 6N、总计算量 6NT 的部分，留给训练子项目，这里不展开。</p>
### 导数与梯度：能算出来才算懂

导数是单变量函数在某点的变化率。梯度是多元函数对每个变量求偏导组成的向量，指向函数值上升最快的方向。模型训练靠梯度反向传播更新参数，推理时不更新参数，但要看懂公式必须先懂它。把它放在 0.1 的最后，是因为推理本身用不上导数——它是为以后看训练准备的。

#### 演示 14：导数，拖动滑块看变化率

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<label>x = <span id="deriv-x-val">2</span> <input id="deriv-x" type="range" min="-3" max="3" step="0.5" value="2" style="width:200px;"></label>
<p id="deriv-out">f(x) = x² = 4，f'(x) = 2x = 4。x 每增加一点点，f 大约增加 4 倍那么多。</p>
</div>
<script>
(function(){
  var s=document.getElementById('deriv-x');
  s.addEventListener('input', function(){
    var x=parseFloat(s.value);
    document.getElementById('deriv-x-val').textContent=x;
    document.getElementById('deriv-out').textContent='f(x) = x² = '+(x*x)+ '，f\'(x) = 2x = '+(2*x)+'。x 每增加一点点，f 大约增加 '+(2*x)+' 倍那么多。';
  });
})();
</script>

#### 演示 15：梯度下降，点一步走一步

损失 $L(w) = w^2$，起点 $w = 5$。梯度是 $2w$，更新是 $w \leftarrow w - lr \times 2w$。学习率太大就发散，太小就走得慢，点一点试试。

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<label>学习率 lr = <span id="gd-lr-val">0.1</span> <input id="gd-lr" type="range" min="0.01" max="1.1" step="0.01" value="0.1" style="width:200px;"></label>
<button id="gd-step" style="padding:6px 12px;cursor:pointer;">走一步</button>
<button id="gd-reset" style="padding:6px 12px;cursor:pointer;">回到 w=5</button>
<p id="gd-out">w = 5，损失 L = 25</p>
</div>
<script>
(function(){
  var w=5, lr=0.1;
  var out=document.getElementById('gd-out');
  function render(){ out.textContent='w = '+w.toFixed(3)+'，损失 L = w² = '+(w*w).toFixed(3)+'，梯度 2w = '+(2*w).toFixed(3); }
  document.getElementById('gd-lr').addEventListener('input', function(){ lr=parseFloat(this.value); document.getElementById('gd-lr-val').textContent=lr; });
  document.getElementById('gd-step').addEventListener('click', function(){ w=w-lr*2*w; render(); });
  document.getElementById('gd-reset').addEventListener('click', function(){ w=5; render(); });
  render();
})();
</script>

## 0.2 Python 基础

Python 是一门计算机编程语言。先看一个能点的演示，再看要点，完整代码折在下面，输出在注释里。

#### 演示 16：列表分片，拖动看取到谁

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<p>arr = [1, 2, 3, 4, 5]</p>
<label>起点 <input id="slice-s" type="range" min="0" max="4" step="1" value="1" style="width:150px;"> <span id="slice-s-val">1</span></label>
<label>终点 <input id="slice-e" type="range" min="1" max="5" step="1" value="4" style="width:150px;"> <span id="slice-e-val">4</span></label>
<p id="slice-out">arr[1:4] = [2, 3, 4]，取下标 1、2、3，不取 4。</p>
</div>
<script>
(function(){
  var arr=[1,2,3,4,5];
  function render(){
    var s=+document.getElementById('slice-s').value, e=+document.getElementById('slice-e').value;
    document.getElementById('slice-s-val').textContent=s;
    document.getElementById('slice-e-val').textContent=e;
    if(e<=s){ document.getElementById('slice-out').textContent='arr['+s+':'+e+'] = []，终点必须大于起点。'; return; }
    document.getElementById('slice-out').textContent='arr['+s+':'+e+'] = ['+arr.slice(s,e).join(', ')+']，取下标 '+s+' 到 '+(e-1)+'，不取 '+e+'。';
  }
  document.getElementById('slice-s').addEventListener('input', render);
  document.getElementById('slice-e').addEventListener('input', render);
  render();
})();
</script>

### 关键点，一句话一个

- `self` 就是实例自己。`self.dim` 是这个实例的属性，`self.forward()` 是这个实例的方法。
- `__init__` 在 `Module(dim=4)` 那一刻自动跑，用来把参数存下来。
- 分片左闭右开：`arr[1:4]` 取下标 1、2、3，不取 4。
- `f"..."` 是 f-string，大括号里的变量会被算出来再拼进字符串。
- Transformer 里所有模块都是类，都是这个套路：`__init__` 里建参数，`forward` 里写计算流程。

<details>
<summary>展开看完整代码：先修的全部 Python 要点（输出在注释里）</summary>

```python
# 1. 变量与基础类型
num = 10          # 整数
arr = [1, 2, 3, 4, 5]  # 其他语言中叫数组（array），Python 中叫列表（list）

# 2. 函数定义
def add(x, y):
    return x + y

res = add(arr[0], arr[1])
print(f"arr[0] 值: {arr[0]}")  # arr[0] 值: 1
print(f"arr[1] 值: {arr[1]}")  # arr[1] 值: 2
print(f"add(arr[0], arr[1]) 的结果：{add(arr[0], arr[1])}")  # 结果：3

# 3. 分支 + 循环：for 和 while 是一回事，for 更常用
for i in range(3):
    if num > 3:
        print(f"第{i}轮: {i}")  # 第0轮: 0，第1轮: 1，第2轮: 2

i = 0
while i < 3:
    if num > 3:
        print(f"第{i}轮: {i}")
    i += 1

# 4. 列表分片（左闭右开）
sub_arr = arr[1:4]  # 得到 [2, 3, 4]，下标范围为 [1, 4)
print(f"原始数组 arr：{arr}")       # [1, 2, 3, 4, 5]
print(f"arr[1:4]：{sub_arr}")      # [2, 3, 4]

# 5. 一个简单的类；简单来说，类 = 属性 + 方法（类内部的函数）
class Module:
    def __init__(self, dim):
        # __init__ 是构造函数，创建实例时自动执行，用于初始化属性
        self.dim = dim  # 实例属性

    # 定义一个方法
    def forward(self, x):
        return x * self.dim  # 通过 self.xxx 访问实例的属性和方法

# 初始化实例并使用
net = Module(dim=4)
print(f"net.dim: {net.dim}")  # net.dim: 4
print(f"net.forward(3) 的结果: {net.forward(3)}")  # 结果为 12
```

</details>

## 0.3 PyTorch 基础

PyTorch 是基于 Python 的深度学习框架 / 代码库，用来搭建和训练神经网络，自动完成张量运算与梯度求导。

### 先看形状怎么走

| 步骤 | 形状 | 发生了什么 |
| --- | --- | --- |
| 创建 x | (3,) | 一维张量，开启梯度追踪 |
| 创建 y | (3, 3) | 二维张量 |
| y 搬到设备 | (3, 3) | `.to(device)`，CPU 或 GPU |
| 矩阵乘法 x @ w | (3,) | 向量乘矩阵，还是 (3,) |
| 网络输入 → 输出 | (3, 10) → (3, 2) | nn.Linear(10, 2)，每行独立算 |

### 关键点，一句话一个

- `torch.tensor` 是多维数组，`shape` 告诉你每一维多大，`requires_grad=True` 才追踪梯度。
- `.to(device)` 把张量搬到 GPU 或 CPU，模型和数据必须在同一个设备上，否则报错。
- `x @ w` 就是矩阵乘法，`@` 是 Python 的矩阵乘法运算符。
- 所有网络都继承 `nn.Module`，`__init__` 里建层，`forward` 里写流程，调用 `net(x)` 时自动走 `forward`。
- `nn.Linear(10, 2)`：输入 10 维，输出 2 维，内部就是 `y = x @ W.T`，W 的形状是 (2, 10)。

<details>
<summary>展开看完整代码：创建张量、矩阵乘法、定义一个网络</summary>

```python
import torch
import torch.nn as nn

# 1. 创建张量 Tensor（深度学习的基础数据结构，本质上是多维数组，
#    但支持梯度自动计算，以及搬到 GPU 上进行并行计算）
# 一维常量张量
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
print(f"张量 x 的值：{x}")            # tensor([1., 2., 3.], requires_grad=True)
print(f"张量 x 的形状：{x.shape}")    # torch.Size([3])
print(f"张量 x 是否开启梯度追踪：{x.requires_grad}")  # True

# 二维常量张量
y = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
print(f"张量 y 的形状：{y.shape}")    # torch.Size([3, 3])
print(f"张量 y 是否开启梯度追踪：{y.requires_grad}")  # False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 将张量迁移到目标设备
y_gpu = y.to(device)
print(f"迁移后张量 y_gpu 所在的设备：{y_gpu.device}")

# 2. 矩阵乘法（Transformer 大模型最核心的基础运算）
w = torch.ones(3, 3)
y = x @ w  # 写法等价于 torch.matmul(x, w)
print(f"矩阵乘法结果 y：{y}")  # tensor([3., 3., 3.], grad_fn=<MmBackward0>)

# 3. 一个简单网络的定义（PyTorch 中所有网络都继承 nn.Module 基类）
class Net(nn.Module):
    def __init__(self):
        super().__init__()  # 固定写法，必须调用父类的构造函数
        self.fc = nn.Linear(10, 2)  # 全连接层：输入维度 10，输出维度 2

    # 前向传播函数：定义数据在网络里的计算流程
    def forward(self, x):
        return self.fc(x)  # x * W_fc, (1, 10) * (10, 2) -> (1, 2)

# 初始化网络实例并运行
net = Net()
input_x = torch.randn(3, 10)  # (3, 10)
output = net(input_x)  # 把实例名 net 当作函数来用，相当于 net.forward(input_x)
print(f"网络输入形状：{input_x.shape}")   # torch.Size([3, 10])
print(f"网络输出形状：{output.shape}")   # torch.Size([3, 2])
```

</details>

## 1.2 Tensor 基本运算

在 Transformer 中，很多计算是对 "batch-like" 维度的批量操作。这一节是先修里最重要的一节，每一个概念都有图。

### Batch、Sequence、Head：三个维度各管什么

先把形状记死：一个 Transformer 输入的形状是 `(batch, seq, d_model)`，比如 `(2, 3, 4)`。

- **Batch 维度**：对 batch 中每个样本独立执行相同的 Transformer 前向操作。batch 0 和 batch 1 互不干扰，只是拼在一起算，省时间。
- **Sequence 维度**：RMSNorm、FFN 等“逐位置”操作，在序列的每个 token 上独立执行。一个 token 算自己的，不看别的 token。
- **Head 维度**：多头注意力中，注意力计算在每个头上独立批量执行。每个头看关系的角度不同。

#### 演示 17：Tensor 三维图，点 batch / seq / head 看它管哪一块

形状是 (batch=2, seq=3, d_model=4)，d_model=4 再拆成 head=2、每头 d=2。下面点一个模式，看高亮的是哪一块。

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<button id="t-mode-batch" style="padding:6px 12px;cursor:pointer;">按 Batch 看</button>
<button id="t-mode-seq" style="padding:6px 12px;cursor:pointer;">按 Sequence 看</button>
<button id="t-mode-head" style="padding:6px 12px;cursor:pointer;">按 Head 看</button>
<button id="t-next" style="padding:6px 12px;cursor:pointer;">换一个看</button>
<p id="t-explain">按 Batch 看：第 0 个样本。batch 0 和 batch 1 各算各的，互不干扰。</p>
<div id="t-grid"></div>
</div>
<script>
(function(){
  var mode='batch', idx=0;
  var tokens=[['猫','吃','鱼'],['我','爱','你']];
  function render(){
    var html='';
    for(var b=0;b<2;b++){
      html+='<div style="display:inline-block;vertical-align:top;margin:6px;padding:6px;border:1px solid #888;border-radius:6px;">';
      html+='<div><strong>batch '+b+'</strong>（第 '+(b+1)+' 个样本）</div>';
      for(var s=0;s<3;s++){
        var rowOn = (mode==='batch' && b===idx) || (mode==='seq' && s===idx);
        html+='<div style="margin:4px 0;">'+tokens[b][s]+'：';
        for(var h=0;h<2;h++){
          var headOn = mode==='head' && h===idx;
          var color = h===0 ? '#2563eb' : '#dc2626';
          var on = rowOn || headOn;
          for(var d=0;d<2;d++){
            var v=(b*12+s*4+h*2+d+1);
            html+='<span style="display:inline-block;width:28px;text-align:center;padding:4px 0;margin:1px;border:1px solid '+(on?color:'#888')+';border-radius:4px;background:'+(on?color:'#fff')+';color:'+(on?'#fff':'#000')+';">'+v+'</span>';
          }
          html+='<span style="margin-right:6px;color:'+color+';"> 头'+h+'</span>';
        }
        html+='</div>';
      }
      html+='</div>';
    }
    document.getElementById('t-grid').innerHTML=html;
    var max = mode==='head'?2:(mode==='seq'?3:2);
    var label = mode==='batch' ? '按 Batch 看：第 '+idx+' 个样本。batch 0 和 batch 1 各算各的，互不干扰。'
      : mode==='seq' ? '按 Sequence 看：第 '+idx+' 个 token。RMSNorm、FFN 都是逐个 token 独立算的。'
      : '按 Head 看：第 '+idx+' 个头。d_model=4 拆成 2 个头，每头 d=2，两个头各算各的注意力。';
    document.getElementById('t-explain').textContent=label+'（一共 '+max+' 个，点“换一个看”切换）';
  }
  function setMode(m){ mode=m; idx=0; render(); }
  document.getElementById('t-mode-batch').addEventListener('click', function(){ setMode('batch'); });
  document.getElementById('t-mode-seq').addEventListener('click', function(){ setMode('seq'); });
  document.getElementById('t-mode-head').addEventListener('click', function(){ setMode('head'); });
  document.getElementById('t-next').addEventListener('click', function(){ var max=mode==='head'?2:(mode==='seq'?3:2); idx=(idx+1)%max; render(); });
  render();
})();
</script>

记住这张图的读法：batch 是“第几个样本”，seq 是“第几个 token”，head 是“第几个角度”。后面的注意力、FFN、RMSNorm，都是在这三个维度上分工的。

### 场景 1：矩阵乘法，含 batch 广播

先看演示：选 batch，再点结果格子，看每个 batch 怎么独立算。

#### 演示 18：带 batch 的矩阵乘法，选 batch 再点结果格子

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<button id="bm-batch0" style="padding:6px 12px;cursor:pointer;">batch 0</button>
<button id="bm-batch1" style="padding:6px 12px;cursor:pointer;">batch 1</button>
<div id="bm-grid"></div>
<p id="bm-explain">选 batch，再点结果格子。</p>
</div>
<script>
(function(){
  var batchA=[[[1,2],[3,4]],[[5,6],[7,8]]], W=[[1,1],[0,1]];
  var b=0;
  function render(){
    var A=batchA[b], C=[[0,0],[0,0]];
    for(var i=0;i<2;i++) for(var j=0;j<2;j++) C[i][j]=A[i][0]*W[0][j]+A[i][1]*W[1][j];
    var html='<p>A (batch '+b+') = [['+A[0].join(', ')+'], ['+A[1].join(', ')+']]，W = [[1, 1], [0, 1]]</p><table style="border-collapse:collapse;">';
    for(var i=0;i<2;i++){ html+='<tr>'; for(var j=0;j<2;j++){ html+='<td><button data-i="'+i+'" data-j="'+j+'" style="padding:8px 14px;margin:2px;cursor:pointer;">'+C[i][j]+'</button></td>'; } html+='</tr>'; }
    html+='</table>';
    document.getElementById('bm-grid').innerHTML=html;
    document.querySelectorAll('#bm-grid button').forEach(function(btn){
      btn.addEventListener('click', function(){
        var i=+btn.getAttribute('data-i'), j=+btn.getAttribute('data-j');
        document.getElementById('bm-explain').textContent='batch '+b+'，C['+i+']['+j+'] = '+A[i][0]+'×'+W[0][j]+' + '+A[i][1]+'×'+W[1][j]+' = '+C[i][j]+'。这个 batch 只和 W 算，和另一个 batch 无关。';
      });
    });
  }
  document.getElementById('bm-batch0').addEventListener('click', function(){ b=0; render(); });
  document.getElementById('bm-batch1').addEventListener('click', function(){ b=1; render(); });
  render();
})();
</script>

<details>
<summary>展开看完整代码：带 batch 的矩阵乘法与 einsum 写法</summary>

```python
import torch
from einops import einsum

# 1.1 普通二维矩阵乘法 (2, 2) @ (2, 2)
a = torch.tensor([[1, 2],
                  [3, 4]])
b = torch.tensor([[1, 0],
                  [2, 1]])
out_mat = a @ b  # [[5, 2], [11, 4]]，形状 (2, 2)

# 1.2 带 batch 的矩阵乘法广播 (batch=2, 2, 2) @ (2, 2)
batch_a = torch.tensor([
    [[1, 2],
     [3, 4]],
    [[5, 6],
     [7, 8]]
])  # (2, 2, 2)
w = torch.tensor([[1, 1],
                  [0, 1]])  # (2, 2)
# 矩阵乘法会被自动广播到前面的所有维度上，
# batch 中每一个 (2, 2) 矩阵独立和 w 做矩阵乘法
out_batch = batch_a @ w
# batch 0: [[1, 3], [3, 7]]；batch 1: [[5, 11], [7, 15]]，形状 (2, 2, 2)

# einsum 优雅写法：输入输出维度映射清清楚楚，
# 自动处理任意前置 batch 维度的广播
out_ein = einsum(batch_a, w, "b n k, k m -> b n m")
```

</details>

### 场景 2：逐点乘法，含广播

先看演示：点一下，看 (1, 2) 怎么变成 (2, 2)。

#### 演示 19：广播，点一下看 (1, 2) 怎么变成 (2, 2)

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<p>m = [[1, 2], [3, 4]]，v = [[2, 3]]</p>
<button id="bc-show" style="padding:6px 12px;cursor:pointer;">展开广播</button>
<p id="bc-out">v 只有一行，形状 (1, 2)。</p>
</div>
<script>
(function(){
  var shown=false;
  document.getElementById('bc-show').addEventListener('click', function(){
    shown=!shown;
    document.getElementById('bc-out').textContent = shown
      ? '广播后 v 变成 [[2, 3], [2, 3]]，形状 (2, 2)。再逐个位置相乘：1×2=2，2×3=6，3×2=6，4×3=12，结果 [[2, 6], [6, 12]]。'
      : 'v 只有一行，形状 (1, 2)。';
    this.textContent = shown ? '收起' : '展开广播';
  });
})();
</script>

广播规则，一句话：缺的那一维会被复制，直到形状对齐。只在维度是 1 或者缺失时才能广播，否则报错。

<details>
<summary>展开看完整代码：逐点乘法与广播</summary>

```python
m = torch.tensor([[1, 2],
                  [3, 4]])  # (2, 2)
v = torch.tensor([[2, 3]])   # (1, 2)，触发广播机制
out_elem = m * v
# (1, 2) 的 v 会被复制扩展为 (2, 2)，再对应位置元素相乘
# 结果 [[2, 6], [6, 12]]，形状 (2, 2)
```

</details>

### 场景 3：归约求和，沿最后一维

先看演示：点一行，看它怎么变成一个数。

#### 演示 20：归约求和，点一行算一行

t = [[1, 2], [3, 4], [5, 6]]，沿最后一维求和。点一行，看它变成一个数。

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<button class="sum-row" data-row="0" style="padding:8px 12px;margin:2px;cursor:pointer;">[1, 2]</button>
<button class="sum-row" data-row="1" style="padding:8px 12px;margin:2px;cursor:pointer;">[3, 4]</button>
<button class="sum-row" data-row="2" style="padding:8px 12px;margin:2px;cursor:pointer;">[5, 6]</button>
<p id="sum-out">还没点。求和后最后一维消失了。</p>
</div>
<script>
(function(){
  var rows=[[1,2],[3,4],[5,6]];
  var done=[false,false,false];
  document.querySelectorAll('.sum-row').forEach(function(b){
    b.addEventListener('click', function(){
      var i=+b.getAttribute('data-row');
      if(done[i]) return;
      done[i]=true; b.style.opacity=0.5;
      var parts=done.map(function(d,k){return d?('第'+(k+1)+'行：'+rows[k][0]+'+'+rows[k][1]+'='+(rows[k][0]+rows[k][1])):null;}).filter(Boolean);
      document.getElementById('sum-out').textContent = parts.join('；')+'。'+(done.every(Boolean)?'三行都算完：[3, 7, 11]，形状从 (3, 2) 变成 (3,)，最后一维被消掉了。':'求和后那一维消失，(3, 2) 变成 (3,)。');
    });
  });
})();
</script>

<details>
<summary>展开看完整代码：沿最后一维归约求和</summary>

```python
t = torch.tensor([[1, 2],
                  [3, 4],
                  [5, 6]])
sum_last = t.sum(dim=-1)
# dim=-1 代表沿着最后一个维度做归约求和，该维度会被消除
# 结果 [3, 7, 11]，形状 (3,)
```

</details>

`dim=-1` 就是最后一维。求和后那一维消失了，(3, 2) 变成 (3,)。这个操作在注意力里到处都是：分数加权求和、归一化，都是沿某一维消掉它。

### 场景 4：维度拆分与重排 rearrange

先看演示：点一下，看 8 维怎么拆成 2 个头。

#### 演示 21：rearrange，8 维怎么拆成 2 个头 × 4 维

<div style="border:1px solid #888;padding:12px;border-radius:8px;">
<p>一个 token 的 8 维向量：[1, 2, 3, 4, 5, 6, 7, 8]</p>
<button id="rg-split" style="padding:6px 12px;cursor:pointer;">拆成 2 个头</button>
<p id="rg-out">还没拆。d_model=8，h=2，每头 d=4。</p>
</div>
<script>
(function(){
  var split=false;
  document.getElementById('rg-split').addEventListener('click', function(){
    split=!split;
    document.getElementById('rg-out').innerHTML = split
      ? '头 0：[1, 2, 3, 4]（蓝色）&nbsp;&nbsp;头 1：[5, 6, 7, 8]（红色）。rearrange 写成 "b s (h d) -&gt; b h s d"，就是把 8 拆成 2×4，再把 head 维提到 seq 前面。'
      : '还没拆。d_model=8，h=2，每头 d=4。';
    this.textContent = split ? '合回去' : '拆成 2 个头';
  });
})();
</script>

<details>
<summary>展开看完整代码：view + transpose 与 rearrange 对照</summary>

```python
from einops import rearrange

# (batch, seq, d_model)，d_model=8 拆分为 h=2, d=4
x = torch.tensor([
    [[1, 2, 3, 4, 5, 6, 7, 8],
     [9, 10, 11, 12, 13, 14, 15, 16]]
])  # shape (batch=1, seq=2, d_model=8)

# 传统抽象写法：view 做维度拆分，再 transpose 交换维度，难读且易错
x_trad = x.view(1, 2, 2, 4).transpose(1, 2)
# 形状 (1, 2, 2, 4)

# rearrange 优雅写法：显式声明维度拆分与顺序变换，替代 view + transpose
x_rearr = rearrange(x, "b s (h d) -> b h s d", h=2, d=4)
# 形状 (1, 2, 2, 4)，和上面结果一样，但一眼就能看懂
```

</details>

### 1.2.1 数学记号与代码实现的差异：行向量 vs 列向量

在机器学习中，传统数学推导与 PyTorch 代码实现的核心差异在于向量排布方式：数学习惯使用列向量，而 PyTorch 默认使用行优先内存排布。

- **传统数学（列向量）**：线性变换通常表示为 $y = Wx$，若要进行批处理（Batching），Batch 维度需放在最后，即 $\tilde{X} \in \mathbb{R}^{d_{in} \times batch}$。
- **PyTorch（行向量）**：线性变换表示为 $y = xW^T$。这种方式使得批处理极其自然，只需在最外层增加维度，输入即可直接转化为符合直觉的 $X \in \mathbb{R}^{batch \times d_{in}}$ 格式。

对照着看：

|  | 数学（列向量） | PyTorch（行向量） |
| --- | --- | --- |
| 一个样本 | $y = Wx$，$x$ 是列向量 | $y = xW^T$，$x$ 是行向量 |
| 一批样本 | $\tilde{X} \in \mathbb{R}^{d_{in} \times batch}$，batch 在最后 | $X \in \mathbb{R}^{batch \times d_{in}}$，batch 在最外层 |
| 代码里 | 很少这样写 | `x @ W.T`，到处都是这个写法 |

记住结论就行：看到 `x @ W.T`，就是行向量的线性层，输入是 (batch, d_in)，输出是 (batch, d_out)。

## 自测：先修过关了吗

先自己答，答完再对答案。

### 第 1 题

不看上面，能说出 (batch, seq, d_model) 三个维度各管什么吗？

<details>
<summary>点开看解析和答案</summary>

- batch：第几个样本。batch 0 和 batch 1 各算各的，互不干扰，只是拼在一起算。
- seq：第几个 token。RMSNorm、FFN 都是逐个 token 独立算的。
- d_model：一个 token 的向量有多长，比如 4 维。注意力里它再拆成 head × 每头维度。

</details>

### 第 2 题

(2, 2, 2) @ (2, 2) 的结果是什么形状？每个 batch 怎么算？

<details>
<summary>点开看解析和答案</summary>

结果形状是 (2, 2, 2)。前面那个 2 是 batch 数，算的时候 batch 维不动，batch 里的每个 (2, 2) 矩阵各自和后面的 (2, 2) 矩阵做普通矩阵乘法。

比如 batch_a = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]，w = [[1, 1], [0, 1]]，结果 batch 0 是 [[1, 3], [3, 7]]，batch 1 是 [[5, 11], [7, 15]]。两个 batch 互不干扰。

</details>

### 第 3 题

(1, 2) 和 (2, 2) 相乘，会广播成什么？结果是多少？

<details>
<summary>点开看解析和答案</summary>

拿 m = [[1, 2], [3, 4]]，v = [[2, 3]] 来说。v 形状 (1, 2)，第一维是 1，会被复制扩展成 (2, 2)，变成 [[2, 3], [2, 3]]，再逐个位置相乘。

结果是 [[2, 6], [6, 12]]：1×2=2，2×3=6，3×2=6，4×3=12。

广播规则：缺的那一维会被复制，直到形状对齐，只在维度是 1 或者缺失时才能广播，否则报错。

</details>

### 第 4 题

`rearrange(x, "b s (h d) -> b h s d", h=2, d=4)` 里，(h d) 是什么意思？

<details>
<summary>点开看解析和答案</summary>

(h d) 是把原来的一维拆成两维。x 的形状是 (1, 2, 8)，最后一维 d_model=8，拆成 h=2 个头、每头 d=4，变成 (1, 2, 2, 4)，再把 head 维提到 seq 前面，变成 (1, 2, 2, 4)，也就是 (batch, head, seq, d)。

括号的意思就是“这一维是拼出来的，拆开它”。不写括号，rearrange 不知道 8 是 2×4 还是 4×2。

</details>

### 第 5 题

`x @ W.T` 里，W 的形状为什么是 (d_out, d_in)？

<details>
<summary>点开看解析和答案</summary>

因为 PyTorch 用行向量，线性层是 $y = xW^T$。x 的形状是 (batch, d_in)，要输出 (batch, d_out)，就得让 $W^T$ 是 (d_in, d_out)，所以 W 本身是 (d_out, d_in)。

对照数学的列向量写法 $y = Wx$：W 也是 (d_out, d_in)，只是 x 是列向量。W 的形状没变，变的是 x 摆成行还是列。

</details>

全答得出来，先修就过了。

---

下一步：[第一步：分词，文本怎么变成数字](/posts/llm-study-notes-inference-tokenization/)
