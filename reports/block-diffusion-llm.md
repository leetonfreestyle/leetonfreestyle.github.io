# Block Diffusion LLM 发展脉络调研报告

> 调研截止日期：2026-12-19｜覆盖时间范围：2015 年至 2026 年 12 月｜研究对象：以块扩散（Block Diffusion，亦称半自回归扩散、BDLM、BD3-LM）为核心的扩散语言模型技术路线

## 摘要

块扩散语言模型（Block Diffusion Language Model，BDLM）把序列切分为固定长度的块：块内执行双向并行的离散扩散去噪，块与块之间按自回归方式条件生成。这一形式最早由 Arriola 等人的 BD3-LM（Block Discrete Denoising Diffusion Language Models）系统化提出，论文于 2025 年 3 月公开，并入选 ICLR 2025 Oral。[cite:1](#cite-1)[cite:2](#cite-2)[cite:4](#cite-4)

从范式位置看，块扩散是自回归与全序列扩散之间的连续插值：块大小 \(L'=1\) 时退化为自回归模型，\(L'=N\) 时退化为全序列扩散，中间取值同时获得“块内并行”和“块间因果”两种性质。[cite:1](#cite-1) 这一特性使块扩散同时具备任意长度生成、跨块 KV cache 复用与并行采样三项能力，恰好补上 2024 年前后离散扩散语言模型最受诟病的三个短板。[cite:1](#cite-1)

发展脉络可归纳为四个阶段。第一阶段（2015–2024）是三条源流的独立演化：离散扩散理论、掩码迭代精炼、块级半自回归生成。第二阶段（2025 年 3 月）是 BD3-LM 确立范式，把训练目标、梯度方差与噪声调度等工程难题一并解决。第三阶段（2025 年中）是全序列扩散语言模型的规模化验证与商业化：LLaDA、Dream 7B、Mercury、Gemini Diffusion、Seed Diffusion 等证明离散扩散可以在大模型上成立，而业界为推理吞吐迅速向块级、半自回归解码收敛（Seed Diffusion、Fast-dLLM、Fast-dLLM v2）。[cite:5](#cite-5)[cite:8](#cite-8)[cite:10](#cite-10)[cite:14](#cite-14)[cite:16](#cite-16)[cite:18](#cite-18)[cite:19](#cite-19)

第四阶段（2025 年末至 2026 年）的主线是“从零训练”转向“自回归到块扩散的转换”、模型规模推至 100B、开源权重与消费级硬件落地，以及围绕块结构的推理系统与理论再评估。代表进展包括 LLaDA2.0/2.1、SDAR、NBDiff、Fast-dLLM v2、DiffusionGemma、Mercury 2/2.5/3，以及块重叠解码、跨块并行、自适应块大小等一系列 2026 年工作。[cite:6](#cite-6)[cite:7](#cite-7)[cite:20](#cite-20)[cite:21](#cite-21)[cite:22](#cite-22)[cite:23](#cite-23)[cite:24](#cite-24)[cite:28](#cite-28)[cite:30](#cite-30)[cite:31](#cite-31)

2026 年下半年的证据还揭示了块扩散的代价：跨块自回归使模型在跨块事实上的反向召回率从块内 68–82% 跌至 0.8% 以下，被称为“块边界诅咒”；另有研究指出块结构会损失宏观全局连贯性。与此同时，重新标定的缩放律显示，块扩散与编码器-解码器结合后，扩散模型相对自回归模型的预训练计算差距可从常被引用的 16 倍压缩到块大小 4 时的约 3 倍。[cite:33](#cite-33)[cite:36](#cite-36)[cite:34](#cite-34)[cite:38](#cite-38)

总体判断：块扩散并非单一模型，而是连接自回归与扩散的可调接口。2025–2026 年的竞争主线已经从“能否把扩散语言模型做大”转为“能否以接近自回归的训练与推理成本完成块扩散转换，并修补跨块因果结构带来的能力损失”。

## 技术演进图谱（Mermaid）

下图以五个阶段刻画块扩散语言模型的演进：2015–2024 年离散扩散理论、掩码迭代精炼与块级半自回归三条源流各自成熟，2025 年 3 月 BD3-LM 把块间自回归分解与块内离散扩散合为一体，同年全序列扩散模型完成规模化验证并把块结构用于推理加速，2025 年末至 2026 年主线转向自回归到块扩散的转换、百亿级部署与本地硬件落地，2026 年下半年集中暴露并修补跨块因果的结构性代价，同时重估扩散与自回归的训练计算差距。节点统一标注为“年份 · 名称”与一句定位，箭头表示目标简化、结构继承与工程合流关系。演进的主动力是寻找自回归与扩散之间的可调接口，并同时满足变长生成、跨块 KV cache 复用与并行采样三项诉求。

> 图例：蓝色 = 关键论文｜绿色 = 关键模型或系统｜橙色 = 关键技术报告、规范或评测｜粉色 = 里程碑事件。

```mermaid
flowchart LR
  subgraph SG1["阶段一 · 三条源流的独立演化（2015–2024）"]
    direction TB
    B1["2019 · Mask-Predict<br/>掩码迭代精炼 · 掩码生成范式开端"]:::paper
    B2["2021 · D3PM<br/>离散状态空间扩散 · 转移矩阵连接掩码与自回归"]:::paper
    B3["2022 · MaskGIT<br/>图像离散掩码迭代精炼 · 相对自回归最高加速 64 倍"]:::paper
    B4["2022 · SSD-LM<br/>半自回归分块加单纯形扩散 · 支持可变输出长度"]:::paper
    B5["2024 · SEDD<br/>得分熵离散扩散目标 · ICML 2024 最佳论文"]:::paper
    B6["2024 · MDLM<br/>Rao-Blackwell 化简化掩码目标 · 附半自回归采样器"]:::paper
  end
  subgraph SG2["阶段二 · BD3-LM 确立块扩散范式（2025 年 3 月）"]
    direction TB
    B7["2025 · Block Diffusion 与 BD3-LM<br/>块间自回归分解加块内离散扩散 · ICLR 2025 Oral"]:::paper
    M1(["2025 · 里程碑：块扩散成为连接自回归与扩散的可调接口<br/>变长生成、跨块 KV cache 与块内并行同时成立"]):::milestone
  end
  subgraph SG3["阶段三 · 规模化验证与块结构工程化（2025）"]
    direction TB
    B8["2025 · LLaDA<br/>从零训练 8B 掩码扩散 LLM · NeurIPS 2025"]:::paper
    B9["2025 · Dream 7B<br/>自回归初始化的开源扩散 LLM · CART 噪声重调度"]:::model
    B10["2025 · Mercury<br/>首个商业级扩散 LLM · H100 达 1109 token/s"]:::model
    B11["2025 · Seed Diffusion Preview<br/>块级并行扩散采样加 KV cache · 2146 token/s"]:::model
    B12["2025 · Fast-dLLM<br/>训练无关分块近似 KV cache 与置信度并行解码"]:::paper
    B13["2025 · Fast-dLLM v2<br/>约 10 亿 token 把自回归模型转为块扩散"]:::paper
    B14["2025 · SDAR<br/>自回归到块扩散的协同转换 · 开源至 30B MoE"]:::paper
  end
  subgraph SG4["阶段四 · 百亿级转换与本地部署（2025 年末至 2026 年）"]
    direction TB
    B15["2025 · LLaDA2.0<br/>16B 与 100B MoE 块扩散 · 三阶段块级 WSD 转换"]:::model
    B16["2026 · LLaDA2.1<br/>M2T 联合 T2T 编辑 · 面向扩散 LLM 的大规模强化学习"]:::model
    B17["2026 · DiffusionGemma<br/>26B MoE 块扩散 · Apache 2.0 开源与本地硬件"]:::model
    B18["2026 · DiffusionGemma 技术报告<br/>两阶段训练与采样器蒸馏 · 块扩散规模化工程配方"]:::report
    B19["2026 · Mercury 3<br/>扩散 LLM 连续迭代 · 1M 上下文与 1068 token/s"]:::model
  end
  subgraph SG5["阶段五 · 代价暴露与理论重估（2026 下半年）"]
    direction TB
    B20["2026 · Block Boundary Curse 与 FoldBlock<br/>揭示跨块反转诅咒 · 微调把逆向召回恢复到约六成"]:::paper
    B21["2026 · 16 倍预训练计算差距重估<br/>精确似然与块扩散使差距降至 3 至 7.8 倍"]:::paper
    B22["2026 · Beyond Fixed Canvases 综述<br/>动态长度方法四类干预点 · 指出跨块因果依赖代价"]:::report
    M2(["2026 · 里程碑：块扩散成为规模化部署的主结构<br/>竞争转为转换成本与跨块能力的修补"]):::milestone
  end
  B1 -->|"掩码迭代精炼移植到图像 token"| B3
  B2 -->|"离散扩散统一掩码生成联系"| B3
  B2 -->|"离散扩散目标简化"| B5
  B5 -->|"简化目标路线延续"| B6
  B3 -->|"启发式目标转为有原则似然"| B8
  B6 -->|"掩码扩散目标规模化"| B8
  B2 -->|"离散扩散框架延续"| B7
  B6 -->|"掩码特例 NELBO 复用"| B7
  B4 -->|"半自回归分块的离散化"| B7
  B4 -->|"半自回归先导合流"| M1
  B7 --> M1
  B7 -->|"资深作者参与创办 Inception Labs"| B10
  B5 -->|"共同作者参与创办 Inception Labs"| B10
  B7 -->|"跨块 KV 复用走向近似缓存"| B12
  B7 -->|"块扩散机制写回训练"| B13
  B7 -->|"块级并行采样加 KV cache"| B11
  B7 -->|"块间自回归与块内扩散结构"| B14
  B8 -->|"在 LLaDA 与 Dream 上验证加速"| B12
  B8 -->|"自回归骨干优于掩码扩散的对照"| B14
  B9 -->|"作为加速评测基座"| B12
  B9 -->|"相对 Dream 训练量降约 500 倍"| B13
  B12 -->|"缓存从 DualCache 到两级层次化"| B13
  B11 -->|"块结构与缓存路线合流"| B13
  B8 -->|"LLaDA 系列扩展至 100B"| B15
  B14 -->|"自回归转换路线汇聚"| B15
  B13 -->|"自回归转扩散规模化落地"| B17
  B15 -->|"加入 T2T 编辑与联合阈值解码"| B16
  B10 -->|"商业扩散 LLM 连续迭代"| B19
  B17 -->|"7 月底公开两阶段训练配方"| B18
  B15 -->|"跨块因果结构的代价暴露"| B20
  B15 -->|"块扩散训练纳入缩放律重估"| B21
  B21 -->|"从零训练重新具备可行性"| M2
  B20 -->|"块边界诅咒被缓解但未消除"| M2
  B22 -->|"结构性代价受到系统审视"| M2
  B17 -->|"开源权重与本地硬件落地"| M2
  B19 -->|"商业产品推至百万上下文"| M2
  classDef paper fill:#e0e7ff,stroke:#1a56db,color:#1e293b
  classDef model fill:#d1fae5,stroke:#059669,color:#1e293b
  classDef report fill:#fef3c7,stroke:#d97706,color:#1e293b
  classDef milestone fill:#fce7f3,stroke:#db2777,color:#1e293b
```

```mermaid
timeline
  title 关键里程碑时间线
  2015 : 扩散概率模型 : 非平衡热力学成为扩散理论源头
  2019 : Mask-Predict : 掩码迭代精炼开启掩码生成范式
  2021 : D3PM : 离散状态空间扩散连接掩码与自回归
  2022 : MaskGIT : 图像掩码精炼相对自回归最高加速 64 倍
  2022 : SSD-LM : 半自回归分块扩散支持可变长度
  2024 : SEDD : 得分熵离散扩散获 ICML 最佳论文
  2024 : MDLM 与 MD4 : 简化掩码目标缩小似然差距
  2025 : LLaDA : 从零训练 8B 掩码扩散模型成立
  2025 : BD3-LM : 块扩散范式确立并入选 ICLR Oral
  2025 : Mercury : 首个商业级扩散 LLM 落地
  2025 : Seed Diffusion Preview : 块级并行采样达到 2146 token/s
  2025 : LLaDA2.0 : 块扩散规模推至 100B MoE
  2026 : DiffusionGemma : 开源权重与本地硬件落地
  2026 : Block Boundary Curse : 揭示跨块反转诅咒并提出 FoldBlock
```

## 一、概念界定：块扩散在生成范式谱系中的位置

### 1.1 定义与数学形式

块扩散把长度为 \(N\) 的序列 \(\mathbf{x}\) 划分为 \(B\) 个长度为 \(L'\) 的块（\(B = N / L'\)），块之间按自回归方式分解似然：

\[
\log p_{\theta}(\mathbf{x}) = \sum_{b=1}^{B} \log p_{\theta}(\mathbf{x}^{b} \mid \mathbf{x}^{<b})
\]

其中每个块条件 \(p_{\theta}(\mathbf{x}^{b} \mid \mathbf{x}^{<b})\) 由离散去噪扩散过程建模：训练时对块内 token 施加掩码等噪声，模型在给定前文块的条件下并行还原干净块。[cite:1](#cite-1)

相应的变分上界按块相加，得到块扩散的负证据下界：

\[
-\log p_{\theta}(\mathbf{x}) \le \mathcal{L}_{\mathrm{BD}}(\mathbf{x};\theta) := \sum_{b=1}^{B} \mathcal{L}(\mathbf{x}^{b}, \mathbf{x}^{<b};\theta)
\]

论文用同一个神经网络参数化所有块条件分布，并通过块因果注意力掩码实现：块内 token 相互可见（双向），块间只能看见之前的块（因果）。[cite:1](#cite-1) 后续研究将这种注意力结构概括为“块内双向、块间自回归”。[cite:33](#cite-33)

块大小承担插值变量的角色。\(L'=1\) 时每个块只有一个 token，块扩散在形式上退化为自回归模型；\(L'=N\) 时只有单个块，退化为全序列离散扩散；两者之间即为半自回归扩散。BD3-LM 论文特别指出，即使块大小为 1、两种模型在期望意义上等价，扩散目标仍因梯度方差过高而劣于自回归，这一发现直接催生了其低方差噪声调度。[cite:1](#cite-1)

### 1.2 与相邻概念的区分

| 范式 | 生成单位 | 块内 / 序列内依赖 | 块间 / 序列间依赖 | 推理特性 | 代表工作 |
|---|---|---|---|---|---|
| 自回归（AR） | 单 token | 无并行 | 严格从左到右 | 天然支持 KV cache，长度灵活 | LLaMA、Qwen 等主流 LLM |
| 全序列离散扩散（MDM） | 整段序列 | 全双向迭代去噪 | 无显式块因果 | 固定或预分配画布，难用 KV cache，可并行 | LLaDA、Dream、Mercury、Gemini Diffusion [cite:5](#cite-5)[cite:8](#cite-8)[cite:10](#cite-10)[cite:14](#cite-14) |
| 块扩散（BDLM / BD3-LM） | 长度 \(L'\) 的块 | 块内双向并行去噪 | 块间自回归 | 跨块 KV cache、可变长度、块内并行 | BD3-LM、SDAR、Fast-dLLM v2、LLaDA2.0、DiffusionGemma [cite:1](#cite-1)[cite:20](#cite-20)[cite:19](#cite-19)[cite:6](#cite-6)[cite:23](#cite-23) |
| 连续 / 单纯形半自回归扩散 | 块 | 块内连续高斯或单纯形扩散 | 块间自回归 | 可做分类器引导，但无离散似然 | SSD-LM、AR-Diffusion [cite:44](#cite-44)[cite:45](#cite-45) |
| 块级并行解码（非扩散） | 块 | 多个预测头并行起草 | 严格因果，需验证 | 需要额外验证或投机采样 | Blockwise Parallel Decoding、投机解码 [cite:43](#cite-43) |

需要强调，块扩散与“块级并行解码”名似而实异：前者在块内用扩散式多步去噪生成相互依赖的 token，后者用额外预测头一次猜多个 token 再交给因果模型验证。[cite:1](#cite-1)[cite:43](#cite-43)

### 1.3 块扩散试图同时满足的三项诉求

BD3-LM 论文把离散扩散语言模型的结构性局限归结为三点：只能生成固定长度、双向注意力导致无法使用 KV cache、困惑度落后于自回归模型。[cite:1](#cite-1) 块扩散分别以“按块自回归分解”解决变长生成，以“已完成块作为前缀缓存”支持 KV cache，以“块内多步去噪 + 低方差训练”缓解似然质量差距。此后两年出现的几乎所有块扩散改进，都可以映射到这三项诉求的某一项上。

## 二、前史（2015–2024）：三条源流的汇聚

### 2.1 离散扩散理论主线

扩散模型用于离散数据的理论源头可追溯到 Sohl-Dickstein 等人 2015 年的非平衡热力学工作与 Ho 等人 2020 年的 DDPM，二者均被 BD3-LM 作为方法背景引用。[cite:1](#cite-1) 真正把扩散引入离散状态空间的是 2021 年的 D3PM：它通过设计转移矩阵（包括吸收态、均匀转移、嵌入空间近邻等）统一了扩散与自回归、掩码生成模型之间的联系，并在字符级文本与 LM1B 上验证了有效性。[cite:40](#cite:40)

2023–2024 年，离散扩散进入“训练目标简化”阶段。SEDD 以得分熵目标估计数据分布比值，获 ICML 2024 最佳论文；MDLM 提出 Rao-Blackwell 化的简化目标——本质上是经典掩码语言模型损失的混合——并配套支持半自回归变长生成的采样器；MD4 给出更一般化的掩码扩散框架，在多个数据集上超过 SEDD 与 GPT-2。[cite:4](#cite:4)[cite:47](#cite-47)[cite:48](#cite-48) 这些工作把纯扩散语言模型的困惑度推进到“接近自回归 15–25% 以内”的水平，但仍未解决固定长度画布与缺少 KV cache 的部署问题。[cite:47](#cite-47)[cite:1](#cite-1)

值得注意的是，MDLM 其实已经采用“半自回归”采样来生成任意长度文本，只是模型本身仍以全序列掩码扩散训练。[cite:47](#cite-47) 这为后来块扩散把半自回归从“采样技巧”上升为“训练目标”埋下伏笔。

### 2.2 掩码生成与迭代精炼主线

另一条源流来自非自回归机器翻译与图像生成。Mask-Predict（2019）用条件掩码语言模型训练模型预测目标序列的任意子集，推理时反复掩掉最不确定的词并重预测，在平行解码翻译上平均提升超过 4 BLEU，被视为“掩码生成”范式的开创性工作。[cite:42](#cite-42) MaskGIT（CVPR 2022）把同一思想移植到图像离散 token：双向 Transformer 同时预测所有 token，再迭代精炼，相对自回归解码最高加速 64 倍。[cite:41](#cite:41)

LLaDA 论文在回顾这一脉络时给出一个关键评述：MaskGIT 采用启发式训练目标，相对严格的最大似然目标缺少 \(\frac{1}{t}\) 权重项，因而缺乏与似然建模的理论联系；LLaDA 正是为了把离散扩散做成“有原则的生成模型”而从零训练大规模掩码扩散模型。[cite:5](#cite:5) 此外，2021–2022 年还出现了连续嵌入空间的文本扩散路线（如 Diffusion-LM 一类工作），与离散掩码路线并行发展；相关综述把它们归为文本扩散早期适配的两条分支。[cite:49](#cite:49)

### 2.3 块级并行与半自回归主线

块结构在语言模型中的应用早于扩散语言模型。Stern 等人 2018 年的 Blockwise Parallel Decoding 在自回归模型上增加多个预测头，一次生成 k 个 token 并以最少的 m/k 步完成与贪心解码一致的结果，是后来投机解码的先声。[cite:43](#cite-43) 但它保持严格的因果依赖，块内 token 并非联合去噪。

把“块”与“扩散”结合的第一批尝试出现在连续空间。SSD-LM（2022 年预印本，NAACL 2023）是半自回归的：按块迭代生成文本，在自然词表单纯形上做扩散，从而支持可变输出长度、局部双向上下文以及即插即用的分类器引导。[cite:44](#cite-44) AR-Diffusion（NeurIPS 2023）引入多级扩散，让不同位置的 token 具有不同的去噪步数，靠左 token 更早生成，从而在保持半自回归的同时建立从左到右的依赖；论文报告在可比结果下比既有扩散语言模型快 100–600 倍。[cite:45](#cite-45) PARD（NeurIPS 2024）则把块级“自回归外壳 + 共享离散扩散块条件”的结构用于图生成，并用类似 GPT 的因果机制并行训练所有块。[cite:46](#cite-46)

BD3-LM 论文对这些先导工作给出了明确定位：相对 SSD-LM 一类高斯扩散半自回归模型，离散块扩散具备可处理的似然估计，并以约一个数量级的更少生成步数取得更好的生成困惑度；相对 PARD，BD3-LM 在加噪块内部执行注意力，而不是注入新的空块。[cite:1](#cite-1)

### 2.4 BD3-LM 诞生前的悬而未决问题

到 2024 年底，三条源流各自成熟但尚未合流：离散扩散有了可信的训练目标，掩码生成证明了并行迭代的可行性，半自回归结构展示了块级生成的工程优势。然而主流的离散扩散语言模型仍是“全序列扩散 + 固定画布”，在对话与通用文本生成场景中面对三个直接障碍——无法按需生成长度、无法复用 KV cache、似然质量偏低。[cite:1](#cite-1) BD3-LM 正是针对这三个问题提出。

## 三、范式确立：BD3-LM（2025 年 3 月）

### 3.1 核心思想与模型设计

BD3-LM 把“块”同时写进概率模型与注意力掩码：概率上对块做自回归分解、对块内条件做离散扩散；实现上用一个共享网络输出每个块条件的去噪分布，块间因果、块内双向。[cite:1](#cite-1) 这一设计带来两个直接后果。第一，模型可以逐块生成任意数量块，因而输出长度不受训练上下文限制，论文实验中生成了超过训练上下文长度的序列。[cite:1](#cite-1) 第二，已生成块无需在后续块的去噪中反复计算，可以放入 KV cache，这是全序列双向扩散做不到的。[cite:1](#cite-1)

论文同时讨论了与 D3PM、MDLM 的关系，并给出掩码特例（Masked BD3-LMs）的 NELBO 简化形式，使块扩散目标可以复用掩码扩散的损失推导。[cite:1](#cite-1)

### 3.2 三项关键贡献

其一是块扩散的高效训练算法。直接对一个含 \(B\) 个块条件的 NELBO 求梯度，无法用标准单次前向传播完成；论文提出向量化训练算法，在同一批次中并行计算所有块的扩散损失，使训练速度维持在常规扩散训练的两倍以内。[cite:1](#cite-1)[cite:2](#cite-2)

其二是梯度方差分析与低方差噪声调度。论文推导了梯度方差的估计量，证明高方差是块大小为 1 时扩散仍落后于自回归的主要原因，并提出截断式、数据驱动的噪声调度，避免极端掩码率，从而缩小困惑度差距。[cite:1](#cite-1)[cite:2](#cite-2)

其三是注意力与核函数实现。模型使用定制的块因果注意力掩码，并借助 FlexAttention 内核高效实现，保证块内双向与块间因果的稀疏结构可以落到实际训练吞吐上。[cite:1](#cite-1)

### 3.3 实验结果与影响

在语言建模似然评测上，BD3-LM 在 LM1B 上相对 MDLM 取得最高约 13% 的困惑度改进，在 OpenWebText 上趋势一致；零样本评测中，它在 Pubmed 上超过自回归模型，并在 WikiText、LM1B、AG News 上取得扩散模型中的最佳困惑度。[cite:1](#cite-1) 在生成质量与长度灵活性上，论文展示了超出训练上下文的任意长度生成；相对连续空间半自回归扩散，它以可处理似然和更少步数取得更好的生成困惑度。[cite:1](#cite-1)

该论文入选 ICLR 2025 Oral，并在 2025 年 3 月被中文科技媒体以“自回归 + 扩散完美结合”“可能引发 LLM 架构变革”为题报道，成为块扩散进入主流的标志。[cite:2](#cite-2)[cite:4](#cite-4)[cite:3](#cite-3) 此后，“BDLM（Block Diffusion Language Model）”成为后续论文的通用称谓，例如 LLaDA2.0 在相关工作中直接把 BD3-LM 列为该范式的代表。[cite:6](#cite-6)

### 3.4 论文自述的局限

BD3-LM 论文列出的局限包括：训练成本高于普通扩散训练（向量化算法与预训练阶段的标准扩散损失可缓解）；块按顺序生成，当块较小时仍会面对与自回归类似的推理速度和控制约束；最优块大小依赖任务，较大块更利于控制性；此外还有生成模型共有的幻觉、版权与有害输出风险。[cite:2](#cite-2) 这些局限在 2025–2026 年的后续研究中几乎逐一被重新讨论。

## 四、2025：扩散 LLM 的规模化验证与“块结构”的工程化

### 4.1 从零训练路线：LLaDA、Dream 7B、TESS 2

LLaDA 是 2025 年 2 月公开的从零训练掩码扩散语言模型，包含 1B 与 8B 两个规模：8B 模型在 2.3 万亿 token 上预训练，消耗约 13 万 H800 GPU 小时，采用非因果 Transformer 作为掩码预测器，仅对掩码位置计算交叉熵；在通用、数学、代码等基准上与同规模自回归基线相当，SFT 后展现出多轮对话等指令遵循能力。[cite:5](#cite:5) 论文还指出，LLaDA 在预训练或 SFT 后无需任何修改即可直接支持自回归采样与块扩散采样，只是默认的全序列扩散采样效果最好。[cite:5](#cite:5) 该工作发表于 NeurIPS 2025；其后续 LLaDA-MoE 首次把混合专家架构引入从零训练的掩码扩散模型，并在效率与能力上超过稠密版本。[cite:5](#cite-5)[cite:6](#cite-6)

Dream 7B 于 2025 年 4 月 2 日发布（技术报告 8 月公开于 arXiv），由香港大学与华为诺亚方舟实验室联合完成。它基于 Qwen2.5-7B 初始化，保留自回归模型“移位预测”的表示习惯，并提出上下文自适应的 token 级噪声重调度（CART），在 5800 亿 token 上预训练、180 万条指令对做 SFT；论文报告其在通用、数学与代码任务上超过既有扩散语言模型，并展示任意顺序生成、填充与可调质量-速度权衡。[cite:8](#cite-8)

TESS 2 则走“适配既有自回归模型”的路线：以 Mistral-7B 为基座，通过继续预训练把交叉熵损失重构为扩散损失，再做指令微调与推理时奖励引导；研究强调适配训练本身与基座模型选择对指令遵循扩散模型至关重要。[cite:9](#cite-9)

### 4.2 商业与工业发布：Mercury、Gemini Diffusion、Seed Diffusion

Inception Labs 于 2025 年 2 月 26 日发布 Mercury，自称首个商业级扩散大语言模型，提供 Mercury Coder Mini 与 Small 两个代码模型，在 H100 上分别达到 1109 与 737 token/s，官方称相对速度优化前沿模型最高快 10 倍，并以 API 与本地部署方式向企业提供。[cite:10](#cite-10)[cite:11](#cite-11)[cite:12](#cite-12) 2025 年 6 月的论文给出第三方评测数据：Mercury Coder Mini/Small 在 H100 上的吞吐分别为 1109 与 737 token/s。[cite:11](#cite-11) 同年 11 月，Inception 对 Mercury 聊天模型做刷新，上下文扩展到 128K。[cite:29](#cite-29)

Inception 与学术界的联系值得注意：公司由 Stefano Ermon、Aditya Grover、Volodymyr Kuleshov 联合创办，其中 Kuleshov 是 BD3-LM 的资深作者，Ermon 是 SEDD 的共同作者。[cite:13](#cite-13)[cite:1](#cite-1)[cite:4](#cite-4) 这使“离散扩散理论—块扩散范式—商业扩散 LLM”形成了一条直接的人才与技术传承链。

Google DeepMind 于 2025 年 5 月 20 日的 I/O 大会上发布 Gemini Diffusion 研究模型：它从噪声出发对整块文本反复去噪，官方定位为限量候补的研究演示；媒体报道其采样速度约 1479 token/s。[cite:14](#cite:14)[cite:15](#cite-15)[cite:50](#cite:50)

字节跳动 Seed 团队于 2025 年 7 月 31 日发布、8 月 4 日公开论文的 Seed Diffusion Preview 把块结构与系统优化推到极致：在 H20 GPU 上达到 2146 token/s，较同规模自回归模型快约 5.4 倍；技术报告明确采用“块级并行扩散采样 + 块间因果顺序 + 已生成块 KV cache”的半自回归推理，并刻意不做块特定训练以保留推理时任意分块的灵活性。训练上使用两阶段扩散训练、约束顺序学习与面向高效并行解码的同策略学习。[cite:16](#cite:16)[cite:17](#cite-17)

### 4.3 推理加速与块扩散的合流：Fast-dLLM 系列

Fast-dLLM（2025 年 5 月，NVIDIA 与香港大学、MIT 等合作）是训练无关的推理加速方案：针对双向扩散模型提出分块近似 KV cache（含前缀与后缀缓存的 DualCache），并以置信度阈值筛选可并行解码的 token，缓解条件独立假设对 token 依赖的破坏。在 LLaDA 与 Dream 上，它报告了 13.3 倍推理加速、最高 27.6 倍端到端吞吐提升（长生成场景），精度损失很小。[cite:18](#cite-18) 这项工作虽不修改训练目标，却把“分块 + 缓存 + 并行阈值”变成了扩散 LLM 推理的事实标准组件。

Fast-dLLM v2（2025 年 9 月 30 日）则把分块写回训练：它通过块扩散机制与互补注意力掩码，把预训练自回归模型适配为块扩散语言模型，仅需约 10 亿 token 的微调，相对 Dream 的 5800 亿 token 训练量减少约 500 倍，同时保留原模型性能；推理时配合块级缓存与子块缓存的两级层次化缓存，相对标准自回归解码最高提速 2.5 倍，精度持平或更高。[cite:19](#cite-19) 这标志着“块扩散”从一种新的建模范式，转变为改造既有自回归模型、释放并行解码能力的工程手段。

### 4.4 从零训练到自回归转换的拐点：SDAR 与 NBDiff

2025 年下半年，一条明确的共识浮出水面：自回归预训练比掩码扩散训练更具计算效率，因此把强自回归模型转换为块扩散模型比从零训练更划算。SDAR（2025 年 10 月）把这一思路系统化：先通过计算量对齐的对照实验说明自回归骨干优于掩码扩散目标，再提出轻量级“扩散-自回归协同”转换方法，把自回归模型变为块间自回归、块内离散扩散的模型；开源了 1.7B、4B、8B 稠密模型与 30B MoE（A3B）模型，论文称 30B MoE 在 GPQA、ChemBench 等科学推理基准上超过其自回归对应版本，并在多数投票、pass@k 等测试时扩展方法下继续受益。[cite:20](#cite-20)

NBDiff（2025 年 12 月）进一步把“自回归到扩散语言模型的适配”重新表述为块扩散范式内的迁移：从块大小 1 出发，保留前缀的上下文因果注意力路径、维持自回归引导，并逐步增大生成块大小，使过渡更平滑；由此得到的 NBDiff-7B 声称继承长上下文建模与推理能力，并在 7B 级扩散语言模型中达到当时最佳水平。[cite:21](#cite-21)

| 时间（2025） | 里程碑 | 机构 | 核心贡献 | 来源 |
|---|---|---|---|---|
| 2 月 | LLaDA | 中国人民大学等 | 从零训练的 8B 掩码扩散模型，性能对标 LLaMA3 8B；兼容块扩散采样 | [cite:5](#cite-5)[cite:6](#cite-6) |
| 2 月 | TESS 2 | 多机构合作 | 以 Mistral-7B 适配扩散语言模型，强调适配训练与奖励引导 | [cite:9](#cite-9) |
| 2 月 26 日 | Mercury / Mercury Coder | Inception Labs | 首个商业级扩散 LLM，1109 token/s | [cite:10](#cite-10)[cite:11](#cite-11)[cite:12](#cite-12) |
| 3 月 | BD3-LM | Cornell Tech 等 | 块扩散范式确立，ICLR 2025 Oral | [cite:1](#cite-1)[cite:2](#cite-2)[cite:4](#cite-4) |
| 4 月 2 日 | Dream 7B | 香港大学、华为诺亚方舟 | 基于 Qwen2.5-7B 初始化的开源扩散 LLM，CART 噪声重调度 | [cite:8](#cite-8) |
| 5 月 | Gemini Diffusion | Google DeepMind | 研究型文本扩散模型，约 1479 token/s | [cite:14](#cite-14)[cite:15](#cite-15)[cite:50](#cite:50) |
| 5 月 | Fast-dLLM | NVIDIA、香港大学、MIT 等 | 训练无关的块近似 KV cache 与置信度并行解码，最高 27.6 倍端到端加速 | [cite:18](#cite-18) |
| 7–8 月 | Seed Diffusion Preview | 字节跳动 Seed | 2146 token/s，块级并行扩散采样与 KV cache | [cite:16](#cite:16)[cite:17](#cite:17) |
| 9 月 30 日 | Fast-dLLM v2 | NVIDIA 等 | 约 10 亿 token 把自回归模型转为块扩散模型，相对自回归最高 2.5 倍加速 | [cite:19](#cite-19) |
| 10 月 | SDAR | 上海人工智能实验室等 | 自回归到块扩散的轻量转换，开源至 30B MoE | [cite:20](#cite:20) |
| 12 月 7 日 | NBDiff | 北京大学等 | 以块大小 1 为起点的块扩散适配路径，NBDiff-7B | [cite:21](#cite-21) |
| 12 月 10 日 | LLaDA2.0 | 蚂蚁集团等 | 16B/100B MoE 块扩散模型，三阶段块级 WSD 转换 | [cite:6](#cite-6) |

## 五、2025 年末至 2026 年：块扩散成为规模化部署的主结构

### 5.1 百亿级块扩散：LLaDA2.0 与 LLaDA2.1

LLaDA2.0（2025 年 12 月 10 日）把块扩散推到 100B 总参数：通过系统性转换预训练自回归模型得到 LLaDA2.0-mini（16B）与 LLaDA2.0-flash（100B）两个 MoE 指令模型，并提出三阶段块级 Warmup-Stable-Decay 训练方案——预热阶段逐步增大块扩散的块大小，稳定阶段进行大规模全序列扩散训练，衰减阶段再回到紧凑块大小的块扩散。[cite:6](#cite-6) 论文自述，此前块扩散模型规模多在 8B 以下或 7–30B，且全注意力扩散语言模型无法直接使用 KV cache；LLaDA2.0 同时引入文档级注意力掩码防止跨文档虚假依赖、Top-k 检查点合并、互补掩码 SFT、适配扩散重构损失的 DPO，以及面向并行解码的置信度预测辅助损失，并开源两个模型。[cite:6](#cite-6)

LLaDA2.1（2026 年 2 月 9 日）转向解码机制：在传统“掩码到 token（M2T）”之外加入“token 到 token（T2T）”编辑，两者构成可配置的联合阈值解码，从而分化出激进并行、依赖后续编辑修正的 Speedy 模式与保守换取质量的 Quality 模式；同时实现面向扩散语言模型的大规模强化学习框架。其 16B/100B 模型在 33 个基准上评测，100B 模型在 HumanEval+、BigCodeBench、LiveCodeBench 上分别达到 892、801、663 token/s。[cite:7](#cite:7)

### 5.2 开源权重与本地硬件：DiffusionGemma

Google 于 2026 年 6 月 10 日发布 DiffusionGemma，7 月 31 日公开技术报告。该模型以 Gemma 4 MoE 微调而来（总参数约 26B，激活约 3.8B，技术报告记总参数 25.2B），每次前向并行精炼 256 个 token 的整块文本；训练分两阶段，先以监督微调教会双向去噪，再结合强化学习与采样器蒸馏同时提升生成质量与推理效率，总训练 token 预算不足原自回归模型的 10%。[cite:22](#cite:22)[cite:23](#cite:23) 官方报告在评测集上平均每次前向生成约 20 个 token，单卡 H100 约 1500 输出 token/s，并保持思考模式、多模态输入与长上下文能力；以 Apache 2.0 许可开源，同时提示其质量低于 Gemma 4，速度优势主要出现在本地、低并发的单请求场景，高并发云端服务收益递减。[cite:22](#cite:22)[cite:23](#cite:23) 报告还指出模型在扩散微调后仍保留自回归生成能力、仅有轻微性能退化，为扩散-自回归混合解码留出空间。[cite:23](#cite:23)

### 5.3 商业扩散 LLM 的连续迭代：Mercury 2、2.5 与 3

Inception 在 2026 年进入快速迭代期。Mercury 2 被官方与第三方平台描述为“首个推理型扩散 LLM”，在标准 GPU 上超过 1000 token/s，较速度优化自回归模型快 5–10 倍；其发布日期在不同来源存在分歧，厂商发布信息记为 2026 年 2 月 24 日，OpenRouter 标注上线日为 3 月 4 日。[cite:24](#cite:24)[cite:51](#cite-51)[cite:25](#cite:25)

Mercury 2.5 于 2026 年 9 月 8 日发布：第三方摘要给出的数据为 1107 token/s、上下文窗口扩展到 260K，发布时输入价格低至每百万 token 0.04 美元。[cite:26](#cite:26)[cite:27](#cite:27) Mercury 3 于 2026 年 10 月 19 日发布：厂商称其为“迄今最强的扩散 LLM”，参数规模比 Mercury 1 大 40 倍以上，上下文扩展到 100 万 token，速度 1068 token/s，并声称在多项基准上超过 GPT-6 Luna 与 Claude Haiku 5.5、同时快 4–8 倍。上述对比均为厂商自述，尚待独立评测验证。[cite:28](#cite-28)

### 5.4 围绕“块”的推理与采样优化

2026 年的论文大量集中于块扩散的推理侧，形成六类互补技术。

| 技术方向 | 代表工作（时间） | 核心做法 | 报告效果 / 结论 | 来源 |
|---|---|---|---|---|
| 全局细化修复块退化 | Diffusion in Diffusion（2026-01） | 小块快速起草，再用大感受野的全局双向扩散精炼，配合快照置信度重掩码与混合尺度训练 | OpenWebText 生成困惑度 25.7 降至 21.9，仅用基线 26% 微调预算；提出块扩散的“短视”与不可逆问题 | [cite:36](#cite-36) |
| 测试时计算分配 | BACD + TCCF（2026-02） | 按置信度自适应解码；思维阶段用大块探索、反思阶段用小块精修；渐进块大小扩展 | TDAR-8B 相对 TraDo-8B 提速 2.38 倍、平均精度提升 3.4% | [cite:37](#cite-37) |
| 训练-推理配置一致性 | Adaptive Block Diffusion（2026-06） | 在“前缀-窗口”配置分布上优化去噪风险，一个模型覆盖多种块配置 | 消除离格崩溃，恢复块大小与困惑度的单调关系，匹配固定块专家 | [cite:35](#cite-35) |
| 多块大小混合建模 | BlockGen（2026-06） | 块大小混合密度；AR 引导的预测-校正采样（ARPC） | 似然在自回归与纯扩散间更细粒度插值；块大小 16 时掩码扩散在 GSM8K 略优；掩码与均匀扩散的排序随 NFE 变化 | [cite:32](#cite-32) |
| 跨块并发去噪 | One Block Ahead（2026-10） | 训练无关；在去噪当前块时并行推进下一块，并同步提升采样器状态 | DiffusionGemma 每次前向 token 数 15.64 升至 22.25（+42.3%），单请求去噪吞吐 +16.3%，有小幅精度回退 | [cite:31](#cite-31) |
| 块重叠并行 | B3（2026-11） | 训练无关、无超参；一次前向并行精炼相邻两块，在线自校准开启时机 | 在 DiffusionGemma 26B 与 LLaDA 2.1 mini/flash 等 10 个数据集上质量持平，提速 11.5–14.5% | [cite:30](#cite-30) |

这些工作共同指向一个判断：块扩散的默认推理路径（串行逐块、块内多步去噪）存在“木桶效应”，吞吐受最慢 token 和最慢块限制；2026 年的系统研究通过跨块流水线、块大小自适应与全局修订，把优化对象从“块内并行”扩展到“块间并行”。

### 5.5 理论再评估：16 倍训练计算差距被压缩

扩散语言模型长期背负“训练效率远低于自回归”的印象，常被引用的数字是约 16 倍训练计算量才能追平自回归似然。2026 年 10 月的《Revisiting the 16x Pretraining Compute Gap between Diffusion and Autoregressive Language Models》指出，该数字基于较旧的评测协议（用证据下界打分、训练全序列解码器模型），与当前实践脱节。作者改用模型自身解码顺序下的精确似然、块扩散训练、编码器-解码器架构，并对实际使用的块大小做扫描，在 10 个模型变体、约 1700 个模型上重新拟合缩放律：精确似然将计算倍数降至 12.8 倍，块扩散训练加编码器-解码器进一步降至块大小 32 时的 7.8 倍、块大小 8 时的 4.6 倍、块大小 4 时的 3.0 倍。[cite:34](#cite:34) 该结果对块扩散的意义在于：块结构不仅改善推理，也实质性降低了扩散范式的预训练成本，使其“从零训练”重新具备可行性。

### 5.6 结构性代价的暴露：块边界诅咒与全局连贯性

块扩散用“块间自回归”换取 KV cache 与效率，这一取舍在 2026 年下半年开始被系统审视。Diffusion in Diffusion 指出，块结构引入的自回归先验会让模型在宏观层面丧失全局双向语境能力，并产生短视错误累积与不可逆性问题。[cite:36](#cite-36)

Block Boundary Curse（2026 年 12 月）给出了更尖锐的证据：块扩散用“块内双向、块间自回归”的固定块替代全序列双向注意力后，当事实跨越两个块时，反转诅咒（reversal curse）重新出现。对三个块扩散模型微调后，同一事实的逆向召回准确率从块内的 68–82% 跌至跨块的最多 0.8%；原因在于块因果训练中不存在“由后文预测前块”的损失，而简单的重排序修复又会让模型从可见片段补出部分掩码目标。作者提出 FoldBlock 微调方法：在保持原生块因果掩码、解码器与前缀 KV cache 不变的前提下，混合原始文档与单流反向视图进行训练，在六个基准上把整体逆向召回从 0.8–5.3% 提升到 55.7–63.1%，同时保持正向召回。[cite:33](#cite:33)

《Beyond Fixed Canvases》综述（2026 年 10 月）从长度自适应角度给出同类观察：块扩散通过生成相互依赖的块来处理变长输出，却因此重新引入跨块的因果依赖结构，已有研究报告了它对推理连贯性与长程上下文的代价；该综述把动态长度方法按干预点分为外部长度预测、掩码画布探测、内容去噪期画布干预与训练期原生长度控制四类。[cite:38](#cite-38)

## 六、发展脉络的纵向归纳

### 6.1 块大小：从超参数到可调旋钮

三年演进中，块大小从一个训练超参数变成贯穿训练、推理与测试时计算的核心变量。BD3-LM 已指出块大小在自回归与扩散之间插值，且最优值依赖任务；[cite:1](#cite-1) LLaDA2.0 在转换过程中让块大小随训练阶段“先增后减”；[cite:6](#cite-6) TCCF 在推理时把大块用于探索性思考、小块用于精细修正；[cite:37](#cite-37) BlockGen 在多个块大小上做混合训练，使同一模型在似然上更细粒度地插值两端；[cite:32](#cite-32) Adaptive Block Diffusion 则把块配置视为随机变量，消除训练与推理配置不匹配带来的性能跌落。[cite:35](#cite-35) 这条线索的终点是“块大小自适应”：模型或推理策略按任务、阶段与置信度动态选择块粒度。

### 6.2 三条训练路线的演进

| 路线 | 代表工作 | 主要优势 | 主要代价 / 风险 |
|---|---|---|---|
| 从零训练全序列掩码扩散 | LLaDA、LLaDA-MoE | 目标简洁、全局双向、可扩展；兼容块扩散采样 | 无 KV cache、预训练昂贵、此前期规模受限（约 8B）[cite:5](#cite-5)[cite:6](#cite-6) |
| 从零训练块扩散 | BD3-LM | 部署友好：变长、KV cache、块内并行 | 训练更贵；小块的推理与控制接近自回归；块大小任务相关 [cite:1](#cite-1)[cite:2](#cite-2) |
| 自回归到扩散 / 块扩散转换 | DiffuLLaMA/DiffuGPT、Dream、TESS 2、Fast-dLLM v2、SDAR、NBDiff、LLaDA2.0/2.1、DiffusionGemma | 继承自回归知识，数据与算力效率高（Fast-dLLM v2 约 10 亿 token，DiffusionGemma 不足原预算 10%） | 注意力与目标分布差异、灾难性遗忘与对齐损耗；需噪声重调度、渐进块增长、WSD 等配方缓解 [cite:39](#cite-39)[cite:8](#cite-8)[cite:9](#cite-9)[cite:19](#cite-19)[cite:20](#cite-20)[cite:21](#cite-21)[cite:6](#cite-6)[cite:7](#cite-7)[cite:23](#cite-23) |

几条证据显示转换路线已成为主流：TESS 2 与 Dream 都从既有自回归权重出发；[cite:9](#cite-9)[cite:8](#cite-8) SDAR 在对照实验中认定自回归骨干比掩码扩散目标更具计算效率；[cite:20](#cite-20) LLaDA2.0 明确指出既有块扩散方法规模有限，并以三阶段 WSD 解决直接转换的分布差异；[cite:6](#cite-6) DiffusionGemma 以不足原模型 10% 的 token 预算完成从 Gemma 4 MoE 的扩散化。[cite:23](#cite:23)

### 6.3 推理效率的拼图

块扩散的推理优化在 2025–2026 年拼成了一张相对完整的图：

- **缓存**：BD3-LM 提出跨块 KV 复用；[cite:1](#cite-1) Fast-dLLM 给出分块近似 KV cache 与 DualCache；[cite:18](#cite-18) Fast-dLLM v2 增加块级与子块两级层次化缓存。[cite:19](#cite-19)
- **并行解码**：Fast-dLLM 以置信度阈值替代固定 top-k，缓解条件独立假设造成的依赖破坏；[cite:18](#cite-18) LLaDA2.1 进一步引入 T2T 编辑，在激进并行后做回溯修正，形成速度/质量双模式。[cite:7](#cite-7)
- **块间并行与流水线**：Seed Diffusion 以块间因果顺序组织采样；[cite:16](#cite-16) One Block Ahead 与 B3 则把相邻块放入同一前向或重叠去噪，分别报告 16.3% 吞吐提升与 11.5–14.5% 提速。[cite:31](#cite-31)[cite:30](#cite-30)
- **全局修订与测试时分配**：Diffusion in Diffusion 的“起草-全局细化”与 TCCF 的“粗想-细评”把更多计算分配到关键位置或阶段。[cite:36](#cite-36)[cite:37](#cite-37)

### 6.4 未消失的核心矛盾

块扩散缓解但没有消除自回归与扩散之间的根本张力，只是把矛盾换了形态。似然质量差距被压缩：BD3-LM 相对 MDLM 提升最高约 13%，重标定的缩放律把预训练计算差距压到 3–7.8 倍，但仍存在差距。[cite:1](#cite-1)[cite:34](#cite-34) 速度与质量的矛盾转移到并行解码：同时采样多个 token 会破坏依赖，需要置信度阈值、T2T 编辑或预测-校正采样来补偿。[cite:18](#cite-18)[cite:7](#cite-7)[cite:32](#cite-32) 全局性与效率的矛盾则以跨块因果的形式重现：KV cache 依赖块间因果，而块间因果带来全局连贯性损失与反转诅咒。[cite:36](#cite-36)[cite:33](#cite-33)[cite:38](#cite-38)

## 七、关键问题与开放方向

**块大小的最优性与自适应。** BD3-LM 已说明最优块大小依赖任务；[cite:1](#cite-1) BlockGen、Adaptive Block Diffusion 与 TCCF 分别从混合训练、配置分布鲁棒性与测试时分配三个角度推进，但尚无统一理论回答“给定模型、任务与硬件，块大小应如何设定”。[cite:32](#cite-32)[cite:35](#cite-35)[cite:37](#cite-37)

**跨块因果与全局建模的修补。** FoldBlock 将跨块逆向召回从接近零提升到约 56–63%，但推理期仍使用原生块因果掩码，说明问题只是被缓解而非消除；[cite:33](#cite-33) Diffusion in Diffusion 的全局细化与综述提到的长度自适应方法都在尝试恢复宏观连贯性，代价与收益边界仍待厘清。[cite:36](#cite-36)[cite:38](#cite-38)

**训练效率与缩放律。** 块扩散把扩散与自回归的预训练计算差距压缩至 3–7.8 倍，且更小块更接近自回归成本；[cite:34](#cite-34) 转换路线（WSD、渐进块增长、互补掩码）把数据成本再降一到两个数量级，但灾难性遗忘、注意力分布迁移与后训练对齐仍是工程难点。[cite:6](#cite:6)[cite:21](#cite-21)[cite:23](#cite-23)

**后训练与推理型块扩散。** LLaDA2.0 在相关工作中梳理了面向扩散语言模型的强化学习与偏好优化路线（如面向低似然可计算性的策略梯度变体、轨迹对齐方法等），LLaDA2.1 则报告了面向 dLLM 的大规模强化学习框架并给出联合阈值解码；[cite:6](#cite:6)[cite:7](#cite:7) TESS 2 的奖励引导代表另一种推理时对齐思路。[cite:9](#cite-9) 如何为块扩散设计稳定、可扩展的强化学习与长思维链方法仍是开放问题。

**系统与硬件适配。** DiffusionGemma 的官方说明指出，扩散解码的速度收益在本地低并发场景最大，在高并发云端服务中可能因批处理效率而递减；[cite:22](#cite:22) 块重叠、跨块并行、缓存近似与算子实现仍有较大工程空间。[cite:30](#cite-30)[cite:31](#cite-31)[cite:18](#cite:18)

**证据质量与可复现评测。** 2026 年的厂商数据（如 Mercury 2/2.5/3 的速度倍数与基准对比）多为自述，Gemini Diffusion 仍为实验性研究演示；[cite:28](#cite:28)[cite:14](#cite:14) 块扩散论文使用的评测协议（是否精确似然、块大小、前向次数、硬件与批大小）差异明显，跨工作比较需谨慎。[cite:34](#cite:34)

## 八、时间线总表

| 时间 | 里程碑 | 类型 | 与块扩散脉络的关系 | 来源 |
|---|---|---|---|---|
| 2015 | Sohl-Dickstein 等提出扩散概率模型 | 理论 | 扩散模型理论源头 | [cite:1](#cite-1) |
| 2018 | Blockwise Parallel Decoding | 推理 | 块级并行解码的先声，严格因果、非扩散 | [cite:43](#cite-43) |
| 2019 | Mask-Predict | 方法 | 掩码迭代精炼，掩码生成范式开端 | [cite:42](#cite-42) |
| 2020 | DDPM | 理论 | 连续扩散奠基 | [cite:1](#cite-1) |
| 2021 | D3PM | 方法 | 离散状态空间扩散，吸收态连接掩码模型 | [cite:40](#cite-40) |
| 2022 | MaskGIT | 方法 | 图像离散掩码迭代精炼，最高 64 倍解码加速 | [cite:41](#cite-41) |
| 2022 | SSD-LM | 方法 | 半自回归分块 + 单纯形扩散，可变长度 | [cite:44](#cite-44) |
| 2023 | AR-Diffusion | 方法 | 多级扩散、按位置动态步数，半自回归 | [cite:45](#cite-45) |
| 2024 | SEDD | 方法 | 得分熵离散扩散，ICML 2024 最佳论文 | [cite:4](#cite:4) |
| 2024 | MDLM / MD4 | 方法 | 简化掩码扩散目标，半自回归采样接近自回归似然 | [cite:47](#cite-47)[cite:48](#cite-48) |
| 2024 | PARD | 方法 | 块间自回归 + 块内共享离散扩散（图生成） | [cite:46](#cite-46) |
| 2025-02 | LLaDA | 模型 | 从零训练的 8B 掩码扩散 LLM；兼容块扩散采样 | [cite:5](#cite:5) |
| 2025-02 | TESS 2 | 模型 | 自回归模型适配为扩散语言模型 | [cite:9](#cite-9) |
| 2025-02-26 | Mercury | 产品 | 首个商业级扩散 LLM，1109 token/s | [cite:10](#cite:10)[cite:11](#cite:11)[cite:12](#cite:12) |
| 2025-03 | BD3-LM | 范式 | 正式提出块离散去噪扩散语言模型，ICLR 2025 Oral | [cite:1](#cite-1)[cite:2](#cite-2)[cite:4](#cite-4) |
| 2025-04-02 | Dream 7B | 模型 | 自回归初始化的开源扩散 LLM | [cite:8](#cite:8) |
| 2025-05 | Gemini Diffusion | 产品 | 研究型文本扩散模型 | [cite:14](#cite:14)[cite:15](#cite:15)[cite:50](#cite:50) |
| 2025-05 | Fast-dLLM | 推理 | 块近似 KV cache 与置信度并行解码 | [cite:18](#cite:18) |
| 2025-07/08 | Seed Diffusion Preview | 模型 | 2146 token/s，块级半自回归采样 + KV cache | [cite:16](#cite:16)[cite:17](#cite:17) |
| 2025-09-30 | Fast-dLLM v2 | 模型 / 方法 | 约 10 亿 token 把自回归模型转为块扩散 | [cite:19](#cite:19) |
| 2025-10 | SDAR | 模型 / 方法 | 自回归到块扩散的轻量协同转换，开源至 30B MoE | [cite:20](#cite:20) |
| 2025-12-07 | NBDiff | 模型 / 方法 | 块大小 1 起步的块扩散适配路径 | [cite:21](#cite:21) |
| 2025-12-10 | LLaDA2.0 | 模型 | 16B/100B MoE，三阶段块级 WSD 转换 | [cite:6](#cite:6) |
| 2026-01 | Diffusion in Diffusion | 方法 | 块扩散起草 + 全局扩散细化，修复短视与全局连贯 | [cite:36](#cite:36) |
| 2026-02 | LLaDA2.1 | 模型 | T2T 编辑 + M2T 联合阈值解码，大规模强化学习 | [cite:7](#cite:7) |
| 2026-02 | TCCF / BACD | 方法 | 块扩散的测试时计算分配 | [cite:37](#cite:37) |
| 2026-02/03 | Mercury 2 | 产品 | 首个推理型扩散 LLM，>1000 token/s | [cite:24](#cite:24)[cite:25](#cite:25)[cite:51](#cite-51) |
| 2026-06-01 | BlockGen | 方法 | 块大小混合建模与 AR 引导预测-校正采样 | [cite:32](#cite:32) |
| 2026-06-10 | DiffusionGemma | 模型 / 产品 | 26B MoE，256-token 块并行，Apache 2.0 开源 | [cite:22](#cite:22)[cite:23](#cite:23) |
| 2026-06-28 | Adaptive Block Diffusion | 方法 | 消除块扩散训练-推理配置不匹配 | [cite:35](#cite:35) |
| 2026-07-31 | DiffusionGemma 技术报告 | 论文 | 块扩散规模化的工程配方 | [cite:23](#cite:23) |
| 2026-09-08 | Mercury 2.5 | 产品 | 1107 token/s，260K 上下文 | [cite:26](#cite:26)[cite:27](#cite:27) |
| 2026-10-13 | 16 倍计算差距重估 | 理论 | 块扩散下预训练差距降至 3–7.8 倍 | [cite:34](#cite:34) |
| 2026-10-14 | One Block Ahead | 推理 | 跨块并发去噪，吞吐 +16.3% | [cite:31](#cite:31) |
| 2026-10-19 | Mercury 3 | 产品 | 40 倍于 Mercury 1，1M 上下文，1068 token/s | [cite:28](#cite:28) |
| 2026-10-21 | Beyond Fixed Canvases 综述 | 综述 | 动态长度与块扩散的因果依赖代价 | [cite:38](#cite:38) |
| 2026-11-10 | B3 | 推理 | 重叠块并行去噪，提速 11.5–14.5% | [cite:30](#cite:30) |
| 2026-12-08 | Block Boundary Curse / FoldBlock | 机理 / 方法 | 揭示跨块反转诅咒并提出微调修复 | [cite:33](#cite:33) |

## 九、方法与来源说明

调研通过检索论文预印本、会议论文页、官方博客与模型文档、综述及少量科技媒体完成，检索日期为 2026-12-19。来源优先级为：原始论文与官方技术报告（P0）、顶会与权威综述（P1）、有出处的行业分析（P2）。厂商自述的性能数字（如 Mercury 系列、Gemini Diffusion、DiffusionGemma 相对加速比）在正文中均已标注为官方或媒体口径；Mercury 2 的发布日期存在来源冲突，正文同时列出两种说法。2026 年部分工作为预印本，尚未见同行评议信息。报告不含任何模拟或推断数据，未检索到公开细节的条目（如 Mercury 系列的具体块大小与训练目标）未做推测。

## 十、来源（Sources）

<a id="cite-1"></a>[cite:1] Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models (arXiv:2503.09573v3) — https://arxiv.org/abs/2503.09573v3

<a id="cite-2"></a>[cite:2] BLOCK DIFFUSION: INTERPOLATING BETWEEN AUTOREGRESSIVE AND DIFFUSION LANGUAGE MODELS (ICLR 2025 proceedings PDF) — https://pmc.ncbi.nlm.nih.gov/articles/PMC12934468/pdf/nihms-2093816.pdf

<a id="cite-3"></a>[cite:3] 爆火 Block Diffusion 引发 LLM 架构变革？自回归 + 扩散模型完美结合（36氪，2025-03） — https://m.36kr.com/p/3221068428430211

<a id="cite-4"></a>[cite:4] Diffusion Language Models (AI Wiki，含 SEDD 最佳论文与 BD3-LM ICLR 2025 Oral 记录) — https://aiwiki.ai/wiki/diffusion_language_models

<a id="cite-5"></a>[cite:5] Large Language Diffusion Models (LLaDA, NeurIPS 2025) — https://papers.nips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html

<a id="cite-6"></a>[cite:6] LLaDA2.0: Scaling Up Diffusion Language Models to 100B (arXiv:2512.15745) — https://arxiv.org/abs/2512.15745

<a id="cite-7"></a>[cite:7] LLaDA2.1: Speeding Up Text Diffusion via Token Editing (arXiv:2602.08676) — https://arxiv.org/abs/2602.08676

<a id="cite-8"></a>[cite:8] Dream 7B: Diffusion Large Language Models (arXiv:2508.15487) — https://arxiv.org/abs/2508.15487

<a id="cite-9"></a>[cite:9] TESS 2: A Large-Scale Generalist Diffusion Language Model (arXiv:2502.13917) — https://arxiv.org/abs/2502.13917v1

<a id="cite-10"></a>[cite:10] Introducing Mercury, the World's First Commercial-Scale Diffusion Large Language Model (Inception) — https://www.inceptionlabs.ai/blog/introducing-mercury

<a id="cite-11"></a>[cite:11] Mercury: Ultra-Fast Language Models Based on Diffusion (arXiv:2506.17298) — https://arxiv.org/pdf/2506.17298

<a id="cite-12"></a>[cite:12] Mercury (Inception Labs) (AI Wiki) — https://aiwiki.ai/wiki/mercury_inception

<a id="cite-13"></a>[cite:13] 消息称英伟达将豪掷逾 5 亿美元，收购"比 ChatGPT 更快的 AI"公司 Inception (IT之家) — https://next.ithome.com/archiver/1/029/886.htm

<a id="cite-14"></a>[cite:14] Gemini Diffusion (Google DeepMind) — https://deepmind.google/en/models/gemini-diffusion/

<a id="cite-15"></a>[cite:15] Google I/O 2025: 100 things Google announced — https://blog.google/innovation-and-ai/products/google-io-2025-all-our-announcements/

<a id="cite-16"></a>[cite:16] Seed Diffusion: A Large-Scale Diffusion Language Model with High-Speed Inference (arXiv:2508.02193) — https://arxiv.org/abs/2508.02193v1

<a id="cite-17"></a>[cite:17] Seed Diffusion Preview Released: A Diffusion Language Model Delivering Breakthrough 2,146 Tokens/s Inference Speed (ByteDance Seed) — https://seed.bytedance.com/en/blog/seed-research-seed-diffusion-preview-released-a-diffusion-language-model-delivering-breakthrough-2-146-tokens-s-inference-speed

<a id="cite-18"></a>[cite:18] Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding (arXiv:2505.22618) — https://arxiv.org/pdf/2505.22618

<a id="cite-19"></a>[cite:19] Fast-dLLM v2: Efficient Block-Diffusion LLM (arXiv:2509.26328) — https://arxiv.org/abs/2509.26328

<a id="cite-20"></a>[cite:20] SDAR: A Synergistic Diffusion-AutoRegression Paradigm for Scalable Sequence Generation (arXiv:2510.06303) — https://arxiv.org/abs/2510.06303

<a id="cite-21"></a>[cite:21] From Next-Token to Next-Block: A Principled Adaptation Path for Diffusion LLMs (arXiv:2512.06776) — https://arxiv.org/abs/2512.06776

<a id="cite-22"></a>[cite:22] DiffusionGemma: 4x faster text generation (Google, 2026-06-10) — https://blog.google/innovation-and-ai/technology/developers-tools/diffusion-gemma-faster-text-generation/

<a id="cite-23"></a>[cite:23] DiffusionGemma Technical Report (arXiv:2608.00146) — https://arxiv.org/abs/2608.00146

<a id="cite-24"></a>[cite:24] Mercury 2 — API Pricing & Benchmarks (OpenRouter) — https://openrouter.ai/inception/mercury-2

<a id="cite-25"></a>[cite:25] Mercury 2 Named to TIME's Best Inventions of 2026 (Inception) — https://www.inceptionlabs.ai/blog/mercury-2-named-to-time-s-best-inventions-of-2026

<a id="cite-26"></a>[cite:26] Mercury 2.5 — API Pricing & Benchmarks (OpenRouter) — https://openrouter.ai/inception/mercury-2.5

<a id="cite-27"></a>[cite:27] Mercury 2.5: Inception's Diffusion LLM Built for Enterprise Agents (Enera, 2026) — https://www.eneralabs.com/blog/inception-mercury-25-diffusion-llm-enterprise-2026/

<a id="cite-28"></a>[cite:28] Diffusion at Scale: Introducing Mercury 3 (Inception) — https://www.inceptionlabs.ai/blog/introducing-mercury-3

<a id="cite-29"></a>[cite:29] The Next Step for dLLMs: Scaling up Mercury (Inception) — https://www.inceptionlabs.ai/blog/mercury-refreshed

<a id="cite-30"></a>[cite:30] Blurring the Block Boundaries: Overlapping Block Denoising for Efficient Diffusion Language Models (arXiv:2611.14387) — https://arxiv.org/abs/2611.14387

<a id="cite-31"></a>[cite:31] One Block Ahead: Promoting Sampler State in Diffusion Language Models (arXiv:2610.19510) — https://arxiv.org/abs/2610.19510

<a id="cite-32"></a>[cite:32] BlockGen: Flexible Blockwise Sequence Modeling with Hybrid Samplers (arXiv:2606.02241) — https://arxiv.org/abs/2606.02241

<a id="cite-33"></a>[cite:33] The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse (arXiv:2612.13531) — https://arxiv.org/abs/2612.13531

<a id="cite-34"></a>[cite:34] Revisiting the 16x Pretraining Compute Gap between Diffusion and Autoregressive Language Models (arXiv:2610.17590) — https://arxiv.org/abs/2610.17590

<a id="cite-35"></a>[cite:35] Adaptive Block Diffusion: Resolving Training-Inference Mismatch in Diffusion Language Models (arXiv:2606.29275) — https://arxiv.org/abs/2606.29275

<a id="cite-36"></a>[cite:36] Diffusion In Diffusion: Reclaiming Global Coherence in Semi-Autoregressive Diffusion (arXiv:2601.13599) — https://arxiv.org/abs/2601.13599

<a id="cite-37"></a>[cite:37] Adaptive Test-Time Compute Allocation for Block Diffusion Language Models in Complex Reasoning (arXiv:2602.09555) — https://arxiv.org/abs/2602.09555

<a id="cite-38"></a>[cite:38] Beyond Fixed Canvases: A Survey of Dynamic-Length, Fully Parallel, and Bidirectional Diffusion Language Models (Preprint, 2026-10) — https://zenodo.org/records/23535396/files/main.pdf?download=1

<a id="cite-39"></a>[cite:39] A Survey on Diffusion Language Models (arXiv:2508.10875) — https://arxiv.org/abs/2508.10875v1

<a id="cite-40"></a>[cite:40] Structured Denoising Diffusion Models in Discrete State-Spaces (D3PM, arXiv:2107.03006) — https://arxiv.org/abs/2107.03006v2

<a id="cite-41"></a>[cite:41] MaskGIT: Masked Generative Image Transformer (arXiv:2202.04200) — https://arxiv.org/abs/2202.04200v1

<a id="cite-42"></a>[cite:42] Mask-Predict: Parallel Decoding of Conditional Masked Language Models (arXiv:1904.09324) — https://arxiv.org/abs/1904.09324

<a id="cite-43"></a>[cite:43] Blockwise Parallel Decoding for Deep Autoregressive Models (arXiv:1811.03115) — https://arxiv.org/pdf/1811.03115v1.pdf

<a id="cite-44"></a>[cite:44] SSD-LM: Semi-autoregressive Simplex-based Diffusion Language Model for Text Generation and Modular Control (arXiv:2210.17432) — https://arxiv.org/abs/2210.17432

<a id="cite-45"></a>[cite:45] AR-Diffusion: Auto-Regressive Diffusion Model for Text Generation (NeurIPS 2023, ACM DL) — https://dl.acm.org/doi/10.5555/3666122.3667859

<a id="cite-46"></a>[cite:46] PARD: Permutation-Invariant Autoregressive Diffusion for Graph Generation (arXiv:2402.03687) — https://arxiv.org/abs/2402.03687

<a id="cite-47"></a>[cite:47] Simple and Effective Masked Diffusion Language Models (MDLM, arXiv:2406.07524) — https://arxiv.org/pdf/2406.07524.pdf

<a id="cite-48"></a>[cite:48] Simplified and Generalized Masked Diffusion for Discrete Data (MD4, arXiv:2406.04329) — https://arxiv.org/pdf/2406.04329.pdf

<a id="cite-49"></a>[cite:49] Diffusion-based Large Language Models Survey (TechRxiv) — https://www.techrxiv.org/users/952417/articles/1321784/master/file/data/DLLMs_Survey_0817/DLLMs_Survey_0817.pdf?inline=true

<a id="cite-50"></a>[cite:50] Gemini Diffusion (AI Wiki) — https://www.aiwiki.ai/wiki/gemini_diffusion

<a id="cite-51"></a>[cite:51] Inception Labs — EveryDev 开发者资料页（记录 Mercury 2 于 2026-02-24 发布） — https://www.everydev.ai/developers/inception-labs
