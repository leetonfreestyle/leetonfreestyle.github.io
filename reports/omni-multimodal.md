# Omni 全模态模型领域发展脉络调研报告

## 摘要

- Omni 全模态模型（omni-modal model）指在单一模型中统一处理文本、图像、音频、视频等多种模态，并越来越多地支持任意模态组合输入与文本、语音、图像、视频等多种模态输出的模型。该词因 OpenAI 于 2024 年 5 月发布 GPT-4o 时强调“o 代表 omni”而进入主流视野。[cite:12](#cite-12)[cite:22](#cite-22)[cite:24](#cite-24)
- 其前史是 2017–2023 年的多模态表征对齐与专用模型：CLIP、Flamingo、BLIP-2、ImageBind、Whisper、AudioLM、SpeechGPT 分别解决图文对齐、多模态理解、跨模态嵌入与语音生成问题；2023 年 9 月的 NExT-GPT 首次以“LLM + 适配器 + 扩散解码器”实现文本、图像、视频、音频的任意组合输入输出原型。[cite:1](#cite-1)[cite:2](#cite-2)[cite:3](#cite-3)[cite:4](#cite-4)[cite:5](#cite-5)[cite:6](#cite-6)[cite:7](#cite-7)[cite:8](#cite-8)
- 2024 年是原生全模态与实时交互的转折年：AnyGPT、Unified-IO 2、Chameleon 探索离散 token 与早融合架构；GPT-4o 把任意模态组合输入输出与约 232 毫秒音频响应带入大众产品；Gemini 2.0 Flash 加入原生图像与可控语音输出；Moshi、VITA、LLaMA-Omni、Mini-Omni 推动全双工与低延迟语音交互。[cite:9](#cite-9)[cite:10](#cite-10)[cite:11](#cite-11)[cite:12](#cite-12)[cite:13](#cite-13)[cite:14](#cite-14)[cite:15](#cite-15)[cite:16](#cite-16)[cite:17](#cite-17)[cite:18](#cite-18)
- 2025 年开源全模态模型规模化：Qwen2.5-Omni 确立 Thinker–Talker 与流式语音范式；Qwen3-Omni、Ming-Flash-Omni、LongCat-Flash-Omni 把参数推到 30B、100B 与 560B 级；Gemma 3n 面向端侧，MiniCPM-o、Ola、Baichuan-Omni-1.5、OmniVinci 在理解、语音生成与训练效率上分化；Ming-Omni 将图像生成纳入统一模型。[cite:25](#cite-25)[cite:28](#cite-28)[cite:29](#cite-29)[cite:30](#cite-30)[cite:32](#cite-32)[cite:34](#cite-34)[cite:35](#cite-35)[cite:37](#cite-37)[cite:39](#cite-39)
- 2026 年“omni”从理解与对话扩展为四条产品线：以 Qwen3.8-Omni-Flash 为代表的原生全模态智能体；以 Gemini Omni 与 NVIDIA Cosmos 3 为代表的任意输入到视频/音频/动作生成；以 MiniCPM-o 4.5 与 Gemini 4 Live 为代表的全双工实时交互；以 GPT-6.3 Astra 为代表的全模态感知增强。[cite:54](#cite-54)[cite:57](#cite-57)[cite:59](#cite-59)[cite:61](#cite-61)[cite:63](#cite-63)[cite:66](#cite-66)
- 架构上尚未形成单一赢家：模块化组合、离散 token 早融合、连续扩散/流匹配混合、Thinker–Talker 双轨与 MoE 规模化并存；工程主流是“语言模型主干 + 模态编码器 + 流式语音/生成解码器 + 稀疏专家”，完全原生的统一架构仍以闭源前沿与少数研究模型为主。[cite:8](#cite-8)[cite:9](#cite-9)[cite:11](#cite-11)[cite:20](#cite-20)[cite:23](#cite-23)[cite:30](#cite-30)[cite:34](#cite-34)[cite:49](#cite-49)[cite:50](#cite-50)
- 能力瓶颈从“能不能听、能不能看”转向“输出端是否真正多模态、音画是否能联合推理、能否多轮一致并在真实环境中主动行动”。OmniBench、WorldSense、OmniVideoBench、FysicsWorld、OmniGAIA、Modality Maturity Index 等基准显示模型在音画联合推理、任意模态生成与工具使用上仍远低于人类或产品宣称。[cite:41](#cite-41)[cite:42](#cite-42)[cite:43](#cite-43)[cite:44](#cite-44)[cite:45](#cite-45)[cite:46](#cite-46)
- 治理与安全成为落地约束：常开摄像头与麦克风、主动视频、声音复刻、视频对话式编辑带来隐私、诈骗与深度伪造风险；Gemini 的 SynthID/语音同意校验、Gemini Omni 的头像限制与欧盟《人工智能法》第 50 条透明度规则代表当前主要应对路径。[cite:59](#cite-59)[cite:61](#cite-61)[cite:69](#cite-69)[cite:70](#cite-70)

---

## 技术演进图谱（Mermaid）

下图以五个阶段刻画 Omni 全模态模型的演进：2017–2023 年的表征对齐与专用多模态奠定视觉编码器与语音 token 两条范式，2023–2024 上半年 Any-to-Any 原型验证任意模态组合输入输出，2024 年下半年原生全模态与实时语音走向产品，2025 年开源模型规模化并确立“理解 + 语音”范式，2026 年分化为创作、智能体与全双工交互。节点统一标注为“年份 · 名称”与一句定位，箭头表示架构思想、模态 token 化与实时交互能力的继承、替代或融合关系。演进的主动力是模态表征从拼接走向统一，以及输出端从文本与语音扩展到图像、视频与动作。

> 图例：蓝色 = 关键论文｜绿色 = 关键模型或系统｜橙色 = 关键技术报告、规范或评测｜粉色 = 里程碑事件。

```mermaid
flowchart LR
  subgraph SG1["阶段一 · 表征对齐与专用多模态（2017–2023）"]
    direction TB
    O1["2021 · CLIP<br/>图文对比学习对齐 · 共享语义空间奠基"]:::paper
    O2["2022–2023 · Flamingo<br/>交叉注意力把冻结视觉编码器接入语言模型"]:::paper
    O3["2023 · ImageBind<br/>以图像为中心绑定六种模态 · 跨模态涌现对齐"]:::paper
    O4["2022–2023 · SpeechGPT<br/>离散语音 token 与文本 token 统一建模"]:::paper
  end
  subgraph SG2["阶段二 · Any-to-Any 原型（2023–2024 上半年）"]
    direction TB
    O5["2023 · NExT-GPT<br/>LLM 加适配器加扩散解码器 · 任意模态组合原型"]:::paper
    O6["2024 · AnyGPT<br/>全离散 token 统一语音、文本、图像与音乐"]:::paper
    O7["2024 · Chameleon<br/>34B 早融合混合模态 · query-key normalization"]:::paper
  end
  subgraph SG3["阶段三 · 原生全模态与实时语音（2024）"]
    direction TB
    O8["2024 · GPT-4o<br/>原生全模态与实时交互 · 音频响应 232ms"]:::model
    O9["2024 · Gemini 2.0 Flash<br/>原生图像与可控 TTS 输出 · 面向智能体"]:::model
    O10["2024 · Moshi<br/>双流全双工语音对话 · 理论延迟 160ms"]:::model
    O11["2024 · Transfusion<br/>下一 token 预测与图像块扩散损失混合"]:::paper
    M1(["2024 · 里程碑：omni 进入主流视野<br/>GPT-4o 与 Gemini 2.0 把全模态变为产品体验"]):::milestone
  end
  subgraph SG4["阶段四 · 开源规模化与统一生成（2025）"]
    direction TB
    O12["2025 · Qwen2.5-Omni<br/>Thinker–Talker 双轨与 TMRoPE · 开源全模态模板"]:::model
    O13["2025 · Gemma 3n<br/>端侧全模态理解 · 约 2GB 至 3GB 内存运行"]:::model
    O14["2025 · Ming-Omni<br/>模块化编码器加专用生成器 · 纳入图像生成"]:::model
    O15["2025 · Qwen3-Omni<br/>Thinker 与 Talker 全面 MoE 化 · 首包 234ms"]:::model
    O16["2024 · OmniBench<br/>三模态互补理解基准 · NeurIPS 2025"]:::report
    O17["2025 · WorldSense<br/>真实世界音画联合理解基准 · ICLR 2026"]:::report
  end
  subgraph SG5["阶段五 · 创作、智能体与全双工（2026）"]
    direction TB
    O18["2026 · Qwen3.8-Omni-Flash<br/>1M 上下文 · 面向全模态生产力智能体"]:::model
    O19["2026 · MiniCPM-o 4.5<br/>9B 端侧全双工 Omni-Flow · 主动交互"]:::model
    O20["2026 · Gemini Omni Flash<br/>任意输入生成视频 · 对话式多轮编辑"]:::model
    O21["2026 · NVIDIA Cosmos 3<br/>开放全模态世界模型 · 覆盖视频、音频与动作"]:::model
    O22["2026 · Modality Maturity Index<br/>检验任意模态输出 · 前沿模型得分仅 15.6 至 34.9"]:::report
    M2(["2026 · 里程碑：omni 分化为四条产品线<br/>智能体、创作生成、全双工交互与感知增强"]):::milestone
  end
  O1 -->|"共享语义空间思路"| O3
  O2 -->|"视觉编码器加语言模型范式"| O5
  O3 -->|"多感官统一表征基础"| O5
  O4 -->|"离散语音 token 统一思路"| O6
  O5 -->|"针对模块化表征不一致"| O6
  O6 -->|"全离散 token 路线延续"| O7
  O5 -->|"any-to-any 从原型到产品"| O8
  O7 -->|"离散与连续表征路线对照"| O11
  O8 -->|"实时语音体验带动开源追赶"| O10
  O8 --> M1
  O9 --> M1
  O10 -->|"流式语音能力被继承"| O12
  O8 -->|"开源模型对标全模态"| O14
  O11 -->|"统一架构思想的不同变体"| O14
  O12 -->|"Thinker 与 Talker 全面 MoE 化"| O15
  O10 -->|"全双工时间轴对齐"| O19
  O11 -->|"扩散与流匹配混合"| O21
  O13 -->|"端侧路线延续"| O19
  O16 -->|"模态互补任务设计延续"| O17
  O16 -->|"从理解检验走向输出检验"| O22
  O15 -->|"MoE 扩展与智能体化"| O18
  O9 -->|"原生多模态输出路线演进"| O20
  O14 --> M2
  O18 -->|"生产力智能体方向"| M2
  O19 -->|"全双工主动交互"| M2
  O20 -->|"输出扩展到视频"| M2
  O21 -->|"输出扩展到动作"| M2
  O22 -->|"揭示输出端缺口"| M2
  classDef paper fill:#e0e7ff,stroke:#1a56db,color:#1e293b
  classDef model fill:#d1fae5,stroke:#059669,color:#1e293b
  classDef report fill:#fef3c7,stroke:#d97706,color:#1e293b
  classDef milestone fill:#fce7f3,stroke:#db2777,color:#1e293b
```

```mermaid
timeline
  title 关键里程碑时间线
  2021 : CLIP : 图文对比学习建立共享语义空间
  2023 : ImageBind : 六模态共享嵌入证明跨模态绑定可行
  2023 : NExT-GPT : 首次工程化任意模态组合输入输出
  2024 : AnyGPT : 全离散 token 统一四种模态对话
  2024 : Chameleon : 早融合统一 token 空间路线验证
  2024 : GPT-4o : omni 进入主流并实现实时交互
  2024 : Moshi : 全双工语音对话支持打断与重叠
  2024 : Gemini 2.0 Flash : 原生图像与可控语音输出落地
  2025 : Qwen2.5-Omni : Thinker–Talker 确立开源全模态模板
  2025 : Qwen3-Omni : 开源全模态全面 MoE 化并压低延迟
  2025 : WorldSense : 音画联合理解评测走向真实场景
  2026 : Qwen3.8-Omni-Flash : 全模态能力下沉为智能体感知底座
  2026 : Gemini Omni Flash : 任意输入生成视频成为新战场
  2026 : Cosmos 3 : 全模态扩展至动作与物理世界
```

## 一、概念界定与研究范围

### 1.1 Omni 全模态模型的定义

“Omni”源自拉丁语 *omnis*（全部）。在多模态人工智能语境中，omni-modal model 通常指不再把非文本模态仅作为输入附属，而是在统一架构中覆盖文本、图像、音频、视频等主要模态，并支持跨模态理解、推理与生成的模型。[cite:22](#cite-22)[cite:24](#cite-24) 与早期多模态大语言模型（MLLM）相比，它强调三点：第一，模态覆盖从“文本 + 单一非文本模态”扩展到三种以上；第二，模态关系从“以文本为中心的单向条件”走向多模态双向对齐与联合推理；第三，输出不再局限于文本，而可以包含语音、图像、视频或动作。[cite:22](#cite-22)[cite:23](#cite-23)[cite:24](#cite-24)

GPT-4o 是这一术语大众化的节点。OpenAI 在 2024 年 5 月 13 日的发布中明确把“o”解释为“omni”，并称该模型接受文本、音频、图像、视频的任意组合输入，生成文本、音频、图像的任意组合输出。[cite:12](#cite-12) 此后，“omni”既被用于描述全模态理解模型（如 Qwen-Omni、Gemma 3n、Seed2.0 Lite），也被用于描述任意模态生成模型（如 Gemini Omni、Cosmos 3）以及全双工实时交互模型（如 Moshi、MiniCPM-o 4.5），词义随产品定位有所漂移，需要在具体语境中区分。[cite:32](#cite-32)[cite:57](#cite-57)[cite:59](#cite-59)[cite:63](#cite-63)[cite:65](#cite-65)

### 1.2 与相邻概念的边界

| 概念 | 典型能力 | 代表模型 | 与 Omni 全模态模型的关系 |
|---|---|---|---|
| 单模态大语言模型 | 文本输入、文本输出 | GPT-4、Llama 系列早期版本 | 构成 Omni 模型的文本推理主干，但缺少非文本感知与生成 |
| 多模态大语言模型（MLLM） | 图像/音频/视频等输入，文本输出为主 | Flamingo、BLIP-2、LLaVA、Qwen2-VL | 解决“感知”，未解决“多模态输出”；常作为 Omni 模型的阶段前身 [cite:2](#cite-2)[cite:3](#cite-3)[cite:22](#cite-22) |
| 统一图像—文本模型 | 图像与文本的双向理解与生成 | Chameleon、Show-o、Transfusion、Emu3 | 验证早融合、离散 token 与扩散混合等统一架构，但模态通常限于图像与文本 [cite:11](#cite-11)[cite:19](#cite-19)[cite:20](#cite-20)[cite:21](#cite-21) |
| 任意到任意（Any-to-Any）模型 | 文本、图像、音频、视频等任意组合输入与输出 | NExT-GPT、AnyGPT、GPT-4o、Ming-Omni、NExT-OMNI | Omni 概念中最严格的一类，强调输入输出双向开放 [cite:8](#cite-8)[cite:9](#cite-9)[cite:12](#cite-12)[cite:30](#cite-30)[cite:48](#cite-48) |
| 全模态理解与语音对话模型 | 文本、图像、音频、视频输入，文本与语音输出 | Qwen2.5-Omni、Qwen3-Omni、Gemma 3n、Seed2.0 Lite | 当前数量最多、落地最快的 Omni 形态；输出以文本和语音为主 [cite:25](#cite-25)[cite:32](#cite-32)[cite:34](#cite-34)[cite:65](#cite-65) |
| 全模态世界模型 | 文本、图像、视频、环境音与动作的联合理解与生成 | NVIDIA Cosmos 3 | 把“omni”扩展到物理世界与具身智能，输出包括动作 [cite:63](#cite-63)[cite:64](#cite-64) |

上表显示，“Omni”是一条从“理解多模态”到“生成多模态”再到“与物理世界交互”的连续谱。调研中若仅以“支持文本+图像+音频输入”作为标准，则 2025 年后的多数旗舰 MLLM 都可被纳入；若以“任意模态输入且任意模态输出”为标准，则真正达标的模型数量明显更少。此处采用较宽口径梳理技术脉络，但在具体模型处标注其输入、输出模态与是否开源，避免概念混用。

### 1.3 研究范围、时间跨度与阶段划分

调研覆盖 2017 年 Transformer 多模态预训练兴起至 2026 年 12 月的公开进展，重点关注：模型与系统（学术论文、技术报告、官方博客）、架构与训练方法、实时交互能力、评测基准、开源生态与治理。产品价格、用户规模等商业数据只在有可靠来源时引用，不作为主线。综合综述与代表模型发布时间，可将发展脉络划分为五个阶段：[cite:22](#cite-22)[cite:23](#cite-23)[cite:24](#cite-24)

| 阶段 | 时间 | 核心问题 | 代表事件 |
|---|---|---|---|
| 表征对齐与专用多模态 | 2017–2022 | 如何把图像、音频、文本映射到可比较的语义空间 | CLIP、Flamingo、BLIP-2、ImageBind、Whisper、AudioLM [cite:1](#cite-1)[cite:2](#cite-2)[cite:3](#cite-3)[cite:4](#cite-4)[cite:5](#cite-5)[cite:6](#cite-6) |
| Any-to-Any 原型 | 2023–2024 上半年 | 如何让一个模型接收并生成多种模态 | NExT-GPT、Unified-IO 2、AnyGPT、Chameleon [cite:8](#cite-8)[cite:9](#cite-9)[cite:10](#cite-10)[cite:11](#cite-11) |
| 原生全模态与实时语音 | 2024 下半年 | 如何原生融合、低延迟、可打断地交互 | GPT-4o、Gemini 2.0、Moshi、VITA、LLaMA-Omni、Mini-Omni [cite:12](#cite-12)[cite:14](#cite-14)[cite:15](#cite-15)[cite:16](#cite-16)[cite:17](#cite-17)[cite:18](#cite-18) |
| 开源规模化与统一生成 | 2025 | 如何以开源模型对标闭源、统一理解与语音/图像生成 | Qwen2.5-Omni、Ming-Omni、Qwen3-Omni、Ming-Flash-Omni、LongCat-Flash-Omni、Gemma 3n [cite:25](#cite-25)[cite:30](#cite-30)[cite:32](#cite-32)[cite:34](#cite-34)[cite:35](#cite-35)[cite:37](#cite-37) |
| 创作、智能体与全双工 | 2026 | 如何从“全模态理解”走向“全模态行动、创作与实时陪伴” | Qwen3.5/3.8-Omni、MiniCPM-o 4.5、Gemini Omni、Gemini 4 Live、Cosmos 3、GPT-6.3 Astra [cite:51](#cite-51)[cite:54](#cite-54)[cite:57](#cite-57)[cite:59](#cite-59)[cite:61](#cite-61)[cite:63](#cite-63)[cite:66](#cite-66) |

阶段之间并非严格替代。例如 2023 年的 NExT-GPT 式模块化架构在 2025 年的 Ming-Omni 与 2026 年的 Gemini/Cosmos 中又以不同形式回归；离散 token 路线也由 AnyGPT、Chameleon 延续到 2026 年的 NExT-OMNI、Dynin-Omni 与 Modus。[cite:8](#cite-8)[cite:9](#cite-9)[cite:11](#cite-11)[cite:30](#cite-30)[cite:48](#cite-48)[cite:49](#cite-49)[cite:50](#cite-50)


---

## 二、前史：模态对齐、感知与语音生成的积累（2017–2023）

### 2.1 统一表征的起点：CLIP 与 ImageBind

2021 年的 CLIP 把图像与文本通过对比学习映射到同一向量空间，使模型可以用自然语言零样本识别图像，并作为视觉编码器被后续大量多模态模型复用。[cite:1](#cite-1) CLIP 解决的是“图像与文本的语义对齐”，不直接生成图像，也不处理音频与视频；但“把不同模态投影到共享空间”这一思想成为后来 Omni 模型的基础范式。

2023 年 5 月，Meta 的 ImageBind 把这一思路扩展到六种模态：图像、文本、音频、深度、热成像与惯性测量单元（IMU）；并通过“以图像为中心绑定其他模态”的方式，在缺乏全部模态配对数据的情况下获得跨模态的涌现对齐能力。[cite:4](#cite-4) ImageBind 仍是编码器与嵌入空间，不包含多模态生成；但它证明了不同模态可以共享一个统一语义空间，为随后的多模态检索、跨模态生成与统一模型提供了表征基础。

### 2.2 多模态理解与语音生成的分线发展

2022–2023 年，多模态理解与语音处理分别沿着各自的专用路线推进：

- **Flamingo** 通过交叉注意力把冻结的视觉编码器接入语言模型，支持任意交错的图像与文本输入，并以少样本方式完成视觉问答与描述任务。[cite:2](#cite-2)
- **BLIP-2** 引入轻量 Q-Former，在冻结的视觉编码器与冻结的语言模型之间建立桥接，以较低训练成本实现图文理解。[cite:3](#cite-3)
- **Whisper** 以大规模弱监督语音识别数据训练编码器—解码器，成为后续大量语音模型与多模态模型默认的语音编码器。[cite:5](#cite-5)
- **AudioLM** 把音频建模为离散音频 token 的自回归生成问题，展示了音频生成具有类似语言模型的可扩展性。[cite:6](#cite-6)
- **SpeechGPT** 把离散语音 token 与文本 token 统一到语言模型中，使模型同时具备语音理解与语音生成能力，但尚未覆盖图像与视频。[cite:7](#cite-7)

这一阶段的结果是：理解侧继承了 CLIP/BLIP-2/Flamingo 的“视觉编码器 + 语言模型”范式，语音侧形成了“语音 tokenizer + 语言模型 + 声码器”的范式。两条路线在 2023 年后开始汇合，形成“多模态编码器 + 语言模型 + 多模态解码器”的全模态系统。

### 2.3 NExT-GPT：Any-to-Any 的第一次完整工程验证

2023 年 9 月，新加坡国立大学 NExT++ 团队提出 NExT-GPT，这是最早明确提出“any-to-any multimodal LLM”的系统之一：以开源 LLM 为核心，连接多模态适配器与图像、视频、音频扩散解码器，使系统能够感知并生成文本、图像、视频、音频的任意组合；训练时只更新投影层等约 1% 的参数，并构建了模态切换指令微调数据集（MosIT）。该工作入选 ICML 2024 Oral。[cite:8](#cite-8)

NExT-GPT 说明了任意模态输入输出在工程上可行，但也暴露了模块化路线的固有局限：输入编码器与输出解码器分别预训练，表征空间并不一致，语言模型输出的“信号 token”需要经过投影才能驱动扩散解码器，误差会在链路上累积。AnyGPT 在论文中即把这种“独立预训练编码器/解码器导致表征不一致”列为需要解决的问题，并转向全离散 token 的统一建模。[cite:9](#cite-9)

### 2.4 阶段小结

| 方向 | 代表工作 | 贡献 | 未解决的问题 |
|---|---|---|---|
| 图文对齐 | CLIP [cite:1](#cite-1) | 共享语义空间、零样本迁移 | 只覆盖图像与文本；不生成 |
| 多感官绑定 | ImageBind [cite:4](#cite-4) | 六模态共享嵌入；跨模态涌现对齐 | 只做表征，不做生成与对话 |
| 多模态理解 | Flamingo、BLIP-2 [cite:2](#cite-2)[cite:3](#cite-3) | 任意交错输入、高效桥接 | 输出限于文本；不理解音频与视频时序 |
| 语音生成 | Whisper、AudioLM、SpeechGPT [cite:5](#cite-5)[cite:6](#cite-6)[cite:7](#cite-7) | 语音识别、离散音频生成、语音—文本统一 | 未与视觉、视频、图像生成统一 |
| 任意模态原型 | NExT-GPT [cite:8](#cite-8) | 文本/图像/视频/音频任意组合输入输出 | 模块间表征不一致、级联误差、实时性有限 |

到 2023 年底，学术界已经具备组成全模态系统的全部零件：视觉编码器、语音编码器、语言模型、扩散图像解码器、音频解码器与语音合成器。缺少的是一个能够把这些零件以低延迟、可交互、端到端方式组织起来，并由一个统一目标训练的架构；这成为 2024 年的主线。


---

## 三、2023–2024：Any-to-Any 原型、原生全模态与实时语音的爆发

### 3.1 离散 token 与早融合：AnyGPT、Unified-IO 2、Chameleon

在 NExT-GPT 证明“模块化可行”之后，另一条路线主张把所有模态都变成 token，由一个 Transformer 统一建模：

- **Unified-IO 2**（2023 年 12 月，Allen AI）是首个自回归地统一理解与生成图像、文本、音频与动作的模型：把图像、文本、音频、动作、边界框等输入输出都 tokenize 到共享语义空间，用单一编码器—解码器 Transformer 处理，并在 120 个数据集上微调，覆盖 35 个以上基准。[cite:10](#cite-10) 它把“动作”也作为模态，预示了 2026 年世界模型与具身智能的方向。
- **AnyGPT**（2024 年 2 月，复旦大学等）用离散表示统一语音、文本、图像与音乐，不对 LLM 架构或训练范式做任何改动，只做数据级预处理；构建了以文本为中心的对齐数据与 108k 条多轮多模态指令数据 AnyInstruct-108k，支持任意模态组合对话、3 秒语音提示复刻音色以及语音—文本—图像—音乐的相互转换。[cite:9](#cite-9)
- **Chameleon**（2024 年 5 月，Meta）是早融合 token 路线的代表：把图像量化成离散 token，与文本 token 一起由单个 Transformer 从训练伊始建模，可理解并生成任意交错顺序的图像与文本；模型规模 34B，训练 token 数为 Llama-2 的 5 倍；为稳定混合模态训练，引入 query-key normalization 与调整后的层归一化位置。[cite:11](#cite-11) Chameleon 的模态限于图像与文本，但它在长文档混合生成上的表现证明了“一个模型、一套参数、一个 token 空间”的可行性。

这三项工作分别回答了“动作等更多模态能否统一”（Unified-IO 2）、“四种模态能否仅靠离散 token 统一”（AnyGPT）与“早融合如何稳定训练”（Chameleon），为后续全模态模型提供了三条设计线索。[cite:9](#cite-9)[cite:10](#cite-10)[cite:11](#cite-11)

### 3.2 GPT-4o：原生全模态与实时交互的产品化

2024 年 5 月 13 日，OpenAI 发布 GPT-4o，并将“o”解释为“omni”。官方描述称其可接受文本、音频、图像、视频的任意组合输入，并生成文本、音频、图像的任意组合输出；对音频输入的响应最快约 232 毫秒、平均约 320 毫秒，接近人类对话反应时间；在 API 中速度约为 GPT-4 Turbo 的 2 倍、价格降低 50%。发布时 ChatGPT 免费层即可使用文本与图像能力，新的语音模式先在 Plus 层以 alpha 形式逐步开放，音频与视频 API 能力先面向少量可信合作伙伴。[cite:12](#cite-12)

GPT-4o 的首发版本在图像生成上仍并非完全原生：ChatGPT 中的图像生成长期由 DALL·E 3 承担；直到 2025 年 3 月 25 日，OpenAI 才推出“4o Image Generation”，把图像生成能力原生整合进 GPT-4o，并强化文字渲染与多轮编辑。[cite:13](#cite-13) 因此，对 GPT-4o 的准确描述是：**它在 2024 年实现了文本、音频、视觉输入与文本、音频、原生对话式输出的实时统一，图像生成则在 2025 年补齐为原生能力**。这体现了全模态模型的典型演进顺序——先统一“听/看/说”，再统一“画/生成”。

GPT-4o 的意义不止于模态数量：它把“全模态”从一个研究概念变成了一个具有实时语音、视觉理解、情绪表达与工具调用的消费级交互界面，使“omni”成为 2025–2026 年模型命名与产品定位的关键词。[cite:12](#cite-12)

### 3.3 Gemini 2.0：原生图像与语音输出

2024 年 12 月 11 日，Google 发布 Gemini 2.0，主打“智能体时代”。Gemini 2.0 Flash 除支持图像、视频、音频等多模态输入外，还支持多模态输出：能够原生生成与文本混排的图像，以及可控的多语言文本转语音音频；同时原生支持 Google Search、代码执行与第三方函数调用。[cite:14](#cite-14)

与 GPT-4o 相比，Gemini 2.0 Flash 更强调“输出侧多模态 + 工具使用 + 智能体”。在随后几年，Google 把这条路线延续到 Gemini 2.5、Gemini 3 系列，并在 2026 年扩展为 Gemini Omni（任意输入生成视频）与 Gemini 4 Live（实时语音/视频对话）。[cite:14](#cite-14)[cite:59](#cite-59)[cite:61](#cite-61) 从发展脉络看，Gemini 2.0 是“原生多模态输出”在工业级模型中的早期落地。

### 3.4 统一图像—文本生成的架构探索：Show-o、Transfusion、Emu3

2024 年下半年，三条统一视觉生成路线为全模态架构提供了关键组件：

- **Show-o**（2024 年 8 月）用单一 Transformer 统一自回归与离散扩散：对文本用自回归 token 预测，对图像 token 用离散扩散并行去噪；在 1.3B 参数、35M 图像—文本数据下取得 MSCOCO 30K 零样本 FID 9.24、GenEval 0.68，并支持文本引导的图像修复与外推以及混合模态生成。[cite:19](#cite-19)
- **Transfusion**（2024 年 8 月，Meta）在同一个 Transformer 中混合“文本的下一个 token 预测”与“图像块的扩散损失”，图像保持连续潜变量而不做量化；7B 模型在 0.5T token 上训练，GenEval 得分 0.63，说明连续图像表征可以避免离散化信息瓶颈。[cite:20](#cite-20)
- **Emu3**（2024 年 9 月，智源）只使用下一个 token 预测：把图像、文本、视频 tokenize 到离散步空间，从零训练单一 Transformer，在图像生成、视觉语言理解与视频生成上分别对标 SDXL、LLaVA-1.6 与视频扩散模型，并开源视觉 tokenizer。[cite:21](#cite-21)

这些模型只覆盖图像、文本（Emu3 另外覆盖视频），没有音频输入输出；但它们回答了两个全模态架构的核心问题：离散 token 与连续表征如何取舍，以及自回归与扩散如何在同一个模型中协同。2025 年的 Ming-Omni、Qwen-Omni 与 2026 年的 NExT-OMNI、Dynin-Omni、Cosmos 3 都可以看到这些思想的不同变体。[cite:19](#cite-19)[cite:20](#cite-20)[cite:21](#cite-21)[cite:30](#cite-30)[cite:48](#cite-48)[cite:49](#cite-49)[cite:64](#cite-64)

### 3.5 实时语音与全双工：Moshi、VITA、LLaMA-Omni、Mini-Omni

GPT-4o 的实时语音体验依赖闭源系统，开源社区在 2024 年下半年从不同角度追赶：

- **Moshi**（2024 年 9 月，Kyutai）把语音对话建模为语音到语音的全双工生成：以 7B 的 Helium 文本模型为骨干，使用神经音频编解码器 Mimi 的残差向量量化 token，把模型自身语音与用户语音作为两条并行流同时建模，因而无需显式划分说话人轮次，可处理重叠说话、打断与语气词；引入“Inner Monologue”同步生成与音频对齐的文本 token 以提升语言质量；理论延迟 160 毫秒、实际约 200 毫秒。[cite:15](#cite-15)
- **VITA**（2024 年 8 月，腾讯优图等）是较早的开源全模态交互模型：基于 Mixtral 8×7B，扩展中文词表并做双阶段多模态对齐与指令微调，同时处理视频、图像、文本、音频输入；通过状态 token 实现免唤醒词交互，并通过双工流水线实现语音打断。[cite:16](#cite-16)
- **LLaMA-Omni**（2024 年 9 月）基于 Llama-3.1-8B-Instruct，集成语音编码器、语音适配器、LLM 与流式语音解码器，无需先生成语音转写文本即可同时生成文本与语音回复，构建了 20 万条语音指令—回复数据 InstructS2S-200K，响应延迟最低约 226 毫秒。[cite:17](#cite-17)
- **Mini-Omni**（2024 年 8 月）提出端到端实时语音对话模型，通过文本指导的语音生成与推理阶段的批并行策略，使模型可以在“边思考边说”的流式模式下工作，显著降低首包延迟。[cite:18](#cite-18)

Moshi 与 LLaMA-Omni/Mini-Omni 只处理语音—文本，VITA 增加了视觉与视频理解但没有多模态生成；它们共同解决了全模态体验中最难的两个交互问题：低延迟与可打断。这些技术随后被 Qwen-Omni 的流式 Talker、MiniCPM-o 4.5 的全双工 Omni-Flow 以及 Gemini 4 Live 继承和扩展。[cite:15](#cite-15)[cite:17](#cite-17)[cite:18](#cite-18)[cite:34](#cite-34)[cite:57](#cite-57)[cite:61](#cite-61)

### 3.6 2023–2024 代表模型与事件

| 时间 | 模型/事件 | 机构 | 模态与能力 | 架构/意义 |
|---|---|---|---|---|
| 2023-09 | NExT-GPT | 新加坡国立大学 | 文本/图像/视频/音频任意组合输入输出 | LLM + 适配器 + 扩散解码器；仅调约 1% 参数 [cite:8](#cite-8) |
| 2023-12 | Unified-IO 2 | Allen AI | 图像/文本/音频/动作理解与生成 | 共享离散 token 的单一编码器—解码器 [cite:10](#cite-10) |
| 2024-02 | AnyGPT | 复旦大学等 | 语音/文本/图像/音乐任意组合 | 全离散 token，不改 LLM 架构 [cite:9](#cite-9) |
| 2024-05 | Chameleon | Meta | 图像/文本任意交错理解与生成 | 34B 早融合；query-key normalization [cite:11](#cite-11) |
| 2024-05 | GPT-4o | OpenAI | 文本/音频/图像/视频输入；文本/音频/图像输出 | “omni”命名来源；232ms 音频响应；原生实时交互 [cite:12](#cite-12) |
| 2024-08 | Show-o | 研究社区 | 图像/文本理解生成、修复、外推 | 自回归 + 离散扩散 [cite:19](#cite-19) |
| 2024-08 | Transfusion | Meta | 图像/文本统一 | 语言模型损失 + 扩散损失 [cite:20](#cite-20) |
| 2024-08 | VITA | 腾讯优图等 | 视频/图像/文本/音频理解与语音交互 | 开源全模态交互；免唤醒、可打断 [cite:16](#cite-16) |
| 2024-08 | Mini-Omni | 研究社区 | 语音/文本流式对话 | 边思考边说、批并行解码 [cite:18](#cite-18) |
| 2024-09 | Moshi | Kyutai | 语音—文本全双工对话 | 160ms 理论延迟；Mimi codec；Inner Monologue [cite:15](#cite-15) |
| 2024-09 | Emu3 | 智源 | 文本/图像/视频理解与生成 | 纯下一个 token 预测 [cite:21](#cite-21) |
| 2024-09 | LLaMA-Omni | 研究社区 | 语音/文本低延迟对话 | 流式语音解码器；226ms [cite:17](#cite-17) |
| 2024-12 | Gemini 2.0 Flash | Google | 多模态输入；文本+原生图像+可控 TTS 输出 | 原生多模态输出与工具调用 [cite:14](#cite-14) |
| 2025-03 | 4o Image Generation | OpenAI | GPT-4o 原生图像生成 | 补齐 GPT-4o 的图像输出 [cite:13](#cite-13) |

整体看，2024 年完成了从“原型验证”到“产品可用”的跨越：闭源侧由 GPT-4o 与 Gemini 2.0 定义体验上限，开源侧则在离散统一（AnyGPT、Chameleon、Emu3）、连续混合（Transfusion、Show-o）与实时语音（Moshi、VITA、LLaMA-Omni、Mini-Omni）三条支线上积蓄能力。下一阶段的竞争焦点转为：能否用一个开源模型同时做到多模态理解、自然语音、低延迟与规模化。[cite:9](#cite-9)[cite:11](#cite-11)[cite:15](#cite-15)[cite:16](#cite-16)[cite:17](#cite-17)[cite:19](#cite-19)[cite:20](#cite-20)[cite:21](#cite-21)


---

## 四、2025：开源全模态的规模化与“理解 + 语音”范式确立

### 4.1 Qwen2.5-Omni：开源全模态的模板

2025 年 3 月底，阿里通义发布 Qwen2.5-Omni，提出端到端全模态架构 Thinker–Talker：Thinker 是负责理解文本、图像、音频、视频并生成文本与高层表征的语言模型，Talker 是双轨自回归模型，直接接收 Thinker 的隐藏表征并流式生成语音 token；音频与视觉编码器均采用分块处理以支持流式输入，模型提出 TMRoPE（时间对齐多模态旋转位置编码），把交错的音频与视频时间戳对齐。[cite:25](#cite-25)[cite:26](#cite-26)

发布时主推 7B 版本，可在手机、笔记本等终端部署；官方称其在 OmniBench 等跨模态基准上达到当时最佳，端到端语音指令遵循能力接近文本输入，语音生成在稳健性与自然度上优于多数流式与非流式方案。[cite:25](#cite-25)[cite:26](#cite-26)[cite:27](#cite-27) 从技术史角度，Qwen2.5-Omni 把此前分散的“视觉编码器 + 音频编码器 + 语言模型 + 流式语音解码器”整合为一个可训练、可开源、可部署的整体，成为 2025 年后续开源全模态模型的主要参照。

### 4.2 渐进式对齐与轻量全模态：Ola 与 Baichuan-Omni-1.5

- **Ola**（2025 年 2 月）针对“全模态数据稀缺、从头训练成本高”的问题，提出渐进式模态对齐：先训练图像—文本，再逐步加入连接语言与音频的语音数据，最后加入连接视觉与音频的视频数据；视觉使用 OryxViT，音频使用 Whisper-v3 与 BEATs 双编码器，支持图像、视频、音频理解以及流式文本/语音输出，目标是以较小规模取得与专门模型可比的性能。[cite:28](#cite-28)
- **Baichuan-Omni-1.5**（2025 年 1 月）强调“不牺牲任一模态能力”的全模态理解与端到端音频生成：构建约 500B 高质量文本、音频、视觉数据，设计同时捕捉语义与声学信息的 Baichuan-Audio-Tokenizer，使音频理解与语音生成可以在同一模型中协同。[cite:29](#cite-29)

两者代表 2025 年初两种典型思路：Ola 通过训练课程降低全模态数据的对齐难度，Baichuan 通过音频 tokenizer 与数据管线保证语音生成质量；它们的参数规模较小，为后续工业级模型提供了训练方法参考。[cite:28](#cite-28)[cite:29](#cite-29)

### 4.3 Ming-Omni：模块化架构的回归与图像生成

2025 年 6 月，蚂蚁集团 Inclusion AI 提出 Ming-Omni，采用与早融合不同的模块化路线：为图像、文本、音频、视频分别使用专用编码器提取 token，再由 MoE 语言模型 Ling 配合“模态专用路由器”进行融合；音频侧接入音频解码器生成自然语音，图像侧接入 Ming-Lite-Uni 实现高质量图像生成与编辑，从而在同一模型中支持全模态理解、语音生成与图像生成/编辑。[cite:30](#cite-30)

该工作称其为首个在模态支持上对标 GPT-4o 的开源模型，并开放代码与权重；其后续 Ming-Flash-Omni 进一步把总参数推到 100B 级。[cite:30](#cite-30)[cite:35](#cite-35)[cite:36](#cite-36) Ming-Omni 说明：在视频、音频与图像生成共存时，完全端到端的统一 token 化并非唯一选择，经过良好设计的模块化编码器与专用生成器仍可以形成统一产品能力；代价是系统复杂度与模态间表征对齐仍依赖工程与训练技巧。

### 4.4 语音分支的深化：Step-Audio 2

2025 年 7 月，阶跃星辰发布 Step-Audio 2，面向工业级音频理解与语音对话：在语言模型中融入潜在音频编码器，结合以推理为中心的强化学习，并把离散音频 token 生成纳入语言建模，以响应说话风格、情绪等副语言信息；在多项音频理解与对话基准上取得当时领先结果。[cite:31](#cite-31) Step-Audio 2 不覆盖图像与视频，但它体现了两条对全模态模型极重要的趋势：用强化学习提升语音对话推理质量，以及把语音 token 直接纳入语言模型生成而非外挂 TTS。这两点随后被 Qwen3-Omni 的 Thinking 与 Qwen3.5-Omni 的 ARIA、情感语音生成等吸收。[cite:31](#cite-31)[cite:34](#cite-34)[cite:51](#cite-51)

### 4.5 端侧全模态：Gemma 3n

2025 年 6 月，Google 推出 Gemma 3n，面向手机、平板与笔记本的本地运行。它原生支持图像、音频、视频与文本输入、文本输出；提供基于有效参数的 E2B 与 E4B 两档，原始参数分别约 5B 与 8B，但通过架构优化可分别以约 2GB 与 3GB 内存运行；Gemma 3n 与下一代 Gemini Nano 共享部分架构，并与多家移动硬件厂商合作优化。[cite:32](#cite-32)[cite:33](#cite-33) Gemma 3n 的意义在于把“全模态理解”从云端推到端侧：它没有语音输出与图像生成，但证明了音频、视频、图像、文本四种输入在低内存设备上可以共存，为隐私敏感、离线可用的全模态助手提供了路径。

### 4.6 Qwen3-Omni：单一模型的全模态 SOTA 目标

2025 年 9 月 22 日，通义发布 Qwen3-Omni 技术报告。模型采用 Thinker–Talker MoE 架构：Thinker 为 30B 总参、每 token 激活 3B 的 MoE Transformer，Talker 为 3B 总参、每 token 激活 0.3B 的 MoE；Talker 以多码本方案自回归预测离散语音 token，用轻量因果卷积网络取代分块扩散解码，实现从第一帧编解码 token 开始的流式语音合成。官方称在冷启动下理论端到端首包延迟为 234 毫秒。[cite:34](#cite-34)

能力与语言覆盖方面，Qwen3-Omni 支持 119 种语言的文本交互、19 种语言的语音理解、10 种语言的语音生成；在 36 项音频与音频—视觉基准中，取得 32 项开源 SOTA 与 22 项整体 SOTA（厂商报告口径），并称性能相对同规模单模态模型无退化；另外发布带显式推理的 Thinking 版本与面向任意音频的 Captioner，模型以 Apache 2.0 许可证开放权重。[cite:34](#cite-34) 与 Qwen2.5-Omni 相比，Qwen3-Omni 的升级集中在 MoE 化、自研音频编码器 AuT、多码本语音生成、轻量卷积声码器与流式并发能力，代表了 2025 年开源全模态模型的最高工程水平之一。

### 4.7 Ming-Flash-Omni：百亿级稀疏统一

2025 年 10 月，Inclusion AI 发布 Ming-Flash-Omni，基于 Ling-Flash-2.0 的更稀疏 MoE 变体：总参数 100B，每 token 仅激活 6.1B；在视觉、语音与语言上统一建模，相比 Ming-Omni 在视觉语言理解、语音合成与图像生成/编辑上均有提升。官方称其在视觉语言理解基准上整体与 Gemini 2.5 Pro 相当，并支持语音、环境声与音乐的联合连续生成、生成式语义分割、身份保持与图像内文字渲染，以及在多轮交互中无缝切换多模态任务。[cite:35](#cite-35)[cite:36](#cite-36)

Ming-Flash-Omni 代表了 2025 年下半年的一条重要路线：不再把“语音输出”与“图像生成”视为不同产品，而是让一个稀疏 MoE 同时承担理解、语音/音频生成与图像生成/编辑。这一方向与 2026 年 Gemini Omni、Cosmos 3 的“任意模态生成”在理念上接近，只是后者的输出扩展到视频与动作。[cite:35](#cite-35)[cite:59](#cite-59)[cite:63](#cite-63)

### 4.8 LongCat-Flash-Omni：560B 开源实时全模态

2025 年 10 月底，美团 LongCat 团队发布 LongCat-Flash-Omni 技术报告：总参数 5600 亿、每 token 激活约 270 亿，基于 Shortcut-connected MoE（ScMoE）与零计算专家，集成高效多模态感知与语音重建模块，面向实时音视频交互；训练采用从简单到复杂的渐进式模态序列课程，并设计模态解耦并行训练方案，在保持大规模多模态训练效率的同时达到纯文本训练 90% 以上的吞吐；官方称在开源全模态基准上达到 SOTA。[cite:37](#cite-37)[cite:38](#cite-38)

LongCat-Flash-Omni 把开源全模态模型推到 560B 量级，并首次在开源范畴内把“大参数 + 实时音视频交互”作为核心目标；其模态解耦并行与渐进课程对多模态大规模训练具有工程参考价值。其参数量也带来部署门槛，与 Gemma 3n、MiniCPM-o 等端侧路线形成鲜明分层。[cite:37](#cite-37)[cite:38](#cite-38)

### 4.9 OmniVinci：以架构与数据效率为核心

2025 年 10 月，NVIDIA 发布 OmniVinci，目标是以较少数据训练强开源全模态理解模型。架构上有三项创新：OmniAlignNet 增强视觉与音频嵌入在共享空间中的对齐；时序嵌入分组（Temporal Embedding Grouping）捕捉视觉与音频的相对时间对齐；受限旋转时间嵌入（Constrained Rotary Time Embedding）编码绝对时间信息。数据侧构建了 2400 万条单模态与全模态对话。[cite:39](#cite-39) 官方称其相对 Qwen2.5-Omni 在 DailyOmni 上提升 19.05、在 MMAR 上提升 1.7、在 Video-MME 上提升 3.9，而训练 token 仅 0.2T，约为 Qwen2.5-Omni 1.2T 的六分之一，并展示了在机器人、医疗与智能工厂的下游应用。[cite:39](#cite-39)[cite:40](#cite-40)

OmniVinci 的启示是：全模态能力不只由参数和数据量决定，模态间对齐方式与时间编码设计可能带来更高的数据效率。这一结论对 2026 年更强调“数据质量、时长与真实交互”的趋势具有前瞻性。[cite:39](#cite-39)[cite:51](#cite-51)

### 4.10 2025 年代表模型全景

| 时间 | 模型 | 机构 | 输入模态 | 输出模态 | 参数/架构 | 开放性 |
|---|---|---|---|---|---|---|
| 2025-01 | Baichuan-Omni-1.5 | 百川智能 | 文本/图像/音频/视频 | 文本/语音 | 约 500B 数据；音频 tokenizer [cite:29](#cite-29) | 开放权重 |
| 2025-02 | Ola | 腾讯混元等 | 图像/视频/音频/文本 | 文本/语音 | 渐进模态对齐；双音频编码器 [cite:28](#cite-28) | 开源 |
| 2025-03 | Qwen2.5-Omni | 阿里通义 | 文本/图像/音频/视频 | 文本/语音 | 7B；Thinker–Talker；TMRoPE [cite:25](#cite-25)[cite:27](#cite-27) | 开放权重 |
| 2025-06 | Gemma 3n | Google | 图像/音频/视频/文本 | 文本 | E2B/E4B；2GB/3GB 内存；端侧 [cite:32](#cite-32)[cite:33](#cite-33) | 开放权重 |
| 2025-06 | Ming-Omni | 蚂蚁 Inclusion AI | 图像/文本/音频/视频 | 文本/语音/图像 | 专用编码器 + Ling MoE + 专用生成器 [cite:30](#cite-30) | 开源 |
| 2025-07 | Step-Audio 2 | 阶跃星辰 | 音频/文本 | 文本/语音 | 潜在音频编码器 + RL；离散音频 token [cite:31](#cite-31) | 开放 |
| 2025-09 | Qwen3-Omni | 阿里通义 | 文本/图像/音频/视频 | 文本/语音 | Thinker 30B-A3B + Talker 3B-A0.3B；234ms [cite:34](#cite-34) | Apache 2.0 |
| 2025-10 | Ming-Flash-Omni | 蚂蚁 Inclusion AI | 图像/文本/音频/视频 | 文本/语音/音频/图像 | 100B 总参 / 6.1B 激活 [cite:35](#cite-35) | 开源 |
| 2025-10 | LongCat-Flash-Omni | 美团 LongCat | 文本/图像/音频/视频 | 文本/语音 | 560B 总参 / 27B 激活；ScMoE [cite:37](#cite-37) | 开源 |
| 2025-10 | OmniVinci | NVIDIA | 图像/视频/音频/文本 | 文本 | 9B；OmniAlignNet + 时间嵌入 [cite:39](#cite-39)[cite:40](#cite-40) | 开源 |

2025 年的主线可以概括为：**开源模型成为中国团队与 NVIDIA 的主战场，产品形态收敛为“全模态输入 + 文本/语音输出 + 流式交互”，同时以 MoE 与专用生成器探索图像、音频生成**。这一年的空缺也很明显：除 Ming-Omni/Ming-Flash-Omni 与 GPT-4o 外，真正支持图像/视频/音频生成的模型很少；多数模型的“omni”仍停留在输入侧，输出侧以文本和语音为主。这为 2026 年“全模态创作”留出了空间。[cite:12](#cite-12)[cite:30](#cite-30)[cite:35](#cite-35)[cite:59](#cite-59)[cite:63](#cite-63)


---

## 五、2026：从全模态感知到全模态创作、实时交互与智能体

### 5.1 Qwen3.5-Omni：向大规模原生全模态智能体演进

2026 年 3 月底，阿里通义上线 Qwen3.5-Omni，其后于 4 月发布技术报告。模型规模扩展到“数千亿参数”，支持 256k 上下文；在预训练中使用海量文本、视觉数据与超过 1 亿小时的音频—视觉数据；提供 Plus 与 Flash 两个版本。官方称 Qwen3.5-Omni-Plus 在 215 项音频与音频—视觉理解、推理、交互子任务与基准上取得 SOTA，在通用音频理解、推理、识别、翻译与对话上超过 Gemini-3.1 Pro，在综合音频—视觉理解上与 Gemini-3.1 Pro 相当（均为厂商自评口径）。[cite:51](#cite-51)[cite:52](#cite-52)

能力上，Qwen3.5-Omni 支持超过 10 小时的音频理解与 400 秒 720P 视频（1 FPS）理解；Thinker 与 Talker 均采用混合注意力 MoE；引入 ARIA（自适应率交错对齐）在流式解码中动态对齐文本与语音单元，提升韵律与稳定性；支持零样本声音定制、带时间戳的结构化音频—视觉字幕与场景分割。模型还展示了两项“智能体”能力：自主调用 WebSearch 与复杂 FunctionCall，以及“Audio-Visual Vibe Coding”——根据音视频指令直接生成可执行代码。[cite:51](#cite-51)[cite:52](#cite-52)

语言覆盖存在口径差异：技术报告称语音识别覆盖 113 种语言与方言、语音合成覆盖 36 种语言；阿里云百炼对 Qwen3.5-Omni-Flash 的说明为音频输入 60 余种语言、语音输出 30 余种语言。差异可能来自模型家族与具体 API 版本的能力边界，引用时应注明版本与口径。[cite:51](#cite-51)[cite:53](#cite-53)

### 5.2 Qwen3.8-Omni-Flash：把“全模态理解”推进为“全模态生产力”

2026 年 9 月中旬，阿里上线 Qwen3.8-Omni-Flash，9 月 22 日发布技术报告《Qwen3.8-Omni: Towards Native Omni-Modal Agents》。模型基于 Qwen3.8-Next 稀疏 MoE 架构，上下文扩展到 100 万 token；支持文本、图像、音频、视频同框输入，单条音视频最长约 1 小时；语音识别覆盖 74 个语种与 39 种中文方言。[cite:54](#cite-54)[cite:55](#cite-55)[cite:56](#cite-56)

官方称在 29 项评测中平均分较 Qwen3.5-Omni-Plus 提升 25% 以上，音频输入每小时的 API 价格下降 98% 以上、音频—视觉输入每小时价格下降 93% 以上；同时发布 Qwen-MM-Plugins（为现有智能体框架增加音视频工具支持）与 Qwen-Live-Harness（实时多模态智能体编排框架），支持视频编辑、长音频/视频翻译、音乐驱动的视频生成、视频笔记与技能创建等生产任务。[cite:54](#cite-54)[cite:55](#cite-55)[cite:56](#cite-56)

Qwen3.8-Omni-Flash 的定位变化具有标志性：此前的 omni 模型以“能看、能听、能说”为主要卖点，Qwen3.8 明确把目标设为从“理解全模态内容”走向“规划任务、调用工具、完成创作”，并把长视频、长音频的输入成本降低一个数量级。这标志着全模态能力开始从交互层下沉为智能体的感知基础设施。[cite:54](#cite-54)[cite:55](#cite-55)

### 5.3 MiniCPM-o 4.5：全双工、主动式、端侧全模态

2026 年 4 月 30 日，OpenBMB 发布 MiniCPM-o 4.5。模型以 SigLIP2、Whisper-medium、CosyVoice2 与 Qwen3-8B 为组件，总参数 9B；核心创新是 Omni-Flow：把全模态输入与输出对齐到同一时间轴，把传统的“轮流发言”改为全双工时间对齐过程，使模型可以实时同时看、听、说，并在连续理解场景的基础上主动提醒或评论；模型可在低于 12GB 内存的边缘设备上运行。[cite:57](#cite-57)[cite:58](#cite-58)

官方称其视觉—语言能力接近 Gemini 2.5 Flash、在同规模开源模型中达到 SOTA，并在全模态理解上超过 Qwen3-Omni-30B-A3B、语音生成更好且计算效率更高（均为厂商自评）。MiniCPM-o 4.5 代表了与云端大参数路线不同的方向：以较小参数、专门的全双工流式框架与端侧优化，追求“随时在场的全模态陪伴/助手”。主动提醒能力也带来隐私与打扰边界的新问题。[cite:57](#cite-57)[cite:58](#cite-58)

### 5.4 Gemini Omni Flash：从“任意输入”到“视频创作”

2026 年 5 月 19 日 Google I/O 上，Google 发布 Gemini Omni 家族的首个模型 Gemini Omni Flash，定位为“从任意输入创建任何内容——从视频开始”：可以组合图像、音频、视频与文本作为输入，生成高质量视频，并可通过自然语言对话对视频进行多轮编辑；官方强调角色一致性、物理合理性、场景记忆，以及把 Gemini 的世界知识与图像、声音、动作连接起来。[cite:59](#cite-59)[cite:60](#cite-60)

Gemini Omni Flash 首发在 Gemini 应用（AI Plus、Pro、Ultra）、Google Flow、YouTube Shorts 与 YouTube Create 中上线，YouTube Shorts 与 YouTube Create 中免费提供；Google 称未来将支持图像与音频输出。功能上支持参考图/参考视频/音频驱动、风格迁移、动作迁移、镜头与光照修改、多轮场景延续；所有生成视频带有 SynthID 不可见水印，可通过 Gemini 应用、Chrome 与 Google 搜索验证。音频编辑与用他人声音修改视频的语音内容仍在测试，当前仅允许用户通过 Avatars 使用自己的声音创建数字形象。[cite:59](#cite-59)[cite:60](#cite-60)

Gemini Omni 的发布意味着“omni”从“多模态聊天”延伸为“多模态创作”：它不再只输出文本或语音，而是把图像、音频、视频、文本作为可组合的创作素材，输出视频这一复杂时序模态。这与 2025 年以语音输出为主的开源 omni 模型形成互补，也把全模态竞争推向视频生成与编辑的主战场。[cite:59](#cite-59)[cite:60](#cite-60)

### 5.5 Gemini 4 Live 与 Gemini 4 Live Translate：实时语音的进一步工程化

2026 年 12 月 2 日，Google 发布 Gemini 4 Live 与 Gemini 4 Live Translate，建立在 2026 年 9 月的 Gemini 3.8 Live 与 Gemini 3.5 Live Translate 之上。Gemini 4 Live 把首包音频延迟相对 Gemini 3.8 Live 降低 3 倍以上，并提供可调的高思考档位以提升多步任务推理；新增自定义声音复刻（面向 Gemini API Tier 3 项目，需口头同意验证与安全护栏）与“主动视频”（分析实时摄像头或屏幕画面，并在场景变化时主动开口）；Gemini 4 Live Translate 将实时翻译启动延迟从 3 秒以上降至 2 秒以下，支持 70 多种语言，并加入回声消除。[cite:61](#cite-61)[cite:62](#cite-62)

开发者可在 Google AI Studio 与 Gemini Live API 中使用超过 2000 种预设音色，在 Gemini 应用中还可选择美国、英国、印度、印度尼西亚、韩国、巴西等本地口音。模型同步上线 Gemini 应用、Google 搜索、Google 翻译、Google Meet，并在 2026 年 12 月 10 日推出的智能眼镜中提供；Google 还展示了与 Aira 合作面向盲人及低视力用户的主动视频原型。[cite:61](#cite-61)[cite:62](#cite-62)

Gemini 4 Live 是“音频—视觉输入、语音输出”的实时全模态交互代表：它没有把视频生成作为核心，而是把“实时看、实时听、实时说、主动提醒”做成 API 与硬件体验，直接与 GPT-4o 语音、Qwen-Omni、MiniCPM-o 4.5 竞争。可调思考档位与 2000+ 音色则把“响应速度—推理深度—语音表现力”变成可配置的产品参数。[cite:61](#cite-61)[cite:62](#cite-62)

### 5.6 NVIDIA Cosmos 3：开放的全模态世界模型

2026 年 6 月 1 日，NVIDIA 在 GTC Taipei 发布 Cosmos 3，称其为“全球首款完全开放的全模态模型（omnimodel）”：基于 mixture-of-transformers 架构，原生理解并生成文本、图像、视频、环境音与动作，用于物理 AI 的合成数据生成、策略模型开发、世界仿真与具身智能；官方称可把物理 AI 的训练与评估周期从数月缩短到数天。NVIDIA 同时发起 Cosmos Coalition，成员包括 Agile Robots、Black Forest Labs、Generalist、LTX、Runway 与 Skild AI。[cite:63](#cite-63)

Cosmos 3 论文将其描述为面向物理 AI 的全模态世界模型家族，联合建模语言、图像、视频、音频与动作，同时服务理解与生成。[cite:64](#cite-64) 与 Gemini Omni 聚焦内容创作不同，Cosmos 3 把“omni”扩展到动作与物理规律：模型需要理解声音、视觉与运动之间的因果关系，并生成可用于机器人训练的视频、音频与动作序列。这是全模态模型从“内容智能”走向“具身智能”的关键一步，也把评估标准从“画质/语音自然度”扩展到“物理合理性/可执行性”。[cite:63](#cite-63)[cite:64](#cite-64)

### 5.7 Seed2.0 Lite、GPT-6.3 Astra 与“全模态感知”分支

- **Seed2.0 Lite**（2026 年 4 月底升级）：字节跳动 Seed2.0 系列（Pro/Lite/Mini）中的 Lite 版本升级为 Seed 系列首个全模态理解模型，原生统一理解视频、图像、音频与文本，并升级 Agent、Coding 与 GUI 能力；官方称可实现“音画结合”的跨模态推理，在视频与音频理解基准上处于业界领先。[cite:65](#cite-65)
- **GPT-6.3 Astra**（2026 年 12 月 11 日）：OpenAI 的新旗舰。官方页面强调，这是其模型首次能直接感知运动与声音：可以把声音像文本、图像一样作为 token 处理，从而捕捉语气变化与背景声音；在视频中可察觉静态帧难以发现的微小运动，理解声音与画面动作的对应；还能把视频帧联合编码以减少 token 用量，并在需要时以更高帧率重看长视频片段或重听一段对话。其定位是“全模态感知与推理”，重点在理解、编码与专业工作，而非任意模态生成。[cite:66](#cite-66)

这两个模型说明：2026 年“omni”并非都走向生成。大量前沿模型仍以“全模态输入 + 更强推理/智能体 + 文本输出”为主，语音与视频生成由独立模型或专门产品承担。对使用方而言，判断一个模型是否为“全模态”必须看输入与输出两侧，而不能只看宣传中的“omni”标签。[cite:65](#cite-65)[cite:66](#cite-66)

### 5.8 研究前沿：任意到任意生成与统一扩散

学术侧在 2026 年继续探索“一个模型、任意模态进、任意模态出”：

- **NExT-OMNI**（2025 年 10 月）是首个完全基于离散流匹配（Discrete Flow Matching）的开源全模态基础模型，用统一表征支持文本、图像、视频、音频的任意到任意理解与生成，强调更快推理、多轮交互与跨模态检索。[cite:48](#cite-48)
- **Dynin-Omni**（2026 年）提出 8B 级掩码扩散基础模型，在共享离散 token 空间上统一文本、图像、语音、视频理解，不使用模态专用生成专家或多阶段手工切换。[cite:49](#cite-49)
- **Modus**（2026 年 7 月）探索纯解码器 any-to-any 建模：对称对待所有模态，任意模态可作为条件输入或生成目标，不使用模态专用头、损失或任务管线。[cite:50](#cite-50)
- **Omni-R1**（2026 年 1 月）把多模态推理统一为生成式范式，以两阶段 SFT + 强化学习减少对大规模推理标注的依赖，代表“全模态 + 推理”的算法方向。[cite:47](#cite-47)
- 另有研究把全模态扩展到 3D 几何与隐藏表征，提出“Context Unrolling”：模型在输出预测前显式跨多种模态表征推理，并可上下文生成文本、图像、视频与 3D 几何。[cite:67](#cite-67)

这些工作共同指向两个问题：第一，离散 token 是否足以统一所有模态，还是需要连续扩散/流匹配作为补充；第二，理解与生成是否必须共享同一套参数与 token 空间，还是可以在统一注意力下保留模态专用组件。目前尚未形成共识，但 2026 年的模型明显比 2024 年更强调“统一表示 + 统一训练目标 + 多模态生成”。[cite:47](#cite-47)[cite:48](#cite-48)[cite:49](#cite-49)[cite:50](#cite-50)[cite:67](#cite-67)

### 5.9 2026 年重要事件时间线

| 时间 | 事件 | 类型 | 模态/能力重点 | 来源 |
|---|---|---|---|---|
| 2026-03 | Qwen3.5-Omni 上线（Plus/Flash）；4 月技术报告 | 开源/API 模型 | 数千亿参数；256k；10 小时音频；400 秒 720P；ARIA；智能体 | [cite:51](#cite-51)[cite:52](#cite-52)[cite:53](#cite-53) |
| 2026-04 | MiniCPM-o 4.5 发布 | 开源端侧模型 | 9B；全双工 Omni-Flow；主动交互；<12GB 内存 | [cite:57](#cite-57)[cite:58](#cite-58) |
| 2026-04 | Seed2.0 Lite 升级 | 商业模型 | 首个 Seed 全模态理解模型；视频/图像/音频/文本统一 | [cite:65](#cite-65) |
| 2026-05-19 | Gemini Omni Flash 发布 | 商业创作模型 | 图像/音频/视频/文本输入 → 视频生成与对话式编辑 | [cite:59](#cite-59)[cite:60](#cite-60) |
| 2026-06-01 | NVIDIA Cosmos 3 发布 | 开放世界模型 | 文本/图像/视频/环境音/动作；物理 AI | [cite:63](#cite-63)[cite:64](#cite-64) |
| 2026-07 | Modus 提出纯解码器 any-to-any | 研究 | 所有模态对称；无模态专用头/损失 | [cite:50](#cite-50) |
| 2026-09 | Qwen3.8-Omni-Flash 上线（9 月 17 日）；9 月 22 日报告 | 商业/API 模型 | 1M 上下文；74 语种 + 39 方言；Agent + 创作 | [cite:54](#cite-54)[cite:55](#cite-55)[cite:56](#cite-56) |
| 2026-12-02 | Gemini 4 Live / Live Translate 发布 | 商业实时模型 | 音频延迟降 3 倍；70+ 语言；2000+ 音色；主动视频 | [cite:61](#cite-61)[cite:62](#cite-62) |
| 2026-12-11 | GPT-6.3 Astra 发布 | 商业旗舰 | 原生音频与视频感知；声音 token；联合视频帧编码 | [cite:66](#cite-66) |

### 5.10 2026 年阶段特征

与 2025 年相比，2026 年出现四个明显变化：

1. **从“对话”到“行动”**：Qwen3.5-Omni 支持 WebSearch/FunctionCall 与音视频 Vibe Coding，Qwen3.8-Omni-Flash 直接定位为生产力智能体，Seed2.0 Lite 升级 Agent/Coding/GUI，MiniCPM-o 4.5 支持主动提醒与评论。[cite:51](#cite-51)[cite:54](#cite-54)[cite:57](#cite-57)[cite:65](#cite-65)
2. **从“语音输出”到“多模态创作”**：Gemini Omni 输出视频，Cosmos 3 输出视频/音频/动作，Ming-Flash-Omni 与 Gemini Omni 都支持图像、音频与视频的混合生成；全模态模型开始与视频生成、世界模型融合。[cite:35](#cite-35)[cite:59](#cite-59)[cite:63](#cite-63)
3. **从“轮流问答”到“全双工主动交互”**：MiniCPM-o 4.5 的 Omni-Flow 与 Gemini 4 Live 的主动视频把交互从“用户提问—模型回答”推进到“模型持续观察并在恰当时机主动开口”。[cite:57](#cite-57)[cite:61](#cite-61)
4. **从“模型能力”到“成本与部署”**：Qwen3.8-Omni-Flash 把音频输入价格降低 98% 以上，MiniCPM-o 4.5 强调 <12GB 内存端侧运行，Gemma 3n 延续 2–3GB 内存路线；全模态能力的竞争开始包含推理成本、延迟与部署形态。[cite:32](#cite-32)[cite:55](#cite-55)[cite:57](#cite-57)


---

## 六、技术演进主线：架构、表征、训练、交互与生成

### 6.1 五种架构范式的并存与融合

全模态模型并未像文本模型那样收敛到单一 Transformer 架构，而是形成五种并行范式：

| 范式 | 核心思想 | 代表模型 | 优势 | 主要局限 |
|---|---|---|---|---|
| 模块化组合 | 预训练编码器 + LLM + 专用生成解码器 | NExT-GPT、Ming-Omni、Ming-Flash-Omni | 可复用成熟组件、训练成本低、易扩展新模态 | 表征不一致、误差级联、系统复杂 [cite:8](#cite-8)[cite:30](#cite-30)[cite:35](#cite-35) |
| 离散 token 早融合 | 所有模态量化为 token，由单一 Transformer 统一预测 | AnyGPT、Chameleon、Emu3、NExT-OMNI、Dynin-Omni | 架构统一、可任意交错、易扩展 | 量化信息损失、长序列成本高、训练稳定性难 [cite:9](#cite-9)[cite:11](#cite-11)[cite:21](#cite-21)[cite:48](#cite-48)[cite:49](#cite-49) |
| 连续扩散/流匹配混合 | 文本自回归，图像/音频用扩散或流匹配损失 | Show-o、Transfusion、Cosmos 3 | 保留连续信号质量、适合生成 | 训练目标需平衡、推理步数多 [cite:19](#cite-19)[cite:20](#cite-20)[cite:64](#cite-64) |
| Thinker–Talker 双轨/MoE | 理解与文本推理用 Thinker，流式语音用 Talker | Qwen2.5-Omni、Qwen3-Omni、Qwen3.5-Omni、LongCat-Flash-Omni | 语音与文本互不干扰、低延迟、易扩展到超大规模 | 依赖高质量语音配对数据与解码器、闭源细节多 [cite:25](#cite-25)[cite:34](#cite-34)[cite:37](#cite-37)[cite:51](#cite-51) |
| 原生统一/任意到任意 | 单一模型直接建模任意模态输入输出 | GPT-4o、Gemini 2.0、Gemini Omni、Qwen3.8-Omni、Modus | 交互自然、模态间协同最强 | 架构多不公开、训练与推理成本高、评测困难 [cite:12](#cite-12)[cite:14](#cite-14)[cite:50](#cite-50)[cite:54](#cite-54)[cite:59](#cite-59) |

这五种范式不是替代关系。以 Qwen3.5-Omni 为例，它既保留 Thinker–Talker 双轨与专用音频编码器 AuT，又使用 MoE 与统一多模态预训练；Ming-Omni 用模块化编码器与专用图像生成器，但在语言模型内部用模态路由器融合；Cosmos 3 则把混合 Transformer 与扩散/流生成结合。2026 年的前沿模型更倾向于“混合架构”：在统一注意力与共享表示的基础上，为不同模态保留必要的专用 tokenizer、编解码器与训练目标。[cite:30](#cite-30)[cite:51](#cite-51)[cite:64](#cite-64)

### 6.2 模态 tokenizer 与统一表征

全模态模型的第一道技术分水岭是“如何把连续信号变成模型可处理的 token”。

- **图像**：离散路线使用 VQ-VAE/VQGAN 类 tokenizer 把图像量化为少量视觉 token，便于与文本同构（Chameleon、Emu3）；连续路线使用 VAE 潜变量与扩散/流匹配（Transfusion、Cosmos 3）；折中方案在理解时使用连续视觉特征、生成时使用离散或潜变量。Show-o 与 Transfusion 的对比表明，连续表征可以避免量化瓶颈，但需要与语言模型损失联合训练。[cite:11](#cite-11)[cite:19](#cite-19)[cite:20](#cite-20)[cite:21](#cite-21)
- **语音与音频**：主流使用神经音频编解码器（如 Moshi 的 Mimi、Qwen3-Omni 的 RVQ 多码本）把音频压成低帧率离散 token，再由语言模型自回归预测；Qwen3.5-Omni 引入 ARIA 动态对齐文本与语音单元，以缓解文本 tokenizer 与语音 tokenizer 的编码效率差异造成的韵律不稳；Step-Audio 2 与 Qwen3-Omni 则把离散音频生成纳入语言建模或与强化学习结合。[cite:15](#cite-15)[cite:31](#cite-31)[cite:34](#cite-34)[cite:51](#cite-51)
- **音频—视觉时序**：视频与音频不是简单拼接。Qwen2.5-Omni 提出 TMRoPE，把音频与视频按时间交错排列并注入时间戳；Qwen3.5-Omni 支持 400 秒 720P 视频与 10 小时音频；OmniVinci 用 OmniAlignNet、时序嵌入分组与受限旋转时间嵌入同时建模相对与绝对时间；MiniCPM-o 4.5 的 Omni-Flow 把输入流与输出流对齐到同一时间轴；GPT-6.3 Astra 则把视频帧联合编码，以减少逐帧处理带来的 token 开销。[cite:25](#cite-25)[cite:39](#cite-39)[cite:51](#cite-51)[cite:57](#cite-57)[cite:66](#cite-66)
- **动作与其他模态**：Unified-IO 2 最早把动作纳入共享 token 空间；Cosmos 3 把动作作为物理 AI 的一等模态；NExT-OMNI 与 Dynin-Omni 探索离散流匹配/掩码扩散来统一文本、图像、视频与音频；Modus 则尝试去掉所有模态专用头与损失。[cite:10](#cite-10)[cite:48](#cite-48)[cite:49](#cite-49)[cite:50](#cite-50)[cite:64](#cite-64)

统一表征的难点在于“语义层”与“感知层”的取舍：过度离散化会损失音质、画质与细粒度时间信息；完全连续又难以让语言模型用统一的下一 token 目标学习。2024–2026 年的实践表明，纯离散与纯连续都可行但各有代价，混合方案（离散语义 token + 连续声学/视觉解码器）成为工程上最常见的选择。[cite:15](#cite-15)[cite:19](#cite-19)[cite:20](#cite-20)[cite:34](#cite-34)

### 6.3 训练范式：从阶段对齐到原生预训练

全模态模型的训练经历了从“拼接预训练模型”到“联合原生预训练”的迁移：

1. **阶段对齐 + 指令微调**：NExT-GPT 采用编码侧对齐、解码侧对齐、端到端指令微调三阶段；VITA 先用双语文本指令微调，再做多模态对齐与多模态指令微调；Ola 采用图像—文本 → 语音 → 视频的渐进对齐；LongCat-Flash-Omni 采用从简单到复杂的渐进式模态课程。这类方法降低了对全模态配对数据的依赖，但阶段之间的目标不一致可能损失模态协同。[cite:8](#cite-8)[cite:16](#cite-16)[cite:28](#cite-28)[cite:37](#cite-37)
2. **统一数据合成与指令数据**：AnyGPT 构建 108k 条 AnyInstruct-108k；OmniBench 团队构建 84.5K 条 OmniInstruct 训练样本；OmniVinci 构建 2400 万条单模态与全模态对话。这些数据把原本分离的单模态语料转化为多模态对话，是开源全模态模型快速迭代的关键。[cite:9](#cite-9)[cite:39](#cite-39)[cite:41](#cite-41)
3. **原生全模态预训练**：Qwen3-Omni、Qwen3.5-Omni、Qwen3.8-Omni 在文本、视觉、音频、视频数据上联合预训练，再用指令微调、偏好优化与推理增强；Qwen3.5-Omni 使用超过 1 亿小时音频—视觉数据，Qwen3.8 进一步把上下文扩展到 1M token。原生预训练能减少模态间“翻译”造成的损失，但成本极高，且需要防止文本能力退化。[cite:34](#cite-34)[cite:51](#cite-51)[cite:54](#cite-54)
4. **强化学习与推理**：Step-Audio 2 把推理中心强化学习用于音频理解与对话；Omni-R1 把多模态推理统一为 SFT + RL；Qwen3-Omni 与 Qwen3.5-Omni 提供 Thinking 模式，在音频、视频输入上进行显式推理；Qwen3.8 则把智能体能力从文本迁移到音频、视频任务。全模态模型正从“感知模型”变为“感知 + 推理 + 行动”的模型。[cite:31](#cite-31)[cite:34](#cite-34)[cite:47](#cite-47)[cite:51](#cite-51)[cite:54](#cite-54)[cite:57](#cite-57)

训练上的另一条主线是数据效率：OmniVinci 以 0.2T token 达到超过 Qwen2.5-Omni 1.2T token 的训练效果，说明精心的模态对齐与数据策展可以显著降低训练成本；Qwen3.5-Omni 则以 1 亿小时音视频数据换取规模与长时程能力。两条路线分别代表“效率优先”与“规模优先”，在 2026 年并存。[cite:39](#cite-39)[cite:51](#cite-51)

### 6.4 实时交互与全双工

“响应快”是全模态体验的核心指标，也是 2024–2026 年工程创新最密集的领域之一：

| 模型/系统 | 时间 | 关键指标 | 机制 |
|---|---|---|---|
| GPT-4o | 2024-05 | 音频响应最快 232ms、平均 320ms | 原生端到端多模态模型；语音 alpha [cite:12](#cite-12) |
| Moshi | 2024-09 | 理论延迟 160ms、实际约 200ms | 双流全双工；Mimi codec；Inner Monologue [cite:15](#cite-15) |
| LLaMA-Omni | 2024-09 | 最低约 226ms | 语音编码器 + 适配器 + LLM + 流式语音解码器 [cite:17](#cite-17) |
| Qwen3-Omni | 2025-09 | 冷启动理论首包 234ms | 分块预填充、多码本 Talker、因果卷积声码器 [cite:34](#cite-34) |
| MiniCPM-o 4.5 | 2026-04 | 实时全双工；端侧 <12GB 内存 | Omni-Flow 时间轴对齐；同时看/听/说；主动行为 [cite:57](#cite-57) |
| Gemini 4 Live | 2026-12 | 首包音频延迟较 3.8 Live 降低 3 倍以上 | 实时音频模型；可调思考档位；主动视频 [cite:61](#cite-61)[cite:62](#cite-62) |

实现低延迟的关键技术包括：分块预填充（chunked prefilling）让音频与视觉编码器按时间块输出，模型不必等待完整输入；流式语音解码把语音生成拆成多码本并行预测，避免逐帧扩散的高开销；全双工架构让模型在说话的同时持续监听，无需依赖固定轮次；语义打断与主动行为则要求模型识别“用户是否在打断/场景是否变化”，把对话管理纳入模型而非外部 VAD。MiniCPM-o 4.5 与 Gemini 4 Live 的出现表明，实时交互的竞争已从“延迟数字”扩展到“主动性与自然度”。[cite:15](#cite-15)[cite:34](#cite-34)[cite:57](#cite-57)[cite:61](#cite-61)

### 6.5 从“理解 + 语音”到任意模态生成

若以输出模态划分，全模态模型可分为三个层次：

| 层次 | 输出模态 | 代表模型 | 时间 |
|---|---|---|---|
| 全模态理解 | 文本 | Gemma 3n、Ola、OmniVinci、Seed2.0 Lite、GPT-6.3 Astra | 2024–2026 |
| 全模态理解 + 语音/音频生成 | 文本、语音/音频 | Qwen2.5-Omni、Qwen3-Omni、Qwen3.5/3.8-Omni、Baichuan-Omni-1.5、Step-Audio 2、MiniCPM-o 4.5、Gemini 4 Live | 2025–2026 |
| 任意模态生成（含图像/视频/动作） | 文本、语音、图像、视频、动作 | GPT-4o（图像生成 2025 补齐）、Gemini 2.0、Ming-Omni、Ming-Flash-Omni、Gemini Omni、Cosmos 3 | 2024–2026 |

可以看到，数量最多的是中间层：2025–2026 年绝大多数开源“omni”模型只生成文本与语音。真正的任意模态生成集中在少数闭源产品（GPT-4o、Gemini 2.0/Omni）与模块化开源模型（Ming-Omni、Ming-Flash-Omni）以及世界模型（Cosmos 3）。造成这一分层的原因包括：图像/视频/音频生成需要高质量的生成解码器与大算力；语音与文本共享语言先验，较容易统一；图像与视频生成与对话理解在目标函数、数据分布和评估标准上差异大。[cite:12](#cite-12)[cite:14](#cite-14)[cite:30](#cite-30)[cite:35](#cite-35)[cite:59](#cite-59)[cite:63](#cite-63)

2026 年 Gemini Omni 与 Cosmos 3 的出现说明生成层正在被补齐：Gemini Omni 从文本/图像/音频/视频输入生成视频，Cosmos 3 进一步生成环境音与动作。未来“omni”可能分化为两种产品：以对话和语音为主的“全模态助手”，以及以视频、音频、动作为输出的“全模态创作/世界模型”。[cite:59](#cite-59)[cite:63](#cite-63)[cite:64](#cite-64)

### 6.6 规模、效率与部署分层

全模态模型的参数规模在 2025–2026 年呈现“两端拉伸”：

- **超大规模**：LongCat-Flash-Omni 560B 总参/27B 激活（2025-10）；Ming-Flash-Omni 100B/6.1B（2025-10）；Qwen3.5-Omni 扩展至数千亿参数（2026-04）；Qwen3.8-Omni-Flash 基于 Qwen3.8-Next 稀疏 MoE，1M 上下文（2026-09）。这些模型追求长时程音视频理解、复杂推理与生成质量。[cite:35](#cite-35)[cite:37](#cite-37)[cite:51](#cite-51)[cite:54](#cite-54)
- **中等规模**：Qwen3-Omni 30B-A3B、Qwen2.5-Omni 7B、MiniCPM-o 4.5 9B、OmniVinci 9B；通过 MoE、量化、流式优化在质量与成本之间取平衡，是开源生态的主力。[cite:25](#cite-25)[cite:34](#cite-34)[cite:39](#cite-39)[cite:57](#cite-57)
- **端侧小模型**：Gemma 3n E2B/E4B 以 2GB/3GB 内存运行；MiniCPM-o 4.5 可在 <12GB 内存设备上做实时全双工；它们放弃部分语音输出与生成能力，换取隐私、离线与低延迟。[cite:32](#cite-32)[cite:33](#cite-33)[cite:57](#cite-57)

成本侧的变化同样明显：Qwen3.8-Omni-Flash 把音频输入每小时价格降低 98% 以上、音视频输入降低 93% 以上；Qwen3.5-Omni 支持 256k 上下文与 10 小时音频；LongCat-Flash-Omni 用模态解耦并行把多模态训练吞吐保持在纯文本训练的 90% 以上。这些数字说明全模态模型的竞争已经从“能不能做”转向“单位 token/小时的成本、延迟与吞吐”。[cite:37](#cite-37)[cite:51](#cite-51)[cite:55](#cite-55)[cite:56](#cite-56)

部署生态也在成熟：vLLM-Omni 把 vLLM 的推理与服务能力扩展到文本、图像、音频、视频与动作数据；OpenAI、Google、阿里云、蚂蚁、美团、OpenBMB 等同时提供 API 与开放权重；Gemini 4 Live 把模型接入智能眼镜，Gemini Omni 接入 YouTube Shorts 与 Flow，Qwen3.8 配套 Qwen-Live-Harness 与 Qwen-MM-Plugins。全模态模型开始形成“模型—API—硬件—工作流”的完整链路。[cite:55](#cite-55)[cite:59](#cite-59)[cite:61](#cite-61)[cite:68](#cite-68)


---

## 七、模型全景、产业格局与评测体系

### 7.1 主要机构与模型谱系

截至 2026 年 12 月，全模态模型形成“美国闭源前沿 + 中国开源/闭源并进 + 欧洲/开源社区特色模型”的格局：

| 机构 | 主要模型/产品 | 时间 | 定位与特点 |
|---|---|---|---|
| OpenAI | GPT-4o、4o Image Generation、GPT-6.3 Astra | 2024–2026 | GPT-4o 定义实时全模态交互；4o Image Generation 补齐原生图像生成；GPT-6.3 Astra 强化原生音频/视频感知与推理 [cite:12](#cite-12)[cite:13](#cite-13)[cite:66](#cite-66) |
| Google | Gemini 2.0、Gemma 3n、Gemini Omni、Gemini 4 Live/Live Translate | 2024–2026 | 原生图像/TTS 输出；端侧 Gemma；任意输入生成视频；实时语音/翻译与主动视频 [cite:14](#cite-14)[cite:32](#cite-32)[cite:59](#cite-59)[cite:61](#cite-61) |
| 阿里通义（Qwen） | Qwen2.5-Omni、Qwen3-Omni、Qwen3.5-Omni、Qwen3.8-Omni-Flash | 2025–2026 | 开源全模态主力；Thinker–Talker、MoE、流式语音；从理解到生产力智能体 [cite:25](#cite-25)[cite:34](#cite-34)[cite:51](#cite-51)[cite:54](#cite-54) |
| 蚂蚁 Inclusion AI | Ming-Omni、Ming-Flash-Omni | 2025 | 模块化统一理解 + 语音/图像生成；100B 级稀疏 MoE [cite:30](#cite-30)[cite:35](#cite-35) |
| 美团 LongCat | LongCat-Flash-Omni | 2025 | 560B 开源全模态；实时音视频交互；ScMoE [cite:37](#cite-37)[cite:38](#cite-38) |
| 字节跳动 Seed | Seed2.0 Lite | 2026 | Seed 系列首个全模态理解模型；音画联合推理；Agent/Coding/GUI [cite:65](#cite-65) |
| 百川智能 | Baichuan-Omni-1.5 | 2025 | 全模态理解 + 端到端音频生成；500B 数据；音频 tokenizer [cite:29](#cite-29) |
| 阶跃星辰 | Step-Audio 2 | 2025 | 音频理解与语音对话；潜在音频编码器 + RL [cite:31](#cite-31) |
| OpenBMB | MiniCPM-o 4.5 | 2026 | 9B 端侧全双工；Omni-Flow；主动交互 [cite:57](#cite-57)[cite:58](#cite-58) |
| NVIDIA | OmniVinci、Cosmos 3 | 2025–2026 | 数据高效全模态理解；开放全模态世界模型与动作生成 [cite:39](#cite-39)[cite:63](#cite-63) |
| Kyutai | Moshi | 2024 | 语音—文本全双工实时对话 [cite:15](#cite-15) |
| 腾讯优图等 | VITA | 2024 | 开源全模态交互；免唤醒、可打断 [cite:16](#cite-16) |

可以看出，2025 年后中国团队在开源全模态“理解 + 语音”方向占据主导，Google 与 OpenAI 则把重点放在闭源实时交互、创作与前沿推理；NVIDIA 从硬件与物理 AI 侧切入，把全模态与动作、世界模型结合。[cite:37](#cite-37)[cite:51](#cite-51)[cite:59](#cite-59)[cite:63](#cite-63)[cite:66](#cite-66)

### 7.2 代表模型能力矩阵

| 模型 | 时间 | 输入模态 | 输出模态 | 参数/架构 | 开放性 |
|---|---|---|---|---|---|
| GPT-4o | 2024-05 | 文本/音频/图像/视频 | 文本/音频/图像 | 未公开；原生端到端 | 闭源 API/产品 [cite:12](#cite-12) |
| Gemini 2.0 Flash | 2024-12 | 文本/图像/音频/视频 | 文本/图像/TTS 音频 | 未公开；原生多模态输出 | 闭源 API [cite:14](#cite-14) |
| Qwen2.5-Omni-7B | 2025-03 | 文本/图像/音频/视频 | 文本/语音 | 7B；Thinker–Talker | 开放权重 [cite:25](#cite-25)[cite:27](#cite-27) |
| Ming-Omni | 2025-06 | 图像/文本/音频/视频 | 文本/语音/图像 | 专用编码器 + Ling MoE + 专用生成器 | 开源 [cite:30](#cite-30) |
| Gemma 3n E2B/E4B | 2025-06 | 图像/音频/视频/文本 | 文本 | 有效 2B/4B；原始 5B/8B；端侧 | 开放权重 [cite:32](#cite-32)[cite:33](#cite-33) |
| Qwen3-Omni-30B-A3B | 2025-09 | 文本/图像/音频/视频 | 文本/语音 | Thinker 30B-A3B + Talker 3B-A0.3B | Apache 2.0 [cite:34](#cite-34) |
| Ming-Flash-Omni | 2025-10 | 图像/文本/音频/视频 | 文本/语音/音频/图像 | 100B 总参 / 6.1B 激活 | 开源 [cite:35](#cite-35) |
| LongCat-Flash-Omni | 2025-10 | 文本/图像/音频/视频 | 文本/语音 | 560B 总参 / 27B 激活；ScMoE | 开源 [cite:37](#cite-37)[cite:38](#cite-38) |
| Qwen3.5-Omni Plus/Flash | 2026-03/04 | 文本/图像/音频/视频 | 文本/语音 | 数千亿参数；256k 上下文；混合注意力 MoE | API（Plus/Flash） [cite:51](#cite-51)[cite:53](#cite-53) |
| MiniCPM-o 4.5 | 2026-04 | 视频/音频/图像/文本 | 文本/语音 | 9B；Omni-Flow；端侧 <12GB 内存 | 开源 [cite:57](#cite-57)[cite:58](#cite-58) |
| Seed2.0 Lite | 2026-04 | 视频/图像/音频/文本 | 文本 | 未公开 | 商业 [cite:65](#cite-65) |
| Gemini Omni Flash | 2026-05 | 图像/音频/视频/文本 | 视频（规划中图像/音频） | 未公开 | 闭源产品/API [cite:59](#cite-59)[cite:60](#cite-60) |
| Cosmos 3 | 2026-06 | 文本/图像/视频/动作等 | 文本/图像/视频/环境音/动作 | mixture-of-transformers；开放 | 开放 [cite:63](#cite-63)[cite:64](#cite-64) |
| Qwen3.8-Omni-Flash | 2026-09 | 文本/图像/音频/视频 | 文本/语音 | Qwen3.8-Next 稀疏 MoE；1M 上下文 | API [cite:54](#cite-54)[cite:55](#cite-55) |
| Gemini 4 Live / Translate | 2026-12 | 音频/视频/文本/屏幕 | 语音/文本 | 未公开；实时音频模型 | 闭源 API/产品 [cite:61](#cite-61)[cite:62](#cite-62) |
| GPT-6.3 Astra | 2026-12 | 文本/图像/音频/视频 | 文本 | 未公开 | 闭源 API/产品 [cite:66](#cite-66) |

矩阵清晰显示：**开源侧集中在“多模态输入 + 文本/语音输出”，闭源侧在“多模态输入 + 图像/视频/音频输出”与“超低延迟”上领先；真正的任意到任意生成仍以闭源产品、模块化开源模型（Ming 系列）与开放世界模型（Cosmos 3）为主。** 参数规模从 2B 级端侧到 560B 级 MoE 跨越两个数量级，部署场景覆盖手机、眼镜、云端 API 与机器人。[cite:32](#cite-32)[cite:37](#cite-37)[cite:57](#cite-57)[cite:59](#cite-59)[cite:63](#cite-63)[cite:66](#cite-66)

### 7.3 三条竞争路线

1. **实时助手路线**：以 GPT-4o、GPT-6.3 Astra、Gemini 4 Live、Qwen-Omni、MiniCPM-o 为代表，核心指标是低延迟、自然语音、可打断、视觉理解与工具调用。竞争焦点从“能否对话”转向“是否全双工、是否主动、能否在端侧运行”。[cite:12](#cite-12)[cite:57](#cite-57)[cite:61](#cite-61)[cite:66](#cite-66)
2. **任意模态创作路线**：以 Gemini Omni、Ming-Omni/Ming-Flash-Omni、Cosmos 3 为代表，核心是让模型输出图像、视频、音频或动作，进入内容创作、广告、短视频、游戏与影视工作流。该路线对生成质量、一致性、物理合理性与版权合规的要求远高于纯理解。[cite:30](#cite-30)[cite:35](#cite-35)[cite:59](#cite-59)[cite:63](#cite-63)
3. **全模态智能体路线**：以 Qwen3.5/3.8-Omni、Seed2.0 Lite、OmniGAIA 的 OmniAtlas 为代表，模型不仅理解多模态输入，还要规划任务、调用搜索/代码/外部工具、在长时程任务中执行并交付结果。该路线的竞争点在于长上下文（1M token）、工具使用、跨模态记忆与错误恢复。[cite:45](#cite-45)[cite:51](#cite-51)[cite:54](#cite-54)[cite:65](#cite-65)

三条路线并非互斥：Gemini 4 Live 既属于实时助手也可作为智能体接口；Qwen3.8-Omni-Flash 既能实时交互也能完成视频创作；Cosmos 3 同时服务创作与机器人策略。2026 年的趋势是“全模态能力”成为三条路线的公共底座。[cite:54](#cite-54)[cite:61](#cite-61)[cite:63](#cite-63)

### 7.4 应用场景与部署

- **实时翻译与跨语言沟通**：Gemini 4 Live Translate 支持 70 多种语言，启动延迟降至 2 秒以内；Gemini 4 Live 提供 2000 多种音色与本地口音；Qwen3.8-Omni 支持 74 个语种与 39 种中文方言的语音识别。这些能力直接服务旅行、会议、客服与无障碍交流。[cite:55](#cite-55)[cite:61](#cite-61)[cite:62](#cite-62)
- **智能眼镜与可穿戴**：Gemini 4 Live 于 2026 年 12 月 10 日随 Google 智能眼镜推出，支持实时视觉理解、主动视频与语音对话；MiniCPM-o 4.5 以 <12GB 内存端侧运行，目标类似“随身全模态助手”；Gemma 3n 以 2–3GB 内存面向手机/平板/笔记本。[cite:32](#cite-32)[cite:57](#cite-57)[cite:61](#cite-61)
- **无障碍**：Google 与 Aira 合作测试主动视频原型，帮助盲人及低视力用户实时理解周围环境；Gemini 4 Live 在场景变化时主动描述，而不需要用户反复提问。[cite:61](#cite-61)
- **内容创作**：Gemini Omni Flash 接入 Gemini 应用、Google Flow、YouTube Shorts 与 YouTube Create，支持对话式视频编辑、风格/动作迁移与多轮场景延续；Ming-Flash-Omni 支持图像生成/编辑、语音/音乐联合生成；Cosmos 3 面向物理 AI 合成数据与策略模型。[cite:35](#cite-35)[cite:59](#cite-59)[cite:60](#cite-60)[cite:63](#cite-63)
- **机器人与工业**：OmniVinci 展示机器人、医疗、智能工厂应用；Cosmos 3 把动作生成与物理仿真结合，用于具身智能训练与评估；Qwen3.8 的视频/音频工具可服务工业质检、长视频分析等。[cite:39](#cite-39)[cite:54](#cite-54)[cite:63](#cite-63)[cite:64](#cite-64)
- **推理与服务基础设施**：vLLM-Omni 扩展 vLLM 以支持文本、图像、音频、视频与动作数据的推理服务；阿里云、Ant Ling、OpenBMB 等提供 API 或开源部署方案；端侧模型与云 API 形成分层。全模态能力的交付方式正在从“单模型演示”转向“模型 + 工具 + 硬件”的系统工程。[cite:36](#cite-36)[cite:58](#cite-58)[cite:68](#cite-68)

### 7.5 评测体系

全模态评测在 2024–2026 年快速演化，从“三模态理解”扩展到“音画联合推理、任何到任何生成、智能体任务与模态成熟度”：

| 基准 | 时间 | 模态与规模 | 评测重点 | 关键发现/局限 |
|---|---|---|---|---|
| OmniBench | 2024-09（NeurIPS 2025） | 图像 + 音频 + 文本；1,142 道问答，8 类任务 | 三模态互补理解与推理 | 开源全模态模型在指令遵循与推理上明显不足；多数基线低于 50%；提供 84.5K OmniInstruct 训练数据 [cite:41](#cite-41) |
| WorldSense | 2025-02（ICLR 2026） | 音频 + 视频 + 文本；1,662 段同步音视频、3,172 道选择题、26 类任务、8 大领域 | 真实世界音画联合理解 | 强调音视频强耦合，去掉任一模态即无法作答；80 名专家标注 [cite:42](#cite-42) |
| OmniVideoBench | 2025-10（ICLR 2026） | 音频 + 视频 + 文本；628 段视频（数秒至 30 分钟）、1,000 道 QA、13 类题型 | 音画协同推理、时序推理、因果与总结 | 模型与人类推理仍有显著差距；开源模型落后于闭源 [cite:43](#cite-43) |
| FysicsWorld | 2025-12 | 图像/视频/音频/文本双向输入输出；16 类任务、3,268 个样本、40+ 来源 | 任意到任意理解、生成与推理 | 首个覆盖双向输入输出的全模态基准；评测 30+ 基线，暴露生成与推理差距 [cite:44](#cite-44) |
| OmniGAIA | 2026-02 | 视频/音频/图像 + 文本；多跳查询、多轮工具调用 | 原生全模态智能体 | 以全模态事件图合成任务，要求跨模态推理与外部工具；提出 OmniAtlas 智能体 [cite:45](#cite-45) |
| Modality Maturity Index (MMI) | 2026-08 | 文本/图像/音频/视频/文档；893 道题，最多三模态组合输入与输出 | 任意模态输出与多模态组合能力 | Modality Presence Score 仅 15.6（Claude Opus 4.6）至 34.9（GPT-5.4）；LLM 评审与人类一致率 70.8% [cite:46](#cite-46) |

从表中可见三个转向：第一，从“单模态能力拼接”转向“模态互补不可或缺”的任务设计（WorldSense、OmniBench 要求在缺少任一模态时无法作答）；第二，从“文本输出”转向“多模态输出与生成”（FysicsWorld、MMI）；第三，从“静态问答”转向“智能体工具使用”（OmniGAIA）。OmniBench 与 OmniVideoBench 都指出开源与闭源、模型与人类之间存在明显差距；MMI 更直接地揭示：即使前沿模型在理解上得分较高，它们在“实际输出所要求的模态”上仍经常缺席，最高 MPS 仅 34.9。[cite:41](#cite-41)[cite:43](#cite-43)[cite:44](#cite-44)[cite:45](#cite-45)[cite:46](#cite-46)

### 7.6 评测与厂商口径的解读

2025–2026 年，全模态模型发布普遍伴随大量“SOTA”声明：Qwen3-Omni 称在 36 项音频/音视频基准中取得 32 项开源 SOTA 与 22 项整体 SOTA；Qwen3.5-Omni 称在 215 项子任务中超过 Gemini-3.1 Pro；Ming-Flash-Omni 称视觉语言理解整体与 Gemini 2.5 Pro 相当；MiniCPM-o 4.5 称全模态理解超过 Qwen3-Omni-30B-A3B；Gemini Omni 与 Cosmos 3 强调物理一致性与开放世界模型能力。[cite:34](#cite-34)[cite:35](#cite-35)[cite:51](#cite-51)[cite:57](#cite-57)[cite:59](#cite-59)[cite:63](#cite-63)

这些声明多来自厂商自评报告，评测集、提示、思维链设置与基线版本各不相同，不能直接横向比较。例如 Qwen3.5-Omni 报告强调其与 Gemini-3.1 Pro 在“无思考设置”下的对比；Ming-Flash-Omni 的 Gemini 2.5 Pro 对比使用的是特定视觉语言基准；MiniCPM-o 4.5 的对比对象是 Qwen3-Omni-30B-A3B。独立第三方评测（如 MMI、OmniVideoBench、FysicsWorld）往往显示更保守的结论：模型在真实多模态组合、输出模态完整性与人类级推理上仍有明显距离。[cite:35](#cite-35)[cite:46](#cite-46)[cite:51](#cite-51)[cite:57](#cite-57)

因此，阅读全模态模型发布材料时应区分三类证据：一是经过同行评审或独立复现的论文/榜单；二是厂商技术报告中的自评结果；三是产品宣传中的定性描述。前两类中也要区分“开源 SOTA”与“整体 SOTA”、“文本输出”与“多模态输出”、“单模态平均”与“音画联合任务”。这一方法论问题本身已成为全模态研究的一部分——MMI 的作者即指出，现有评测几乎都集中在双模态理解，缺少对输出模态的检验。[cite:24](#cite-24)[cite:46](#cite-46)


---

## 八、局限、风险与治理

### 8.1 模态能力不均衡与“输出端缺口”

全模态模型最突出的现实局限是模态间能力不均衡。理解侧，图像与文本的能力通常最强，音频与视频次之，长时程音画联合推理最弱；OmniBench 发现多数基线在三模态任务上低于 50%，即使把图像或音频替换为文本描述，模型仍表现不佳，说明模型没有真正建立跨模态一致上下文。[cite:41](#cite-41) OmniVideoBench 进一步显示，模型在数秒到 30 分钟的视频上，音画协同、时序推理与因果推断仍显著落后于人类，开源模型与闭源模型之间也存在明显差距。[cite:43](#cite-43)

输出侧的缺口更直接：MMI 的 Modality Presence Score 在五个前沿模型上仅 15.6 至 34.9，意味着大量回答根本没有生成题目要求的输出模态；即使模型“看懂”了图像与音频，也无法按用户要求输出图像、音频或视频组合。[cite:46](#cite-46) 这与 2025–2026 年模型供给结构一致：多数开源 omni 模型只输出文本与语音，图像/视频/音频生成由独立模型或少数闭源产品承担。[cite:12](#cite-12)[cite:30](#cite-30)[cite:59](#cite-59)

此外，加入多模态能力可能导致文本能力退化（“模态税”）。Qwen3-Omni 与 Qwen3.5-Omni 均把“相对同规模单模态模型不退化”作为核心目标；Qwen3.8 强调在 1M 上下文下保持与同规模纯文本模型可比的文本性能；Seed2.0 Lite 与 GPT-6.3 Astra 也把多模态理解与文本/推理能力同时作为升级重点。这些厂商声明说明“能力守恒”仍是工程难题，但公开的独立验证有限。[cite:34](#cite-34)[cite:51](#cite-51)[cite:54](#cite-54)[cite:65](#cite-65)[cite:66](#cite-66)

### 8.2 幻觉、时序与多模态冲突

全模态模型面对的幻觉比纯文本更复杂：模型可能“听到”不存在的背景声、把画面中的动作归因给错误的声音、在长视频中丢失时间顺序、或在多轮编辑中遗忘之前的视觉上下文。OmniVideoBench 的逐步推理标注与 WorldSense 的强耦合音视频任务都表明，现有模型在需要同时利用声学与视觉证据的题目上容易依赖单一模态先验。[cite:42](#cite-42)[cite:43](#cite-43)

长上下文并不能自动解决时序问题。Qwen3.5-Omni 支持 10 小时音频与 400 秒 720P 视频，Qwen3.8-Omni 把单条音视频扩展到约 1 小时并支持 1M token，GPT-6.3 Astra 则主动选择“重看高帧率片段/重听对话”来弥补细节；这些机制说明长时程理解依赖“检索与重访”而非单纯扩大窗口。[cite:51](#cite-51)[cite:54](#cite-54)[cite:66](#cite-66) 但在多轮、多说话人、重叠语音与突发事件场景下，模型仍可能产生时间错位与跨模态幻觉；现有基准对多轮一致性与长时程错误的覆盖仍然有限。[cite:42](#cite-42)[cite:43](#cite-43)

### 8.3 主动交互与隐私边界

全模态模型越来越“常开”：Gemini 4 Live 的主动视频可以分析实时摄像头或屏幕画面，并在场景变化时主动开口；MiniCPM-o 4.5 可在端侧持续看、听并主动提醒；Gemini Omni 把视频编辑带入消费级短视频创作；智能眼镜把摄像头与语音助手带入公共与私人空间。[cite:57](#cite-57)[cite:59](#cite-59)[cite:61](#cite-61)

主动式全模态带来两类风险：一类是隐私，包括持续录制、环境中的第三方未同意被拍摄/识音、屏幕内容被模型读取、端侧缓存与云端上传的边界不清；另一类是“过度打扰”与“错误主动”，模型在不确定的场景中主动提醒或评论，可能干扰用户或泄露敏感信息。Gemini 4 Live 把主动视频设为 Google AI Studio 的开关与 Gemini Live API 预览，并强调需用户主动开启；Aira 的无障碍原型也在受控测试中运行，这些设计说明书厂商已意识到风险，但行业尚无统一的“主动式 AI”隐私标准。[cite:61](#cite-61)

### 8.4 声音复刻、视频编辑与深度伪造

全模态模型让“伪造”从文本、图像扩展到声音与视频。Gemini 4 Live 向 Tier 3 开发者提供自定义声音复刻，但要求口头同意验证与安全护栏；Gemini Omni 目前仅允许用户通过 Avatars 使用自己的声音创建数字形象，对用他人声音修改视频语音内容仍在测试；所有 Gemini Omni 生成视频带有 SynthID 水印，并可通过 Gemini 应用、Chrome 与 Google 搜索验证。[cite:59](#cite-59)[cite:61](#cite-61)

这些措施覆盖了“生成端标识”和“声音同意”，但难以覆盖全部风险：模型可以被用于制作逼真的诈骗语音、假新闻视频、名人代言与政治深度伪造；开源模型的权重一旦发布，水印与使用条款难以强制执行；视频对话式编辑可以逐帧修改真实素材，取证难度高于静态图像。[cite:59](#cite-59)[cite:61](#cite-61) 欧盟《人工智能法》第 50 条要求生成式 AI 的提供者以机器可读方式标记 AI 生成内容，部署者需披露深度伪造；欧盟委员会于 2026 年 7 月 31 日宣布扩大实施相关透明度规则，要求交互式 AI 告知用户其对象为 AI，AI 生成或修改的图像、视频、音频须标识并带有机器可读标记。[cite:69](#cite-69)[cite:70](#cite-70) 技术标识、平台审核与法律责任的组合，仍将是未来数年的治理主线。

### 8.5 数据、版权与许可证

全模态模型的训练数据横跨文本、图像、音频、视频与动作。Qwen3.5-Omni 使用超过 1 亿小时音频—视觉数据；Baichuan-Omni-1.5 构建约 500B 高质量数据；OmniVinci 构建 2400 万条对话；AnyGPT、OmniBench 等合成多模态指令数据。这些数据的来源、授权与隐私合规在论文中往往只作概述，外界难以逐项核查。音频与视频还涉及表演者权、音乐版权、肖像权与场地拍摄许可，比图文数据的权利链条更复杂。[cite:9](#cite-9)[cite:29](#cite-29)[cite:39](#cite-39)[cite:41](#cite-41)[cite:51](#cite-51)

许可证方面，开放权重并不等于同等自由：Qwen3-Omni 采用 Apache 2.0；Gemma 3n 受 Gemma 使用条款约束；Ming、LongCat、MiniCPM-o 等各有自己的开放条款；部分模型仅开放推理权重而不开放训练数据与代码。企业采用时需要逐模型核对许可证、商业使用限制、归属义务与再分发条款。[cite:30](#cite-30)[cite:32](#cite-32)[cite:34](#cite-34)[cite:37](#cite-37)[cite:57](#cite-57)

### 8.6 计算成本与可持续性

全模态模型的训练与推理成本远高于同规模文本模型：LongCat-Flash-Omni 总参 560B、Ming-Flash-Omni 100B、Qwen3.5-Omni 数千亿参数；视频与长音频的 token 数量随秒数增长，Qwen3.8-Omni 的 1M 上下文与 1 小时音视频输入对显存与吞吐提出更高要求；实时全双工需要持续推理，端侧设备则受内存与功耗约束（Gemma 3n 2–3GB、MiniCPM-o 4.5 <12GB）。[cite:32](#cite-32)[cite:35](#cite-35)[cite:37](#cite-37)[cite:51](#cite-51)[cite:54](#cite-54)[cite:57](#cite-57)

降本手段包括：MoE 稀疏激活（560B/27B、100B/6.1B、30B-A3B）、量化与蒸馏、分块流式处理、模态解耦并行训练、API 价格下降（Qwen3.8 音频输入价格降低 98% 以上）。但价格下降也可能带来使用量激增与能耗反弹；全模态模型的碳足迹、数据中心水耗与端侧电池消耗尚无统一披露标准，是可持续性评估的空白。[cite:35](#cite-35)[cite:37](#cite-37)[cite:55](#cite-55)

### 8.7 评测治理的缺口

全模态评测面临四重缺口：

1. **基准覆盖不全**：OmniBench、WorldSense、OmniVideoBench 以理解为主，输出为文本；FysicsWorld 与 MMI 开始评估多模态输出，但规模与任务覆盖仍有限；OmniGAIA 关注智能体，但工具与任务分布受构建方式影响。[cite:41](#cite-41)[cite:42](#cite-42)[cite:43](#cite-43)[cite:44](#cite-44)[cite:45](#cite-45)[cite:46](#cite-46)
2. **评测本身不可靠**：MMI 发现 LLM 评审与人类评审的一致率仅 70.8%，说明用大模型给多模态输出打分会引入显著噪声；人工评测成本高，难以覆盖快速迭代的模型版本。[cite:46](#cite-46)
3. **厂商自评占主导**：多数 2025–2026 年模型发布以厂商技术报告为准，第三方独立复现滞后；模型版本、提示模板与基线更新导致历史分数不可比。[cite:24](#cite-24)[cite:34](#cite-34)[cite:51](#cite-51)
4. **安全评测缺位**：现有基准主要测能力，少测幻觉、隐私泄露、声音克隆滥用、视频编辑恶意使用与跨模态越狱；全模态安全尚未形成类似文本安全的对齐与红队规范。[cite:59](#cite-59)[cite:61](#cite-61)[cite:69](#cite-69)

这些缺口使“排行榜上的全模态 SOTA”与“真实场景可靠可用”之间仍存在距离。对于研究与产品决策，更稳妥的做法是把独立基准、厂商技术报告、真实场景评测与安全评估分开看，并明确模型版本、输入模态与输出模态口径。[cite:24](#cite-24)[cite:42](#cite-42)[cite:46](#cite-46)


---

## 九、主要结论与展望

### 9.1 主要结论

**第一，Omni 全模态模型的发展可以概括为“从模态对齐到任意交互，再到任意生成与行动”三个阶段。** 2017–2023 年的 CLIP、Flamingo、BLIP-2、ImageBind、Whisper、AudioLM、SpeechGPT 解决了跨模态表征与语音生成的基础问题；2023–2024 年的 NExT-GPT、AnyGPT、Unified-IO 2、Chameleon 完成 any-to-any 原型；2024 年 GPT-4o 把实时全模态交互产品化；2025 年 Qwen-Omni、Ming、LongCat、Gemma 3n、MiniCPM-o 把全模态理解与语音输出开源化、规模化和端侧化；2026 年 Gemini Omni、Cosmos 3、Qwen3.8-Omni、MiniCPM-o 4.5、Gemini 4 Live 与 GPT-6.3 Astra 则把“omni”扩展到创作、世界模型、生产力智能体、全双工与原生音视频感知。[cite:1](#cite-1)[cite:8](#cite-8)[cite:9](#cite-9)[cite:12](#cite-12)[cite:25](#cite-25)[cite:34](#cite-34)[cite:54](#cite-54)[cite:59](#cite-59)[cite:63](#cite-63)[cite:66](#cite-66)

**第二，技术上没有单一“终极架构”，而是多范式并存并逐渐融合。** 模块化组合（NExT-GPT、Ming 系列）以低训练成本换取多模态生成能力；离散 token 早融合（AnyGPT、Chameleon、Emu3、NExT-OMNI、Dynin-Omni）提供最彻底的统一性；连续扩散/流匹配混合（Show-o、Transfusion、Cosmos 3）保留高质量生成；Thinker–Talker 双轨与 MoE（Qwen-Omni、LongCat）成为开源实时语音的主流。2026 年的前沿模型普遍采用混合方案：在共享注意力与统一表示的基础上保留模态专用 tokenizer、解码器与训练目标。[cite:8](#cite-8)[cite:9](#cite-9)[cite:11](#cite-11)[cite:19](#cite-19)[cite:20](#cite-20)[cite:30](#cite-30)[cite:34](#cite-34)[cite:48](#cite-48)[cite:49](#cite-49)[cite:50](#cite-50)[cite:64](#cite-64)

**第三，输出侧而非输入侧决定“全模态”的成色。** 2025–2026 年绝大多数开源 omni 模型输出文本与语音，真正的图像/视频/音频/动作生成仍集中在 GPT-4o、Gemini 2.0/Omni、Ming 系列与 Cosmos 3 等少数模型。MMI 的 MPS 仅 15.6–34.9，说明“能理解多种模态”与“能生成多种模态”之间仍有巨大鸿沟；FysicsWorld 与 MMI 把评测从“文本输出理解”推向“任意模态输出”，是未来两年最重要的评测方向。[cite:12](#cite-12)[cite:14](#cite-14)[cite:30](#cite-30)[cite:44](#cite-44)[cite:46](#cite-46)[cite:59](#cite-59)[cite:63](#cite-63)

**第四，开源生态由中国团队与 NVIDIA 主导，形成“端侧—中规模—超大规模”的分层。** Qwen3-Omni（30B-A3B，Apache 2.0）、LongCat-Flash-Omni（560B/27B）、Ming-Flash-Omni（100B/6.1B）、MiniCPM-o 4.5（9B，端侧全双工）、Gemma 3n（2–3GB 内存）、OmniVinci（9B，数据高效）覆盖了从手机到云端的完整谱系；Qwen3.8-Omni-Flash 把 API 音频输入价格降低 98% 以上，说明成本下降正在加速全模态能力的普及。[cite:32](#cite-32)[cite:34](#cite-34)[cite:35](#cite-35)[cite:37](#cite-37)[cite:39](#cite-39)[cite:57](#cite-57)[cite:55](#cite-55)

**第五，评测、隐私与治理是落地的关键约束。** OmniBench 与 OmniVideoBench 显示音画联合推理仍远低于人类；MMI 显示多模态输出严重缺失；厂商自评与独立评测之间差距明显。声音复刻、主动视频、视频对话式编辑与常开传感器使隐私与深度伪造风险上升；Gemini 的 SynthID、语音同意校验与欧盟 AI Act 第 50 条透明度规则是当前主要应对措施，但行业统一标准尚未形成。[cite:41](#cite-41)[cite:43](#cite-43)[cite:46](#cite-46)[cite:59](#cite-59)[cite:61](#cite-61)[cite:69](#cite-69)[cite:70](#cite-70)

### 9.2 趋势判断

- **从“全模态模型”到“全模态智能体”**：模型不再只回答单个问题，而是在长时程任务中调用搜索、代码、视频/音频工具并交付结果。Qwen3.5/3.8-Omni 的 WebSearch/FunctionCall 与 Qwen-MM-Plugins、Qwen-Live-Harness，Seed2.0 Lite 的 Agent/Coding/GUI 升级，以及 OmniGAIA 的 OmniAtlas 都指向这一方向。[cite:45](#cite-45)[cite:51](#cite-51)[cite:54](#cite-54)[cite:65](#cite-65)
- **从“轮流问答”到“全双工主动交互”**：MiniCPM-o 4.5 的 Omni-Flow 与 Gemini 4 Live 的主动视频证明，“同时看/听/说 + 主动提醒”将取代部分传统轮次式语音助手；端侧全双工与云端主动视频会同时存在。[cite:57](#cite-57)[cite:61](#cite-61)
- **从“语音输出”到“任意模态创作与世界模型”**：Gemini Omni 把视频编辑带入对话，Cosmos 3 把音频、视频与动作统一到世界模型；Ming 系列已在开源侧验证图像/音频生成，NExT-OMNI、Dynin-Omni、Modus 则在学术侧探索统一生成。未来“omni”将与视频生成、世界模型、具身智能深度融合。[cite:30](#cite-30)[cite:35](#cite-35)[cite:48](#cite-48)[cite:49](#cite-49)[cite:50](#cite-50)[cite:59](#cite-59)[cite:63](#cite-63)[cite:64](#cite-64)
- **统一 token 化与模态专用模块长期共存**：纯离散 token 统一在训练稳定性与长序列成本上仍有挑战；纯连续扩散在语言建模上不自然；工程上更可能长期保持“共享主干 + 模态专用 tokenizer/解码器 + 混合损失”的折中。[cite:19](#cite-19)[cite:20](#cite-20)[cite:34](#cite-34)[cite:49](#cite-49)[cite:50](#cite-50)
- **端侧与云端的双轨部署**：端侧全模态（Gemma 3n、MiniCPM-o 4.5）服务隐私、离线与低延迟；云端全模态（Qwen3.5/3.8、Gemini Omni、GPT-6.3）服务长上下文、复杂推理与高质量生成。两者通过模型蒸馏、API 与混合路由协同。[cite:32](#cite-32)[cite:54](#cite-54)[cite:57](#cite-57)[cite:66](#cite-66)

### 9.3 主要不确定性

- **闭源模型的架构与数据不透明**：GPT-4o、GPT-6.3 Astra、Gemini Omni、Gemini 4 Live、Qwen3.5-Omni 的部分细节未公开，关于“原生统一”与“模块化组合”的判断只能依据论文、API 行为与第三方评测，难以完全证实。[cite:12](#cite-12)[cite:51](#cite-51)[cite:59](#cite-59)[cite:61](#cite-61)[cite:66](#cite-66)
- **厂商自评与基准差异**：Qwen3-Omni、Qwen3.5、Ming-Flash-Omni、MiniCPM-o 4.5、Qwen3.8 等大量“SOTA”声明来自厂商；MMI、OmniVideoBench、OmniBench 等独立评测显示能力仍有限。引用具体分数时必须标注模型版本、评测集与思考模式。[cite:34](#cite-34)[cite:35](#cite-35)[cite:46](#cite-46)[cite:51](#cite-51)[cite:57](#cite-57)
- **“omni”概念泛化**：从 GPT-4o 的 any-to-any，到 Qwen-Omni 的“全模态输入 + 语音输出”，再到 Gemini Omni 的“任意输入生成视频”、Cosmos 3 的“全模态世界模型”，“omni”一词的边界不断变化。未来若缺乏统一定义，模型对比与用户认知可能进一步混乱。[cite:12](#cite-12)[cite:22](#cite-22)[cite:24](#cite-24)[cite:59](#cite-59)[cite:63](#cite-63)
- **安全与监管的不确定性**：声音复刻、深度伪造、主动视频与常开传感器的风险仍在演化；欧盟 AI Act 执行、平台政策与开源模型许可可能快速变化，影响产品落地与跨境部署。[cite:59](#cite-59)[cite:61](#cite-61)[cite:69](#cite-69)[cite:70](#cite-70)
- **2026 年新模型的独立验证不足**：Gemini Omni、Cosmos 3、Qwen3.8-Omni、MiniCPM-o 4.5、Gemini 4 Live、GPT-6.3 Astra 等在 2026 年下半年至 12 月发布，部分尚无同行评审或第三方复现，其能力与局限需持续观察。[cite:54](#cite-54)[cite:57](#cite-57)[cite:59](#cite-59)[cite:61](#cite-61)[cite:63](#cite-63)[cite:66](#cite-66)

### 9.4 值得跟踪的指标

- 多模态输出完整性：MMI 的 Modality Presence Score 是否从前沿模型的 15.6–34.9 显著提升，模型能否按需生成文本、图像、音频、视频组合。[cite:46](#cite-46)
- 音画联合推理：OmniBench、OmniVideoBench、WorldSense 上与人类差距是否缩小，开源模型是否追近闭源。[cite:41](#cite-41)[cite:42](#cite-42)[cite:43](#cite-43)
- 长时程与智能体：Qwen3.8 的 1M 上下文、Qwen3.5 的 10 小时音频/400 秒 720P 视频、OmniGAIA 的工具使用成功率在真实任务中的表现。[cite:45](#cite-45)[cite:51](#cite-51)[cite:54](#cite-54)
- 实时交互：首包延迟、全双工打断自然度、主动行为的准确率与误打扰率；Gemini 4 Live、MiniCPM-o 4.5 与 GPT-6.3 Astra 的后续版本。[cite:57](#cite-57)[cite:61](#cite-61)[cite:66](#cite-66)
- 成本与部署：端侧全模态的内存占用（2–3GB、<12GB）、API 价格（Qwen3.8 音频输入降价 98%）、开源许可证与商用限制。[cite:32](#cite-32)[cite:55](#cite-55)[cite:57](#cite-57)
- 安全与治理：SynthID/C2PA 类标识的覆盖率与可验证性、声音复刻的同意机制、主动视频的隐私设计、欧盟 AI Act 的执行案例。[cite:59](#cite-59)[cite:61](#cite-61)[cite:69](#cite-69)[cite:70](#cite-70)


---

## 十、来源

<a id="cite-1"></a>[cite:1] arXiv:2103.00020 — Learning Transferable Visual Models From Natural Language Supervision (CLIP) — https://arxiv.org/abs/2103.00020

<a id="cite-2"></a>[cite:2] arXiv:2204.14198 — Flamingo: a Visual Language Model for Few-Shot Learning — https://arxiv.org/abs/2204.14198

<a id="cite-3"></a>[cite:3] arXiv:2301.12597 — BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models — https://arxiv.org/abs/2301.12597

<a id="cite-4"></a>[cite:4] arXiv:2305.05665 — ImageBind: One Embedding Space To Bind Them All — https://arxiv.org/abs/2305.05665

<a id="cite-5"></a>[cite:5] arXiv:2212.04356 — Robust Speech Recognition via Large-Scale Weak Supervision (Whisper) — https://arxiv.org/abs/2212.04356

<a id="cite-6"></a>[cite:6] arXiv:2209.03143 — AudioLM: a Language Modeling Approach to Audio Generation — https://arxiv.org/abs/2209.03143

<a id="cite-7"></a>[cite:7] arXiv:2305.11000 — SpeechGPT: Empowering Large Language Models with Intrinsic Cross-Modal Conversational Abilities — https://arxiv.org/abs/2305.11000

<a id="cite-8"></a>[cite:8] arXiv:2309.05519 — NExT-GPT: Any-to-Any Multimodal LLM — https://arxiv.org/abs/2309.05519

<a id="cite-9"></a>[cite:9] arXiv:2402.12226 — AnyGPT: Unified Multimodal LLM with Discrete Sequence Modeling — https://arxiv.org/abs/2402.12226

<a id="cite-10"></a>[cite:10] arXiv:2312.17172 — Unified-IO 2: Scaling Autoregressive Multimodal Models with Vision, Language, Audio, and Action — https://arxiv.org/abs/2312.17172

<a id="cite-11"></a>[cite:11] arXiv:2405.09818 — Chameleon: Mixed-Modal Early-Fusion Foundation Models — https://arxiv.org/abs/2405.09818

<a id="cite-12"></a>[cite:12] OpenAI — Hello GPT-4o (May 13, 2024) — https://openai.com/index/hello-gpt-4o/

<a id="cite-13"></a>[cite:13] OpenAI — Introducing 4o Image Generation — https://openai.com/index/introducing-4o-image-generation/

<a id="cite-14"></a>[cite:14] Google — Introducing Gemini 2.0: our new AI model for the agentic era (Dec 11, 2024) — https://blog.google/technology/google-deepmind/google-gemini-ai-update-december-2024/

<a id="cite-15"></a>[cite:15] arXiv:2410.00037 — Moshi: a speech-text foundation model for real-time dialogue — https://arxiv.org/abs/2410.00037

<a id="cite-16"></a>[cite:16] arXiv:2408.05211 — VITA: Towards Open-Source Interactive Omni Multimodal LLM — https://arxiv.org/abs/2408.05211

<a id="cite-17"></a>[cite:17] arXiv:2409.06666 — LLaMA-Omni: Seamless Speech Interaction with Large Language Models — https://arxiv.org/abs/2409.06666

<a id="cite-18"></a>[cite:18] arXiv:2408.16725 — Mini-Omni: Language Models Can Hear, Talk While Thinking in Streaming — https://arxiv.org/abs/2408.16725

<a id="cite-19"></a>[cite:19] arXiv:2408.12528 — Show-o: One Single Transformer to Unify Multimodal Understanding and Generation — https://arxiv.org/abs/2408.12528

<a id="cite-20"></a>[cite:20] arXiv:2408.11039 — Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model — https://arxiv.org/abs/2408.11039

<a id="cite-21"></a>[cite:21] arXiv:2409.18869 — Emu3: Next-Token Prediction is All You Need — https://arxiv.org/abs/2409.18869

<a id="cite-22"></a>[cite:22] arXiv:2412.11694 — From Specific-MLLMs to Omni-MLLMs: A Survey on MLLMs Aligned with Multi-modalities — https://arxiv.org/abs/2412.11694

<a id="cite-23"></a>[cite:23] arXiv:2505.02567 — Unified Multimodal Understanding and Generation Models: Advances, Challenges, and Opportunities — https://arxiv.org/abs/2505.02567

<a id="cite-24"></a>[cite:24] AI Plus 2026(1):0001 — A survey on omni-modal language models — https://pdf.elspublishing.com/paper/journal/open/AIplus/2025/aiplus20260001.pdf

<a id="cite-25"></a>[cite:25] arXiv:2503.20215 — Qwen2.5-Omni Technical Report — https://arxiv.org/abs/2503.20215

<a id="cite-26"></a>[cite:26] Qwen Blog — Qwen2.5 Omni: See, Hear, Talk, Write, Do It All! — https://qwenlm.github.io/blog/qwen2.5-omni/

<a id="cite-27"></a>[cite:27] 阿里巴巴 — 阿里发布端到端多模态AI模型Qwen2.5-Omni-7B — https://ali-home.alibaba.com/document-1843362291857227776

<a id="cite-28"></a>[cite:28] arXiv:2502.04328 — Ola: Pushing the Frontiers of Omni-Modal Language Model with Progressive Modality Alignment — https://arxiv.org/abs/2502.04328

<a id="cite-29"></a>[cite:29] arXiv:2501.15368 — Baichuan-Omni-1.5 Technical Report — https://arxiv.org/abs/2501.15368

<a id="cite-30"></a>[cite:30] arXiv:2506.09344 — Ming-Omni: A Unified Multimodal Model for Perception and Generation — https://arxiv.org/abs/2506.09344

<a id="cite-31"></a>[cite:31] arXiv:2507.16632 — Step-Audio 2 Technical Report — https://arxiv.org/abs/2507.16632

<a id="cite-32"></a>[cite:32] Google Developers Blog — Introducing Gemma 3n: The developer guide — https://googledevelopers.blogspot.sg/id/introducing-gemma-3n-developer-guide/

<a id="cite-33"></a>[cite:33] Google DeepMind — Gemma 3n — https://deepmind.google/models/gemma/gemma-3n/

<a id="cite-34"></a>[cite:34] arXiv:2509.17765 — Qwen3-Omni Technical Report — https://arxiv.org/abs/2509.17765

<a id="cite-35"></a>[cite:35] arXiv:2510.24821 — Ming-Flash-Omni: A Sparse, Unified Architecture for Multimodal Perception and Generation — https://arxiv.org/abs/2510.24821

<a id="cite-36"></a>[cite:36] Ant Group Ling — Ming (open-source full-modal model) — https://developer.ant-ling.com/en/docs/models/ming/

<a id="cite-37"></a>[cite:37] arXiv:2511.00279 — LongCat-Flash-Omni Technical Report — https://arxiv.org/abs/2511.00279

<a id="cite-38"></a>[cite:38] LongCat AI — LongCat-Flash-Omni - All-Modality Real-Time AI Model — https://www.longcatai.org/models/omni

<a id="cite-39"></a>[cite:39] arXiv:2510.15870 — OmniVinci: Enhancing Architecture and Data for Omni-Modal Understanding LLM — https://arxiv.org/abs/2510.15870

<a id="cite-40"></a>[cite:40] 36氪 — 英伟达新架构引爆全模态大模型革命，9B模型开源下载即破万 — https://www.36kr.com/p/3542867233517700

<a id="cite-41"></a>[cite:41] arXiv:2409.15272 — OmniBench: Towards The Future of Universal Omni-Language Models — https://arxiv.org/abs/2409.15272

<a id="cite-42"></a>[cite:42] arXiv:2502.04326 — WorldSense: Evaluating Real-world Omnimodal Understanding for Multimodal LLMs — https://arxiv.org/abs/2502.04326

<a id="cite-43"></a>[cite:43] arXiv:2510.10689 — OmniVideoBench: Towards Audio-Visual Understanding Evaluation for Omni MLLMs — https://arxiv.org/abs/2510.10689

<a id="cite-44"></a>[cite:44] arXiv:2512.12756 — FysicsWorld: A Unified Full-Modality Benchmark for Any-to-Any Understanding, Generation, and Reasoning — https://arxiv.org/abs/2512.12756

<a id="cite-45"></a>[cite:45] arXiv:2602.22897 — OmniGAIA: Towards Native Omni-Modal AI Agents — https://arxiv.org/abs/2602.22897

<a id="cite-46"></a>[cite:46] arXiv:2608.26317 — Modality Maturity Index: A benchmark for assessing multimodal capabilities of omni models — https://arxiv.org/abs/2608.26317

<a id="cite-47"></a>[cite:47] arXiv:2601.09536 — Omni-R1: Towards the Unified Generative Paradigm for Multimodal Reasoning — https://arxiv.org/abs/2601.09536

<a id="cite-48"></a>[cite:48] arXiv:2510.13721 — NExT-OMNI: Towards Any-to-Any Omnimodal Foundation Models with Discrete Flow Matching — https://arxiv.org/abs/2510.13721

<a id="cite-49"></a>[cite:49] arXiv:2604.00007 — Dynin-Omni: Omnimodal Unified Large Diffusion Language Model — https://arxiv.org/abs/2604.00007

<a id="cite-50"></a>[cite:50] arXiv:2607.25948 — Modus: Decoder-Only Any-to-Any Modeling of Diverse Modalities — https://arxiv.org/abs/2607.25948

<a id="cite-51"></a>[cite:51] arXiv:2604.15804 — Qwen3.5-Omni Technical Report — https://arxiv.org/abs/2604.15804

<a id="cite-52"></a>[cite:52] Qwen Blog — Qwen3.5-Omni: Scaling Up, Toward Native Omni-Modal AGI — https://qwen.ai/blog?id=qwen3.5-omni

<a id="cite-53"></a>[cite:53] Alibaba Cloud Model Studio — qwen3.5-omni-flash Model Info — https://www.alibabacloud.com/help/en/model-studio/qwen3-5-omni-flash

<a id="cite-54"></a>[cite:54] arXiv:2609.25611 — Qwen3.8-Omni: Towards Native Omni-Modal Agents — https://arxiv.org/abs/2609.25611

<a id="cite-55"></a>[cite:55] Qwen Blog — Qwen3.8-Omni-Flash: Omni Senses. Agentic Delivery. — https://qwen.ai/blog?id=qwen3.8-omni-flash

<a id="cite-56"></a>[cite:56] 阿里云 — Qwen3.8-Omni-Flash 正式上线 — https://www.aliyun.com/product/news/30912

<a id="cite-57"></a>[cite:57] arXiv:2604.27393 — MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction — https://arxiv.org/abs/2604.27393

<a id="cite-58"></a>[cite:58] OpenBMB — MiniCPM-o 4.5 概览 — https://openbmb.cn/docs/guides/minicpm-o/minicpm-o-4.5

<a id="cite-59"></a>[cite:59] Google Blog — Introducing Gemini Omni — https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-omni/

<a id="cite-60"></a>[cite:60] Google Blog — I/O 2026: Welcome to the agentic Gemini era (May 19, 2026) — https://blog.google/innovation-and-ai/sundar-pichai-io-2026/

<a id="cite-61"></a>[cite:61] Google Blog — Introducing Gemini 4 Live and Gemini 4 Live Translate (Dec 2, 2026) — https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/

<a id="cite-62"></a>[cite:62] Google DeepMind — Gemini 4 Audio Model Card — https://deepmind.google/models/model-cards/gemini-4-audio/

<a id="cite-63"></a>[cite:63] NVIDIA — NVIDIA Launches Cosmos 3, the Open Frontier Foundation Model for Physical AI (June 1, 2026) — https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Launches-Cosmos-3-the-Open-Frontier-Foundation-Model-for-Physical-AI/default.aspx

<a id="cite-64"></a>[cite:64] arXiv:2606.02800v3 — Cosmos 3: Omnimodal World Models for Physical AI — https://arxiv.org/html/2606.02800v3

<a id="cite-65"></a>[cite:65] ByteDance Seed — Seed2.0 — https://seed.bytedance.com/en/seed2

<a id="cite-66"></a>[cite:66] OpenAI — GPT-6.3 Astra — https://openai.com/index/introducing-gpt-6-3-astra/

<a id="cite-67"></a>[cite:67] arXiv:2604.21921v1 — Context Unrolling in Omni Models — https://arxiv.org/html/2604.21921v1

<a id="cite-68"></a>[cite:68] PyPI — vllm-omni: omni-modality model inference and serving — https://pypi.org/project/vllm-omni/

<a id="cite-69"></a>[cite:69] European Commission — Transparency obligations under Article 50 of the AI Act — https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act

<a id="cite-70"></a>[cite:70] 新华网 — 欧盟宣布扩大实施《人工智能法》（2026-07-31） — https://www.news.cn/world/20260731/8fa97d0aefa2467fbfa39096050c1378/c.html
