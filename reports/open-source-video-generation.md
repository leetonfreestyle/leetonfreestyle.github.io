# 开源视频生成模型发展脉络调研报告

## 摘要

- 开源视频生成模型的发展可划分为五个阶段：2016–2022 年的 GAN/自回归前史；2023 年至 2024 年上半年的扩散模型开源奠基；2024 年下半年的 DiT 与 3D VAE 架构收敛；2025 年的规模化、MoE 化与自回归分化；2026 年的原生音视频与全模态开源前沿。[cite:1](#cite-1)[cite:2](#cite-2)[cite:26](#cite-26)[cite:49](#cite-49)
- 早期视频生成以 GAN 和自回归 Transformer 为主：2016 年的 VGAN 首次以生成对抗网络合成低分辨率短视频，2018 年 MoCoGAN 显式解耦内容与运动，2021 年 GODIVA 与 2022 年 CogVideo 将大规模 Transformer 预训练引入文本到视频。[cite:3](#cite-3)[cite:4](#cite-4)[cite:5](#cite-5)[cite:6](#cite-6)
- 2022 年 Make-A-Video 与 Imagen Video 展示了扩散模型的视频生成能力但均未开源；开源社区的首个扩散文生视频模型是 2023 年 8 月发布的 ModelScope Text2Video，随后 AnimateDiff、VideoCrafter1、LaVie、Stable Video Diffusion、I2VGen-XL 等在 2023 年集中出现。[cite:1](#cite-1)[cite:2](#cite-2)[cite:8](#cite-8)[cite:9](#cite-9)[cite:10](#cite-10)[cite:12](#cite-12)
- 2024 年 2 月 Sora 验证了“扩散 Transformer + 时空潜变量块”的路线，直接引发开源复现潮：Open-Sora 与 Open-Sora Plan 先后公开数据管线、训练代码与权重，CogVideoX、Mochi 1、HunyuanVideo 则在 2024 年下半年把开源模型参数提升至 50 亿、100 亿与 130 亿量级。[cite:1](#cite-1)[cite:7](#cite-7)[cite:16](#cite-16)[cite:17](#cite-17)[cite:20](#cite-20)[cite:22](#cite-22)[cite:24](#cite-24)
- 2025 年形成三条主线：以 Wan 2.1/2.2 为代表的 Apache 2.0 高质量基座与 MoE 化；以 Step-Video-T2V、Open-Sora 2.0 为代表的参数规模与训练成本两端探索；以 SkyReels-V2、MAGI-1、Self-Forcing 为代表的扩散强制与因果自回归流式生成。腾讯 HunyuanVideo 1.5 则把 83 亿参数模型压缩到消费级显卡可运行。[cite:29](#cite-29)[cite:33](#cite-33)[cite:35](#cite-35)[cite:38](#cite-38)[cite:40](#cite-40)[cite:41](#cite-41)[cite:44](#cite-44)[cite:45](#cite-45)
- 2026 年的标志性变化是开源模型补齐“原生音频”与“全模态”能力：Lightricks 于 1 月开源 190 亿参数的联合音视频模型 LTX-2，MiniMax 于 7 月底至 8 月初开源 330 亿参数的全模态模型 H3，LTX-2.5 于 8 月推出 220 亿参数版本；Sand.ai 的 MAGI-2 以 4800 亿总参数、约 280 亿激活参数的 MoE 架构将自回归视频模型推向新量级，但采取研究发布与 API 优先策略。[cite:48](#cite-48)[cite:49](#cite-49)[cite:51](#cite-51)[cite:52](#cite-52)[cite:53](#cite-53)[cite:56](#cite-56)
- 开源与闭源的能力差距呈“缩小—再拉开—再缩小”的波动。统计显示 2023–2026 年 11 月间 100 个受关注的视频模型中 40 个为开放权重，开放权重占比从 2024 年的 54% 降至 2025 年的 32%，2026 年回升至 35%；截至 2026 年 12 月 2 日，最佳开源模型 MiniMax H3 在 Artificial Analysis 视频竞技场排名第 3，而一年前最佳开源模型仅排第 23 名。[cite:1](#cite-1)
- 许可协议决定“开源”的实际边界：Wan 2.1/2.2、Mochi 1、CogVideoX 2B、Open-Sora 采用 Apache 2.0；HunyuanVideo 使用腾讯混元社区许可；CogVideoX 5B 使用清华模型许可；LTX-2 系列与 MiniMax H3 采用带商业门槛的社区许可。权重开放不等于训练数据、训练代码与训练成本同步开放。[cite:1](#cite-1)[cite:21](#cite-21)[cite:59](#cite-59)
- 技术主线是从 U-Net 潜空间扩散走向 DiT，从 2D 图像扩散“加时间层”走向原生 3D 因果 VAE 与时空注意力，从 DDPM 走向流匹配，从双向全局注意力走向因果注意力与流式生成；评测则从 FVD 等分布指标转向 VBench、VBench-2.0 与人类偏好的竞技场 Elo。[cite:2](#cite-2)[cite:15](#cite-15)[cite:58](#cite-58)[cite:26](#cite-26)[cite:44](#cite-44)

---

## 技术演进图谱（Mermaid）

下图按“GAN 与自回归前史—开源扩散奠基—DiT 与 3D VAE 架构收敛—规模化与分化—原生音视频与全模态”五个阶段梳理开源视频生成模型的演进脉络：蓝色节点为关键论文，绿色节点为关键模型或系统，橙色节点为关键技术报告、规范或评测，粉色节点为里程碑事件；节点标签依次标注年份、名称与一句定位，箭头表示架构范式、表示方式、训练目标或评测口径上的继承、替代与融合关系。

> 图例：蓝色 = 关键论文｜绿色 = 关键模型或系统｜橙色 = 关键技术报告、规范或评测｜粉色 = 里程碑事件。

```mermaid
flowchart LR
  subgraph SG1["阶段一：GAN 与自回归前史（2016–2022）"]
    direction TB
    N1["2016 · VGAN<br/>首个以生成对抗网络合成低分辨率短视频 · 开视频生成之先"]:::paper
    N2["2018 · MoCoGAN<br/>显式解耦视频内容与运动 · 建立可控性框架"]:::paper
    N3["2022 · CogVideo<br/>约 90 亿参数预训练文生视频 · 多帧率分层训练"]:::paper
    M1(["2022 · 里程碑：闭源扩散演示登场<br/>扩散确立主流而开源生态尚为空白"]):::milestone
  end

  subgraph SG2["阶段二：开源扩散奠基（2023–2024 上半年）"]
    direction TB
    N4["2023 · ModelScope Text2Video<br/>首个开源扩散文生视频模型 · 时空卷积与注意力"]:::model
    N5["2023 · AnimateDiff<br/>冻结文生图模型插入运动模块 · 即插即用"]:::paper
    N6["2023 · Stable Video Diffusion<br/>三阶段训练与系统数据筛选 · 图生视频开源基线"]:::paper
    N7["2023 · VBench<br/>多维自动评测基准 · 成为开源发布事实标准"]:::report
    M2(["2024 · 里程碑：Sora 公布引发开源复现潮<br/>路线转向原生时空 Transformer 与 3D VAE"]):::milestone
    N8["2024 · Open-Sora<br/>公开数据管线、训练代码与权重的复现路线"]:::model
    N9["2024 · Open-Sora Plan<br/>CausalVideoVAE 与全注意力替代 2+1D 的复现路线"]:::model
  end

  subgraph SG3["阶段三：DiT 与 3D VAE 架构收敛（2024 下半年）"]
    direction TB
    N10["2024 · CogVideoX<br/>3D 因果 VAE 与专家 Transformer · 商用级开源"]:::model
    N11["2024 · Mochi 1<br/>非对称 DiT · 100 亿参数主打运动质量"]:::model
    N12["2024 · HunyuanVideo<br/>130 亿参数 · 双流到单流混合 Transformer"]:::model
    N13["2024 · LTX-Video<br/>不足 20 亿参数高压缩 Video-VAE · 单卡快于实时"]:::model
  end

  subgraph SG4["阶段四：规模化、MoE 与自回归分化（2025）"]
    direction TB
    N14["2025 · Step-Video-T2V<br/>300 亿参数 · Video-VAE 空间 16 倍与时间 8 倍压缩"]:::model
    N15["2025 · Wan 2.1 与 Wan 2.2<br/>Apache 2.0 高质量基座与按去噪阶段路由的 MoE"]:::model
    N16["2025 · SkyReels-V2、MAGI-1 与 Self-Forcing<br/>扩散强制与因果自回归流式生成"]:::paper
  end

  subgraph SG5["阶段五：原生音视频与全模态（2026）"]
    direction TB
    N17["2026 · LTX-2<br/>190 亿参数联合音视频 · 20 秒 1080p 同步立体声"]:::model
    N18["2026 · MiniMax H3<br/>330 亿参数全模态 · 开源模型竞技场最高第 3"]:::model
    N19["2026 · MAGI-2<br/>4800 亿总参数 MoE · 自回归路线参数扩张"]:::model
    N20["2025–2026 · Artificial Analysis 视频竞技场<br/>Elo 人类偏好榜单 · 开源与闭源差距阶段收窄"]:::report
  end

  N1 -->|"生成对抗路线"| M1
  N2 -->|"运动建模"| N5
  N3 -->|"开放权重先声"| N4
  M1 -->|"扩散开源化"| N4
  M1 -->|"扩散路线"| N6
  N4 -->|"潜空间视频扩散"| N6
  N7 -->|"发布对比基准"| N15
  N7 -->|"发布对比基准"| N16
  N7 -->|"评测口径演进"| N20
  M2 -->|"复现 Sora"| N8
  M2 -->|"复现 Sora"| N9
  M2 -->|"DiT 加 3D VAE"| N11
  N8 -->|"DiT 与流匹配"| N12
  N9 -->|"3D 因果 VAE"| N10
  N10 -->|"压缩效率"| N13
  N12 -->|"参数规模扩张"| N14
  N12 -->|"DiT 基座"| N15
  N13 -->|"高压缩潜空间"| N17
  N15 -->|"MoE 扩散"| N19
  N16 -->|"块级自回归去噪"| N19
  N17 -->|"音视频联合开源"| N18
  N17 -->|"榜单前列"| N20
  N18 -->|"Elo 第 3"| N20

  classDef paper fill:#e0e7ff,stroke:#1a56db,color:#1e293b
  classDef model fill:#d1fae5,stroke:#059669,color:#1e293b
  classDef report fill:#fef3c7,stroke:#d97706,color:#1e293b
  classDef milestone fill:#fce7f3,stroke:#db2777,color:#1e293b
```

```mermaid
timeline
  title 关键里程碑时间线
  2016 : VGAN : 首次以生成对抗网络合成低分辨率短视频
  2018 : MoCoGAN : 显式解耦视频内容与运动
  2021 : GODIVA : 以自回归 Transformer 实现开放域文本到视频
  2022 : CogVideo : 约 90 亿参数预训练文生视频并开放权重
  2022 : Make-A-Video 与 Imagen Video : 扩散演示领先但均未开源
  2023 : ModelScope Text2Video : 首个开源扩散文生视频模型
  2023 : VBench : 多维自动评测成为开源发布对比基准
  2024 : Sora : 扩散 Transformer 与时空潜变量块引发复现潮
  2024 : HunyuanVideo : 开源参数规模提升至 130 亿量级
  2025 : Wan 2.1 与 Wan 2.2 : Apache 2.0 基座与 MoE 化并进
  2026 : LTX-2 : 开放权重补齐同步音频与 20 秒 1080p
  2026 : MiniMax H3 : 全模态开源模型升至竞技场第 3
  2026 : MAGI-2 : 自回归 MoE 推至 4800 亿总参数
```

## 一、概念界定与研究范围

### 1.1 “开源视频生成模型”的界定

“开源”在视频生成领域通常并非严格意义上的开放源代码，而是沿三个层级分布：仅开放模型权重；开放权重与推理代码；以及同时开放训练代码、数据管线乃至训练数据。行业实践中，多数所谓开源视频模型处于前两层，训练数据与完整训练配方很少公开。[cite:59](#cite-59) 腾讯 HunyuanVideo 公开了模型代码、权重与系统性技术报告，但训练数据仍未发布；Open-Sora 2.0 则公开了权重、推理代码与训练流程说明，并把“20 万美元训练成本”的方法论作为主要贡献。[cite:24](#cite-24)[cite:35](#cite-35)[cite:36](#cite-36)

该调研覆盖以下对象：以文本、图像、视频或音频为条件生成视频的开放权重模型及其官方技术报告、代码仓库、模型卡和发布公告；与开源模型伴生的评测基准、部署生态与许可协议。闭源商业模型（如 Sora、Veo、Kling、Seedance）仅在解释开源模型的技术参照与竞争节奏时纳入，不作为主体。[cite:1](#cite-1)[cite:64](#cite-64)

### 1.2 技术谱系与分析框架

视频生成模型可从三个维度定位：**生成范式**（GAN、自回归 Transformer、扩散模型、流匹配、因果自回归扩散）；**表示方式**（像素空间、2D 潜空间加时间层、3D 因果 VAE 潜空间、时空潜变量块）；**条件模态**（文本、图像、视频、音频及多模态混合指令）。开源模型的演进，本质上是这三组选择在质量、时长、分辨率、成本与许可之间的持续权衡。[cite:2](#cite-2)[cite:26](#cite-26)[cite:49](#cite-49)[cite:59](#cite-59)

### 1.3 阶段划分

以下分期为分析性归纳，而非社区统一共识：

1. **前史阶段（2016–2022）**：GAN、自回归 Transformer 与早期扩散模型并行，闭源研究模型率先展示能力，开源生态尚未成形。
2. **扩散奠基阶段（2023–2024 年上半年）**：潜空间视频扩散开源模型集中出现，Sora 引发复现潮。
3. **架构收敛阶段（2024 年下半年）**：DiT、3D 因果 VAE 与流匹配成为主流，参数规模跃升至百亿级。
4. **规模化与分化阶段（2025）**：Wan 开源、MoE、低成本训练、扩散强制与因果自回归并行发展。
5. **原生音视频与全模态阶段（2026）**：开源权重补齐同步音频与全模态输入输出，开源与闭源差距阶段性收窄。

---

## 二、前史：GAN、自回归与扩散的早期探索（2016–2022）

### 2.1 GAN 与 VAE 时期

神经网络视频生成最早可追溯到 2016 年 UC Berkeley 提出的 VGAN（Generating Videos with Scene Dynamics）。该模型把生成对抗网络引入视频生成，通过空间—时间卷积结构把前景运动与静态背景分离，生成约 1 秒、64×64 分辨率的视频。[cite:3](#cite-3)[cite:4](#cite-4) 2018 年 NVIDIA 提出 MoCoGAN，将视频内容与运动显式解耦并分别建模，通过对抗学习生成动作一致的序列，使视频生成具备了初步的可控性框架。[cite:3](#cite-3) 这一阶段确立了“视频可被端到端生成”的技术方向，但受限于分辨率和时长，模型更多停留在学术验证层面。[cite:3](#cite-3)

### 2.2 自回归与 Transformer 路线

2021 年，NVIDIA 与微软提出 GODIVA，以三维稀疏注意力实现开放域文本到视频的自回归生成，并在包含超过 1.36 亿文本—视频对的 Howto100M 上预训练。[cite:5](#cite-5) 同期 Google 的 Phenaki 探索了可变长度视频生成，但这一路线在生成质量与训练稳定性上仍受制于序列长度。[cite:2](#cite-2)

2022 年 5 月，清华大学与智谱团队发布 CogVideo，把预训练文生图模型 CogView2 的 Transformer 权重迁移到视频生成，模型规模约 90 亿参数，并提出多帧率分层训练策略以对齐文本与视频片段。[cite:6](#cite-6) CogVideo 被视为大规模预训练文生视频的开端，并在 2022 年 5 月以开放权重形式发布，是开源视频生成早期少数可下载的模型之一。[cite:1](#cite-1)[cite:6](#cite-6)

### 2.3 2022 年：闭源演示与开源空白

2022 年 9 月和 10 月，Meta 的 Make-A-Video 与 Google 的 Imagen Video 相继发布。Make-A-Video 从图文对学习视觉—文本关联、从无标注视频学习运动，再以多级超分辨率与插帧网络提升清晰度；Imagen Video 采用由 7 个子模型组成的级联视频扩散架构，包括 1 个基础视频生成模型、3 个空间超分辨率模型和 3 个时间超分辨率模型。[cite:2](#cite-2) 两者均未公开权重或代码，仅以论文和演示视频形式发布。[cite:1](#cite-1)

同一时期，扩散模型在视频生成中的地位迅速上升。2023 年发表的综述把视频扩散模型研究归为视频生成、视频编辑与其他视频理解任务三类，并指出扩散模型在生成质量上已显著优于 GAN 与自回归 Transformer 基线。[cite:2](#cite-2) 这一判断为随后一年的开源扩散模型潮提供了方法论基础。

---

## 三、开源奠基：潜空间扩散与“复现 Sora”浪潮（2023–2024 年上半年）

### 3.1 潜空间视频扩散的技术共识

2023 年开源视频模型大多沿袭“预训练文生图模型 + 时间建模”的路线：以 Stable Diffusion 等 2D 潜空间扩散模型为基座，插入时间注意力层、3D 卷积层或运动模块，再在视频数据上训练或微调。这一路线显著降低了训练成本，也继承了文生图模型的美学与文本理解能力，代价是时间一致性与运动幅度受限，且高度依赖视频数据的规模与筛选质量。[cite:2](#cite-2)[cite:12](#cite-12)[cite:13](#cite-13)

### 3.2 2023 年集中出现的开源模型

**ModelScope Text2Video（2023 年 8 月）** 由阿里巴巴团队发布，技术报告称其为“首个开源扩散文生视频模型”。它在潜空间扩散框架中设计时空卷积与时空注意力组成的时空块，并同时使用文本—图像对与文本—视频对进行多帧训练。早期版本生成 256×256 级低分辨率视频，其历史贡献在于提供了可复现的开源基线。[cite:4](#cite-4)[cite:8](#cite-8)[cite:15](#cite-15)

**AnimateDiff（2023 年 7 月）** 由香港中文大学等团队提出，面向“个性化文生图模型的动画化”。核心做法是在冻结的文生图模型中插入新初始化的运动模块，并在视频片段上单独训练该模块以学习运动先验，推理时即插即用；随后又以 MotionLoRA 用少量参考视频适配特定运动模式。AnimateDiff 不是从零训练的文本到视频基座，但它以极低训练成本把 Stable Diffusion 生态扩展为短视频生成生态，成为 2023 年传播最广的开源方案之一。[cite:9](#cite-9)

**VideoCrafter1（2023 年 10 月）** 由香港城市大学与腾讯等团队开源，包含文生视频与图生视频两个扩散模型，文生视频可生成 1024×576 的“电影级”视频，图生视频强调在保持参考图内容、结构与风格的前提下生成运动，是 2023 年质量较高的开源文生视频模型之一。[cite:10](#cite-10)

**LaVie（2023 年）** 由新加坡南洋理工大学等团队提出，采用级联潜空间视频扩散框架，由基础文生视频模型、时间插值模型与视频超分辨率模型三部分组成，并验证了简单的时序自注意力配合旋转位置编码即可较好捕捉视频时序相关性。级联超分此后成为追求高分辨率开源的常见配置。[cite:11](#cite-11)[cite:2](#cite-2)

**Stable Video Diffusion（2023 年 11 月 21 日）** 是 Stability AI 发布的首个生成式视频基础模型，以 Stable Diffusion 为基础，采用研究预览形式在 GitHub 与 Hugging Face 同时开放代码与权重。[cite:12](#cite-12) 其技术报告把训练拆为文生图预训练、视频预训练与高质量视频微调三阶段，并提出系统的数据筛选流程，最终预训练集合包含 1.52 亿条视频样本（LVD-F）。报告同时验证了图生视频、镜头运动 LoRA 与多视角微调等下游能力，为“数据筛选决定视频模型质量”提供了早期证据。[cite:13](#cite-13) SVD 在 2023 年底被大量二次开发，成为图像到视频生成的开源基线。[cite:2](#cite-2)

**I2VGen-XL（2023 年 11 月）** 由阿里巴巴团队提出，采用级联扩散实现高保真图生视频，通过两阶段设计同时提升语义准确性、细节连续性与清晰度，并开源代码与模型。[cite:14](#cite-14)

**Pyramid Flow（2024 年 10 月）** 由北京大学与快手等团队提出，把去噪轨迹重解释为一系列金字塔阶段，仅最后阶段在全分辨率上运行，并以单一统一 DiT 端到端训练；模型可生成 5 秒（最长 10 秒）、768p、24fps 视频，训练消耗约 2.07 万 A100 GPU 小时，代码与权重全部开源。[cite:28](#cite-28)

### 3.3 评测基准的建立

2023 年 11 月发布的 VBench 把视频生成评测拆解为主体一致性、背景一致性、时间闪烁、运动平滑度、动态程度、美学质量、成像质量与文本—视频对齐等维度，并用视觉语言模型评估与人类偏好的相关性验证自动化评测的可靠性。VBench 随后成为开源视频模型发布时最常引用的榜单，Wan 2.1、SkyReels-V2、Open-Sora 2.0 等均以其作为主要对比基准。[cite:15](#cite-15)[cite:29](#cite-29)[cite:40](#cite-40)[cite:35](#cite-35)

### 3.4 2024 年 2 月：Sora 的范式冲击

2024 年 2 月 15 日，OpenAI 公布 Sora，可生成最长约 1 分钟的高质量视频。其技术核心是扩散 Transformer：先用视频压缩网络把原始视频压缩为时空潜表示，再切分为时空潜变量块作为“视觉词元”，由 Transformer 在文本条件下迭代去噪生成。[cite:1](#cite-1)[cite:7](#cite-7) Sora 未开放权重，但它的技术路线与演示效果直接改变了开源社区的研发议程：从“文生图加时间层”转向“原生时空 Transformer + 3D 变分自编码器 + 大规模视频块训练”。[cite:1](#cite-1)[cite:16](#cite-16)[cite:20](#cite-20)

### 3.5 Open-Sora 与 Open-Sora Plan：两条复现路线

Sora 公布后，两个以“复现 Sora”为目标的开源项目几乎同步启动，成为 2024 年上半年开源视频生成的核心。

**Open-Sora（潞晨科技 HPC-AI Tech）** 于 2024 年启动并持续迭代，公开数据处理流程、训练代码与权重。其技术报告显示，模型采用流匹配训练目标，完整训练约 6.8 万步、消耗约 3.5 万 H100 GPU 小时，支持最长 16 秒、最高 720p 且运动可控的视频生成；项目同时开放数据处理流程、训练代码与权重。[cite:16](#cite-16)[cite:35](#cite-35) 2025 年 3 月推出的 Open-Sora 2.0 把参数提升至 110 亿，公开宣称仅用 20 万美元、224 张 GPU 完成训练，在人工评测与 VBench 上对标 HunyuanVideo 与 Runway Gen-3 Alpha。[cite:35](#cite-35)[cite:36](#cite-36)[cite:37](#cite-37)

**Open-Sora Plan（北京大学—兔展 AIGC 联合实验室）** 于 2024 年 4 月 7 日发布 v1.0.0，随后快速迭代：至 2024 年 8 月，版本从 1.0.0 推进到 0.1.2，采用 3D 全注意力替代 2+1D 注意力，并发布在 4 秒 720p 数据上训练的真 3D 视频扩散模型；2024 年 8 月 13 日发布 v1.2.0 图生视频模型；2025 年 6 月 5 日发布 v1.5.0，并宣布该版本完全基于华为昇腾 910 系列训练与推理。[cite:17](#cite-17)[cite:18](#cite-18)[cite:19](#cite-19) 其技术报告把多维数据筛选管线、训练与推理加速策略以及 CausalVideoVAE 的结构优化列为关键贡献，权重与代码在 GitHub 与 Hugging Face 公开。[cite:17](#cite-17)

---

## 四、架构收敛：DiT、3D VAE 与百亿参数（2024 年下半年）

2024 年是视频模型发布的爆发年。统计显示，2024 年受关注的视频生成模型从上一年的 5 个增至 28 个，其中 15 个为开放权重；Sora 公布后，CogVideoX、Mochi 1、HunyuanVideo、LTX-Video 等开源模型在半年内集中发布，架构迅速收敛到“3D 变分自编码器压缩 + 扩散 Transformer + 文本条件”的组合。[cite:1](#cite-1)

### 4.1 CogVideoX：专家 Transformer 与商用级开源

2024 年 8 月 6 日，智谱 AI 与清华大学团队开源 CogVideoX-2B；随后开源参数更大的 CogVideoX-5B，并把 2B 模型的许可调整为更宽松的 Apache 2.0。[cite:1](#cite-1)[cite:21](#cite-21) CogVideoX 基于扩散 Transformer，采用 3D 因果变分自编码器与“专家 Transformer”结构，可生成最长 10 秒、16fps、768×1360 的连续视频，并能较好地遵循文本提示；论文称其为“首批商用级开源视频生成模型”，同时开源文生视频与图生视频版本。按技术报告，5B 版本采用专家自适应 LayerNorm 设计，相比 2B 在画面质量与运动幅度上更强。[cite:20](#cite-20)[cite:59](#cite-59)

CogVideoX 的意义在于把开源视频模型从“研究演示”推进到“可商用部署”：2B 模型可在 16GB 显存显卡运行，5B 模型可在 24GB 显存显卡运行，并迅速被 Diffusers、ComfyUI 等框架原生支持。[cite:59](#cite-59)

### 4.2 Mochi 1：非对称 DiT 与运动质量

2024 年 10 月 22 日，Genmo 发布 Mochi 1 研究预览，以 Apache 2.0 许可开放权重与代码，供个人与商业使用。Mochi 1 是 100 亿参数的扩散 Transformer，采用非对称扩散 Transformer（AsymmDiT）处理视频与文本条件流，发布时提供 480p 基础模型，高清版本随后推出；官方强调其在运动质量与提示遵循上的提升，媒体亦将其视为当时最强的开源文生视频模型之一。[cite:1](#cite-1)[cite:22](#cite-22)[cite:23](#cite-23)[cite:59](#cite-59) Mochi 1 的 480p 定位与 80GB 级全精度显存需求，也反映出开源模型在“参数规模”与“消费级可用性”之间的早期张力。[cite:59](#cite-59)

### 4.3 HunyuanVideo：130 亿参数的开源基础模型

2024 年 12 月 3 日，腾讯混元发布并开源 HunyuanVideo，参数规模超过 130 亿，是当时参数最大的开源视频生成模型。官方技术报告称，其在专业人工评测中优于 Runway Gen-3、Luma 1.6 及三款中国头部商业模型，优势尤其体现在运动动态上。[cite:1](#cite-1)[cite:24](#cite-24) 架构上，HunyuanVideo 使用因果 3D 变分自编码器实现时空压缩，以多模态大语言模型作为文本编码器，并采用“双流到单流”的混合 Transformer：双流阶段分别处理视频与文本标记，单流阶段将二者拼接以融合多模态信息。[cite:25](#cite-25) 报告还指出，对数据、算力与参数进行朴素等比扩展效率不足，其缩放策略可将算力需求降低最多约 5 倍。[cite:24](#cite-24)

HunyuanVideo 以腾讯混元社区许可开放权重，商业使用在月活跃用户不超过 1 亿的范围内被允许，超过门槛需另行获取许可。[cite:59](#cite-59) 发布后，社区迅速出现 FP8 推理、GGUF 量化、FastVideo 一致性蒸馏与滑动块注意力、ComfyUI 原生节点等适配，使其成为 2025 年开源视频二次开发的重要基座之一。[cite:60](#cite-60)[cite:61](#cite-61)

### 4.4 LTX-Video 与 Pyramid Flow：效率路线

在“更大参数”之外，2024 年下半年还出现了以效率为核心的开源路线。

**LTX-Video（2024 年 11 月底发布，12 月 30 日公开技术报告）** 由 Lightricks 提出，是一个参数量不足 20 亿的 Transformer 潜空间扩散模型。其 Video-VAE 实现 32×32×8 的时空下采样与 1:192 的总压缩率，并把 patchify 操作从 Transformer 输入端移到 VAE 输入端，由 VAE 解码器同时完成最后一步去噪与像素重建；在单张 H100 上，20 步扩散即可用约 2 秒生成 768×512、24fps 的 5 秒视频，达到“快于实时”的速度。模型同时支持文生视频与图生视频，代码与权重公开。[cite:26](#cite-26)[cite:27](#cite-27)

**Pyramid Flow（2024 年 10 月）** 以金字塔流匹配把不同分辨率的去噪阶段统一在单一 DiT 中，训练成本约 2.07 万 A100 GPU 小时，验证了“有限算力下开源模型也能生成 768p、5–10 秒视频”的可行性。[cite:28](#cite-28)

### 4.5 2024 年开源格局小结

到 2024 年底，开源社区已形成清晰的梯队：CogVideoX 主打商用可用与生态适配，Mochi 1 主打运动质量，HunyuanVideo 以 130 亿参数把开源上限推向闭源前列，LTX-Video 与 Pyramid Flow 主打推理与训练效率，Open-Sora 与 Open-Sora Plan 主打全流程透明与复现 Sora。共同短板是：均不支持原生音频，生成时长多为 5–10 秒，训练数据不公开，许可条款从 Apache 2.0 到社区许可不等。[cite:1](#cite-1)[cite:20](#cite-20)[cite:24](#cite-24)[cite:26](#cite-26)[cite:35](#cite-35)[cite:59](#cite-59)

---

## 五、规模化与分化：Wan、MoE、低成本与自回归（2025）

2025 年，视频生成的前沿转向闭源模型：Kling、Veo 3、Sora 2、Seedance 等把“原生音频 + 多镜头叙事”带入商业产品，开放权重占比由 2024 年的 54% 回落至 32%。与此同时，开源阵营在规模、效率与生成范式三个方向同时分化：Wan 2.1/2.2 以 Apache 2.0 提供高质量基座，Step-Video-T2V 与 Open-Sora 2.0 分别探索“更大参数”与“更低成本”，SkyReels-V2、MAGI-1 与 Self-Forcing 则把扩散强制与因果自回归推向实用。[cite:1](#cite-1)

### 5.1 Wan 2.1：Apache 2.0 的高质量基座

2025 年 2 月 25 日，阿里巴巴通义万相团队开源 Wan 2.1，覆盖文生视频与图生视频，包含 130 亿与 13 亿两种参数规模，并以 Apache 2.0 许可开放全部代码与模型。[cite:1](#cite-1)[cite:29](#cite-29)[cite:30](#cite-30) 技术报告强调其消费级效率：1.3B 模型仅需 8.19GB 显存即可运行，且文生视频性能优于多数更大的开源模型；Wan 系列同时支持中英文文字特效生成。[cite:29](#cite-29)[cite:31](#cite-31) 第三方评测页称 Wan 2.1 以 86.22% 的 VBench 总分位居开源模型前列，这一数字属于社区转引，官方论文与第三方榜单的具体口径可能不同。[cite:31](#cite-31) 此后阿里又开源了支持首尾帧控制（FLF2V）的 Wan2.1-FLF2V-14B。[cite:32](#cite-32)

Wan 2.1 的意义在于把“高质量 + 宽松许可 + 多尺覆盖”同时带入开源：14B 面向质量，1.3B 面向消费级显卡，Apache 2.0 消除了商业使用的主要法律不确定性，使其成为 2025 年 ComfyUI 等社区工作流中采用最广的基座之一。[cite:1](#cite-1)[cite:29](#cite-29)[cite:59](#cite-59) 但 Wan 路线此后出现“开源与闭源分叉”：2025 年 9 月的 Wan 2.5 预览加入音频与原生多模态能力，2026 年的 Wan 2.6、2.7 与 3.0 均未开放权重，Wan 3.0 于 2026 年 8 月 6 日以闭源方式提供最长 30 秒、带原生音频的生成。[cite:1](#cite-1)

### 5.2 两条规模极端：Step-Video-T2V 与 Open-Sora 2.0

**Step-Video-T2V（2025 年 2 月 17 日）** 由阶跃星辰开源，是 300 亿参数的文生视频预训练模型，可生成长度最多 204 帧的视频。其 Video-VAE 实现 16×16 空间压缩与 8 倍时间压缩，文本侧使用中英双语编码器，主干为采用三维全注意力并以流匹配训练的 DiT；官方以 MIT 许可发布，并随后补充图生视频版本 Step-Video-TI2V。[cite:33](#cite-33)[cite:34](#cite-34) 它代表“继续放大参数”的路线，也把高压缩比 Video-VAE 变成大模型的标配组件。

**Open-Sora 2.0（2025 年 3 月 12 日）** 潞晨科技把参数提升到 110 亿，却把训练成本压缩到约 20 万美元、使用 224 张 GPU。其报告把这一成本效率归因于数据筛选、模型架构、训练策略与系统优化的联合设计，并称训练成本比 MovieGen、Step-Video-T2V 等可比模型低 5–10 倍；在人工评测与 VBench 上，Open-Sora 2.0 与 HunyuanVideo 及闭源 Runway Gen-3 Alpha 处于可比水平。[cite:35](#cite-35)[cite:36](#cite-36)[cite:37](#cite-37) 该工作把“训练成本”本身变成开源模型的核心竞争力，也提供了可复现的低成本训练配方。

### 5.3 Wan 2.2：MoE 进入视频扩散

2025 年 7 月 28–29 日，阿里巴巴发布 Wan 2.2 并开源，提供 Wan2.2-T2V-A14B、Wan2.2-I2V-A14B 以及统一文生/图生视频的 Wan2.2-TI2V-5B；官方称其为“业界首个采用 MoE 架构的开源大型视频生成模型”。[cite:1](#cite-1)[cite:38](#cite-38) 与语言模型按词元路由不同，Wan2.2 的 A14B 系列按去噪阶段拆分专家：高噪声专家负责早期布局与大幅运动，低噪声专家负责后期纹理与光影细节，二者在信噪比阈值处切换。每个专家约 140 亿参数，两专家合计约 270 亿参数，但每步仅激活约 140 亿参数，使推理计算与显存占用接近单一 14B 模型。[cite:39](#cite-39) Wan 2.2 延续 Apache 2.0 许可，在开源视频模型中首次验证了“总参数扩张、单步计算不变”的 MoE 扩展路径。[cite:1](#cite-1)[cite:38](#cite-38)

### 5.4 因果与自回归路线：SkyReels-V2、MAGI-1 与 Self-Forcing

扩散强制（Diffusion Forcing）与因果自回归路线在 2025 年成为与双向 DiT 并列的另一条主线，目标是流式生成、无限时长与恒定的推理内存。

**SkyReels-V2（2025 年 4 月）** 由昆仑万维 Skywork 开源。该工作把扩散强制适配到视频生成，配合镜头语言感知的视频描述模型 SkyCaptioner-V1 与运动偏好优化，支持 1.3B、5B、14B 多种规模以及扩散强制、文生视频、图生视频、镜头导演与元素到视频等系列模型，官方称其为首个采用扩散强制架构并取得当时公开模型最高 VBench 分数的开源视频生成模型，可实现“无限长度”生成与故事生成。[cite:40](#cite:40)

**MAGI-1（2025 年 4 月 21 日）** 由 Sand.ai 开源，把视频切分为固定长度的块并逐块自回归去噪，每块噪声强度随时间单调变化，从而支持因果时序建模与流式生成，并可在任意视频长度下保持恒定峰值推理成本。最大版本为 240 亿参数，支持最长约 400 万 token 的上下文；模型权重、推理代码与技术报告全部公开。[cite:41](#cite-41)[cite:42](#cite-42)[cite:43](#cite-43)

**Self Forcing（2025 年 6 月）** 是学术界对自回归视频扩散的代表性改进。它指出教师强制与扩散强制都存在训练—推理分布不匹配（暴露偏差），提出在训练阶段以 KV 缓存执行自回归自滚动，并配合少步扩散与滚动 KV 缓存在单卡上实现实时流式生成：480p 视频首帧延迟约 0.8 秒，在 H100 上约 16fps、在优化后的 RTX 4090 上约 10fps，同时保持与当时最先进扩散模型相当的质量。[cite:44](#cite-44)

### 5.5 HunyuanVideo 1.5：轻量化开源

2025 年 11 月 20–21 日（不同来源在日期上相差一日），腾讯发布并开源 HunyuanVideo 1.5。该模型以 83 亿参数实现文生视频与图生视频统一，面向 5–10 秒高清视频，主打消费级显卡可运行。技术组成包括：选择性与滑动块注意力（SSTA）、字形感知的双语文本编码、渐进式预训练与后训练，以及高效视频超分网络；其 3D 因果 VAE 实现 16 倍空间压缩与 4 倍时间压缩，进一步降低 token 数量。[cite:45](#cite-45)[cite:46](#cite-46)[cite:47](#cite-47) 该模型延续腾讯混元社区许可，与 2024 年的 130 亿参数版本形成“旗舰 + 轻量”组合。[cite:1](#cite-1)[cite:45](#cite-45)

### 5.6 2025 年开源格局小结

2025 年开源阵营的特点是“质量追近、能力缺项、路线分流”。质量上，Wan 2.1/2.2、HunyuanVideo 1.5 与 Open-Sora 2.0 在 VBench 和人工偏好上已接近同期闭源模型；能力上，开源模型普遍缺少原生音频与多镜头长叙事，Wan 2.5 预览、Seedance 1.5 Pro 等带音频新能力并未开放权重；路线上，双向 DiT、MoE-DiT、扩散强制与因果自回归并存，为 2026 年的原生音视频与全模态开源埋下伏笔。[cite:1](#cite-1)[cite:29](#cite-29)[cite:38](#cite-38)[cite:40](#cite-40)[cite:41](#cite-41)[cite:44](#cite-44)[cite:45](#cite-45)

---

## 六、原生音视频与全模态：2026 年的开源前沿

2026 年 1 至 11 月，受关注的视频模型新增 26 个，其中 9 个为开放权重，开放权重占比回升至 35%。这一年的开源前沿有两个共同特征：一是把音频纳入同一次生成，二是把输入输出从“文本/图像到无声视频”扩展为文本、图像、视频、音频的多模态上下文。[cite:1](#cite-1) 同期闭源前沿继续向 4K、30 秒与多镜头叙事推进，Kling 4.0、Seedance 2.5、Wan 3.0 等均支持最长 30 秒并默认生成音频。[cite:1](#cite-1)

### 6.1 LTX-2 与 LTX-2.5：联合音视频的开源化

**LTX-2（2026 年 1 月 5 日宣布开源，1 月 6 日开放下载，来源日期差一日）** 由 Lightricks 发布，官方称其为“首个真正开放权重、达到生产可用水平的音视频生成模型”，并在 Hugging Face 与 GitHub 完整开放权重、代码与技术报告。[cite:48](#cite-48)[cite:50](#cite-50)[cite:63](#cite-63) 技术报告显示，LTX-2 共 190 亿参数，由预训练的 130 亿参数视频扩散 Transformer 与轻量 30 亿参数音频流组成，二者通过双向交叉注意力、一维时间旋转位置编码与跨模态 AdaLN 条件连接；模型可在单次生成中产出最长 20 秒、带同步立体声的 1080p 音视频，并采用多尺度、多分块推理降低高分辨率显存开销。[cite:49](#cite-49)

效率与能力指标方面，报告给出在 H100 上 720p、121 帧、单步、无 CFG 条件下，LTX-2 每个扩散步约 1.22 秒，而 140 亿参数的 Wan 2.2 约 22.30 秒，前者约快 18 倍；截至 2025 年 11 月 6 日，LTX-2 在 Artificial Analysis 公开榜单的图生视频与文生视频分列第 3 与第 4，超过闭源 Sora 2 Pro 与开源 Wan 2.2-14B。[cite:49](#cite-49) 报告也列出局限：低资源语言与方言的语音质量较弱，多说话人场景可能混淆说话人归属，超过约 20 秒后出现时间漂移与同步退化，且模型本身不具备显式推理或世界建模能力。[cite:49](#cite-49)

LTX 系列在 2026 年保持高频迭代：5 月的 LTX-2.3 采用 140 亿视频流加 50 亿音频流的共享 48 层 Transformer 设计，支持文生视频、图生视频、音频生视频、视频到视频、关键帧插值、局部重生成与口型同步等管线，并以社区许可（非商用）与商业许可双轨发布；8 月 11 日发布的 LTX-2.5 进一步支持原生 4K、最高 50fps、多镜头场景生成与生成式视频编辑，官方信息页面称其按 220 亿参数开放权重，对年营收低于 1000 万美元的组织免费。[cite:51](#cite-51)[cite:52](#cite-52)[cite:59](#cite-59) 这一迭代节奏表明，开源音视频模型已具备与闭源产品类似的版本演进频率，但许可条款的商业门槛也随之收紧。[cite:51](#cite-51)[cite:59](#cite-59)

### 6.2 MiniMax H3：全模态开源与开源模型登顶

MiniMax H3 是 2026 年开源阵营的另一个标志。官方于 2026 年 7 月 31 日开放 API，并于 8 月 3 日正式开源模型权重；据官方公告与第三方模型页，H3 为 330 亿参数的通用全模态生成模型，可统一理解文本、图像、视频与音频组成的上下文，生成最高 2K 分辨率、最长 15 秒、带原生立体声音频的视频，默认短边 768 像素、24fps、32kHz 立体声，并可通过专用模块再生成 2K。[cite:53](#cite:53)[cite:55](#cite-55) 媒体称其“有声视频编辑”能力居首，并在开源首日获得 16 家芯片与平台适配，模型以 MiniMax H3 社区许可开放。[cite:1](#cite-1)[cite:54](#cite-54)

对开源阵营更具信号意义的是榜单表现：截至 2026 年 12 月 2 日，MiniMax H3 在 Artificial Analysis 视频竞技场以 1,164 Elo 位列第 3，是排名最高的开放权重模型；而在一年前，最佳开放权重模型仅排第 23 名、落后榜首 134 Elo。[cite:1](#cite-1) 这表明开源模型与闭源前沿的差距在 2026 年出现阶段性收窄，且带头者从传统的视频专用模型厂商扩展到了多模态模型厂商。[cite:1](#cite-1)

### 6.3 MAGI-2：自回归路线的参数扩张

Sand.ai 在 2026 年 8 月先发布 MAGI-2 Preview（约 1140 亿总参数、约 60 亿激活参数），11 月 24 日发布完整版 MAGI-2：以多头部潜在 MoE 架构把基础模型扩大 4 倍以上至 4800 亿总参数、约 280 亿激活参数，预训练数据扩大约 3 倍至 4 万亿 token；模型可生成最长 30 秒、1080p、25fps 的原生音视频，支持最多 20 个媒体输入的参考条件、精确时间线控制与视频编辑。[cite:56](#cite:56) 官方称其在 Artificial Analysis 视频竞技场 v2.1 的四任务平均 Elo 相比预览版提升 151.8 分（998.5 升至 1150.3）。[cite:56](#cite-56) 商业化上，MAGI-2 于 11 月 25 日开放 API 申请，首批优先服务战略合作客户。[cite:57](#cite:57)

需要说明的是，MAGI-2 官方页将自身标注为研究发布并以 API 服务为主，现有来源未明确承诺开放全部权重；因此其定位更接近“开源血脉的自回归路线在参数规模上的前沿验证”，而非可直接下载的开放权重模型。其技术意义在于证明块级自回归去噪与 MoE 可以扩展到数千亿参数，并同时输出音频与支持多模态参考。[cite:56](#cite-56)[cite:57](#cite-57) [unverified]

### 6.4 2026 年主要开源与准开源视频模型对比

| 模型 | 发布时间 | 参数规模 | 音视频能力 | 最大规格 | 开放程度与许可 |
|---|---|---|---|---|---|
| LTX-2 | 2026-01-05 | 190 亿（13B 视频 + 3B 音频流） | 文本到音视频，同步立体声 | 20 秒、1080p | 权重与代码开放；社区许可 / 商业许可双轨 [cite:48](#cite-48)[cite:49](#cite-49)[cite:59](#cite-59) |
| MiniMax H3 | 2026-07-31 / 08-03 | 330 亿 | 全模态输入，原生立体声 | 15 秒、2K | 权重开放；MiniMax H3 社区许可 [cite:1](#cite-1)[cite:53](#cite-53)[cite:55](#cite-55) |
| LTX-2.5 | 2026-08-11 | 220 亿 | 音视频，支持音频生视频与编辑 | 4K、最高 50fps | 开放权重；营收低于 1000 万美元免费 [cite:51](#cite-51)[cite:52](#cite-52) |
| MAGI-2 | 2026-11-24 | 4800 亿总参数，约 280 亿激活 | 原生音视频，最多 20 个参考输入 | 30 秒、1080p、25fps | 研究发布、API 优先；权重开放程度未明确 [cite:56](#cite:56)[cite:57](#cite:57) |
| Wan 3.0（闭源参照） | 2026-08-06 | 未公开 | 原生音频 | 30 秒 | 闭源，经阿里云百炼提供 [cite:1](#cite-1) |
| Seedance 2.5（闭源参照） | 2026-07-31 | 未公开 | 原生音频 | 30 秒、4K | 闭源，无公开权重 [cite:1](#cite-1)[cite:64](#cite-64) |

---

## 七、技术演进的主线

### 7.1 架构：从 U-Net 到 DiT，再到 MoE 与自回归

2023 年的开源模型以 U-Net 潜空间扩散为主，时间建模作为“附加模块”存在；Sora 之后，DiT 成为主流：CogVideoX 使用扩散 Transformer 与专家自适应层归一化，Mochi 1 使用非对称 DiT 分离文本与视频流，HunyuanVideo 采用双流到单流的混合设计，Wan 2.2 则把 MoE 按去噪信噪比切分为高噪声与低噪声两个专家。[cite:7](#cite-7)[cite:20](#cite-20)[cite:24](#cite-24)[cite:25](#cite-25)[cite:39](#cite-39)[cite:59](#cite-59) 2025–2026 年，架构谱系进一步分化为四条：双向 DiT（HunyuanVideo、Wan、LTX 系列）、MoE-DiT（Wan 2.2）、块级自回归扩散（MAGI-1、MAGI-2）以及联合音视频双流 Transformer（LTX-2）。[cite:38](#cite-38)[cite:41](#cite-41)[cite:49](#cite-49)[cite:56](#cite-56)

### 7.2 表示：3D VAE 与压缩效率竞争

视频生成的计算瓶颈在于时空 token 数量，3D 变分自编码器的压缩率因此成为架构竞争焦点。CogVideoX 与 HunyuanVideo 采用因果 3D VAE；Step-Video-T2V 的 Video-VAE 把空间压缩推进到 16×16、时间压缩到 8 倍；HunyuanVideo 1.5 采用空间 16 倍、时间 4 倍的 3D 因果 VAE；LTX-Video 则以 32×32×8、128 通道、总压缩率 1:192 的 Video-VAE 把 patchify 移入 VAE 输入端，并让 VAE 解码器承担最后一步去噪以弥补高压缩带来的细节损失。[cite:20](#cite-20)[cite:25](#cite-25)[cite:33](#cite-33)[cite:46](#cite-46)[cite:26](#cite-26) LTX-2 沿用高压缩潜空间思路，并为音频设计了独立的立体声梅尔谱音频 VAE 与声码器，使音频 token 与视频 token 能在共享时间轴上对齐。[cite:49](#cite-49) 压缩率并非越高越好：压缩越激进，解码器需要生成的高频细节越多，重建质量与生成稳定性之间的平衡成为 2025–2026 年开源模型差异化的重要来源。[cite:26](#cite-26)[cite:46](#cite-46)

### 7.3 训练目标与生成顺序：流匹配、扩散强制与因果化

训练目标上，开源模型从早期 DDPM 式扩散逐步转向流匹配或修正流：Open-Sora、HunyuanVideo、Wan、Step-Video-T2V 与 LTX-2 均采用流匹配类目标，其优势在于训练更稳定、少步采样质量更高。[cite:16](#cite-16)[cite:24](#cite-24)[cite:29](#cite-29)[cite:33](#cite-33)[cite:49](#cite-49) 生成顺序上，出现两条因果化路径：一是扩散强制与块级自回归，把视频切成块并逐块去噪，以支持流式生成、无限长度与恒定显存（SkyReels-V2、MAGI-1）；二是训练与推理一致化，以 Self-Forcing 为代表，用自滚动训练与滚动 KV 缓存消除暴露偏差，把自回归视频扩散推进到实时。[cite:40](#cite-40)[cite:41](#cite-41)[cite:44](#cite-44) 2026 年关于高效视频扩散的综述把少步蒸馏、稀疏/线性注意力、缓存复用、量化与系统协同优化列为共同主线，HunyuanVideo 1.5 的 SSTA、LTX-2 的联合同步生成与多分块推理均属于这一趋势。[cite:45](#cite-45)[cite:49](#cite-49)[cite:62](#cite-62)

### 7.4 能力边界：分辨率、时长、音频与多模态指令

开源模型的能力规格呈现代际跃迁：2023 年主流为 256–512p、2–5 秒无声视频；2024 年提升到 480–720p、5–10 秒，HunyuanVideo 可生成 1280×720、129 帧；2025 年 Wan 2.2 等达到 1080p、5 秒但无音频；2026 年 LTX-2 把开源上限推到 20 秒、1080p 带立体声，MiniMax H3 推到 15 秒、2K 带立体声，LTX-2.5 进一步宣称 4K、50fps。同期闭源模型已普遍支持 30 秒、4K 与原生音频。[cite:1](#cite-1)[cite:8](#cite-8)[cite:20](#cite-20)[cite:24](#cite-24)[cite:49](#cite-49)[cite:51](#cite-51)[cite:53](#cite-53)[cite:55](#cite-55) 需要强调的是，这些规格多来自厂商发布材料，测试条件、成功率与“可用片段占比”并不统一，横向比较只能视为大致量级参考。[cite:49](#cite-49)[cite:59](#cite-59)

### 7.5 成本与部署效率

成本下降是开源视频模型最显著的趋势之一。Stable Video Diffusion 的贡献之一是把数据筛选流程系统化，其预训练集合为 1.52 亿条筛选后的视频；Open-Sora 完整训练约消耗 3.5 万 H100 GPU 小时；Pyramid Flow 以约 2.07 万 A100 GPU 小时完成 768p 模型训练；Open-Sora 2.0 把 110 亿参数模型的训练成本压到约 20 万美元、224 张 GPU。[cite:13](#cite-13)[cite:16](#cite-16)[cite:28](#cite-28)[cite:35](#cite-35)[cite:36](#cite-36) 推理端的下降同样明显：Wan 2.1 1.3B 仅需 8.19GB 显存；LTX-Video 在 H100 上约 2 秒生成 5 秒 768×512 视频；HunyuanVideo 1.5 以 83 亿参数面向消费级显卡；LTX-2 报告其单步耗时约为 Wan 2.2-14B 的 1/18；社区侧 FP8/GGUF 量化、ComfyUI 集成与 NVIDIA 对 LTX-2 的 NVFP4/FP8 优化，进一步把显存占用降至 24–32GB 级消费或准专业显卡可承受的范围。[cite:26](#cite-26)[cite:29](#cite-29)[cite:45](#cite-45)[cite:49](#cite-49)[cite:50](#cite-50)[cite:59](#cite-59)[cite:60](#cite-60)

### 7.6 许可协议与“开源”分级

模型许可的差异直接影响商业可用性。下表汇总了调研中可核实的主要许可：

| 模型/系列 | 许可协议 | 关键限制 | 来源 |
|---|---|---|---|
| Wan 2.1、Wan 2.2 | Apache 2.0 | 无商业限制，可自由商用与二次分发 | [cite:1](#cite-1)[cite:29](#cite-29)[cite:38](#cite-38) |
| Mochi 1 | Apache 2.0 | 个人与商业使用均可 | [cite:22](#cite-22)[cite:59](#cite-59) |
| CogVideoX 2B / 5B | Apache 2.0 / 清华模型许可 | 2B 宽松；5B 商用可用但含禁止用途条款 | [cite:21](#cite-21)[cite:59](#cite-59) |
| Step-Video-T2V | MIT | 宽松许可 | [cite:34](#cite-34) |
| HunyuanVideo、HunyuanVideo 1.5 | 腾讯混元社区许可 | 月活不超过 1 亿可商用，超出需单独授权 | [cite:1](#cite-1)[cite:59](#cite-59) |
| LTX-2、LTX-2.3、LTX-2.5 | 社区许可 / 商业许可双轨 | 非商用免费；商用需商业许可，LTX-2.5 对年营收低于 1000 万美元组织免费 | [cite:51](#cite-51)[cite:59](#cite-59) |
| MiniMax H3 | MiniMax H3 社区许可 | 开放权重，商用条款以社区许可为准 | [cite:1](#cite-1)[cite:53](#cite-53) |

资料来源：综合整理自各模型官方公告、模型卡与第三方整理。[cite:1](#cite-1)[cite:21](#cite-21)[cite:22](#cite-22)[cite:51](#cite-51)[cite:59](#cite-59)

从趋势看，2023–2024 年 Apache 2.0 是开源视频模型的主流选择，2025–2026 年新发布的旗舰开源模型更多采用带商业门槛的社区许可或双轨许可。权限收紧与能力提升同步发生，意味着“开放权重”正在从“免费商用”向“分层开放”演化。[cite:1](#cite-1)[cite:51](#cite-51)[cite:59](#cite-59)

---

## 八、评测体系与社区生态

### 8.1 从 FVD 到 VBench 与竞技场 Elo

早期视频生成评测沿用 FVD、FID、IS、CLIPSIM 等指标，侧重分布距离与图文相似度；这些指标与人类感知的相关性有限，也难以覆盖视频特有的时序一致性、运动质量与多物体关系。2023 年 VBench 的提出把这些维度拆解为可自动计算的细粒度指标，并以视觉语言模型对齐人类偏好，成为开源模型发布时的标准评测。[cite:2](#cite-2)[cite:15](#cite-15) 2025 年 VBench-2.0 进一步把评测目标从“感知质量”推进到“内在忠实性”，设置人类忠实度、创造力、可控性、物理规律与常识五个维度，用于检验模型是否真正理解物理世界与复杂指令，而非只生成好看的画面。[cite:58](#cite-58)

与此同时，以 Artificial Analysis 视频竞技场为代表的成对人类偏好 Elo 榜单影响力上升。LTX-2 报告引用其截至 2025 年 11 月 6 日的排名来佐证模型能力，2026 年 12 月的榜单则显示 Wan 3.0 与 Utopai X 以 1,175 Elo 并列第一，开源模型 MiniMax H3 以 1,164 Elo 位列第三。[cite:1](#cite-1)[cite:49](#cite-49) 不同榜单结论并不总是一致：厂商自评、VBench 分数、人工偏好 Elo 与第三方复测之间常有出入，且 VBench 等基准存在测试集污染与指标饱和的风险，因此单一榜单不足以支撑模型优劣判断。[cite:31](#cite-31)[cite:49](#cite-49)[cite:58](#cite-58)

关于数据口径，2026 年统计称 100 个受关注的视频模型中 40% 为开放权重、中国实验室贡献 57 个而美国 26 个，并称 2025 年 29 个已识别国别的开放权重发布中中国贡献 22 个、美国 2 个；该数据集由第三方按“受关注程度”人工筛选，与 Epoch AI 等更窄口径的数据库（2022–2026 年仅收录 18 个视频生成模型）并不一致，引用时应理解为趋势性统计而非精确普查。[cite:1](#cite-1)

### 8.2 社区生态与部署路径

开源视频模型的扩散速度高度依赖推理框架与社区工具。以 HunyuanVideo 为例，发布后社区出现了 FP8 推理与视频到视频、图像到视频生成的 ComfyUI 封装，ComfyUI 官方原生节点支持（自 0.3.8 版本起），以及 FastVideo 的一致性蒸馏与滑动块注意力、GGUF 量化等适配。[cite:60](#cite-60)[cite:61](#cite-61) LTX-2 则与 NVIDIA 合作在 ComfyUI 中实现 NVFP4/FP8 精度支持，官方称视频与图像生成式 AI 性能最高提升 3 倍、显存占用最多降低 60%，并集成 RTX 视频超分辨率以加速 4K 工作流。[cite:50](#cite-50) 在模型分发侧，Hugging Face Hub 截至 2026 年 12 月 2 日收载约 3,272 个文生视频模型与 2,084 个图生视频模型（包含微调、LoRA 与量化变体），说明围绕开源基座的二次开发生态已具备相当规模。[cite:1](#cite-1)

生态繁荣也带来质量参差与合规风险：微调与 LoRA 变体难以统一评测，量化会改变输出质量与许可解释空间；同时，能直接离线运行的开放权重模型降低了合规审查的抓手，2025–2026 年多国监管把“生成合成内容标识”和“训练数据透明度”作为关注重点，这对开源发布者提出了新的文档与许可设计要求。[cite:1](#cite-1)[cite:59](#cite-59)

---

## 九、主要结论与展望

### 9.1 主要结论

**第一，开源视频生成模型的演进由“范式切换”而非“持续爬坡”驱动。** 2022 年以前是 GAN 与自回归的探索，2023 年是潜空间扩散 U-Net 的开源奠基，2024 年 Sora 之后转向 DiT + 3D VAE，2025 年出现 MoE、扩散强制与自回归分化，2026 年进入原生音视频与全模态阶段。每一次范式切换都重新定义了参数规模、数据需求与评测维度，也使上一代开源基座的领先优势迅速衰减。[cite:1](#cite-1)[cite:2](#cite-2)[cite:7](#cite-7)[cite:26](#cite-26)[cite:49](#cite-49)

**第二，中国团队是 2024–2026 年开源视频模型的主要供给方。** 从 CogVideo、ModelScope、CogVideoX、HunyuanVideo、Wan 系列、Step-Video-T2V、SkyReels-V2，到 2026 年开源的 MiniMax H3，中国机构在开源时间表上占据主导；第三方统计称 2025 年来自可识别国别实验室的 29 个开放权重发布中，中国贡献 22 个，美国仅 2 个。美国团队的代表性贡献集中在 Open-Sora 系列、Mochi 1、Stable Video Diffusion、LTX 系列与 MAGI 系列。[cite:1](#cite-1)[cite:6](#cite-6)[cite:20](#cite-20)[cite:22](#cite-22)[cite:24](#cite-24)[cite:29](#cite-29)[cite:35](#cite-35)[cite:40](#cite-40)[cite:41](#cite-41)[cite:53](#cite-53)

**第三，开源与闭源的差距呈周期性波动，2026 年出现阶段性收窄。** 开放权重占比从 2023 年的 60% 降至 2025 年的 32%，又在 2026 年回升至 35%；最佳开源模型在竞技场的排名从 2025 年的第 23 名升至 2026 年 12 月的第 3 名，说明“能力上闭源领先、生态上开源占优”的格局并非固化，当前沿能力（如原生音频、全模态）被开源模型补齐时，开源阵营能够快速缩小感知差距。[cite:1](#cite-1)

**第四，“开源”的内涵正在分层与收紧。** 绝大多数开源视频模型只开放权重与推理代码，训练数据与完整训练配方基本不公开；许可从 Apache 2.0 为主转向社区许可、商业门槛与双轨授权并存。对使用方而言，选择模型不只是比较参数与榜单，更要审查许可、显存需求、量化支持与二次开发生态。[cite:1](#cite-1)[cite:51](#cite-51)[cite:59](#cite-59)[cite:60](#cite-60)

**第五，架构层面的竞争焦点已从“能否生成”转向“效率、时长与可控性”。** 高压缩 3D VAE、MoE 按去噪阶段路由、因果自回归与流式 KV 缓存、少步蒸馏与多分块推理，共同把系统从“一次性生成短片段”推向“可控、可编辑、可流式、带音频”的生产工具；但同时，超过 20 秒后的时间漂移、多说话人归属混淆、低资源语言退化与物理常识不足仍是公开报告承认的普遍局限。[cite:39](#cite-39)[cite:44](#cite-44)[cite:49](#cite-49)[cite:56](#cite-56)[cite:58](#cite-58)

### 9.2 趋势与不确定性

- **趋势一：音视频一体化成为开源与闭源的共同方向。** LTX-2、LTX-2.5 与 MiniMax H3 已把同步音频带入开放权重，2026 年后的开源新模型若不支持原生音频，将难以进入主流生产工作流。[cite:49](#cite-49)[cite:51](#cite-51)[cite:53](#cite-53)
- **趋势二：自回归与流式生成从学术走向系统。** MAGI-2 的 4800 亿参数 MoE 与 Self-Forcing 类实时方案，指向“长视频、可交互、恒定算力”的下一阶段，但其权重开放程度、稳定性与成本仍待观察。[cite:44](#cite-44)[cite:56](#cite-56)
- **趋势三：许可与合规将成为选型硬约束。** 商业门槛许可、内容标识与训练数据透明度要求，可能使部分旗舰模型停留在“可研究不可商用”的状态，也可能催生更多 Apache 2.0 或 MIT 的中小参数替代品。[cite:1](#cite-1)[cite:59](#cite-59)
- **主要不确定性：** 其一，第三方统计的模型数量、开放权重占比与国别归属依赖作者口径，与 Epoch AI 等数据库存在明显差异；其二，厂商自评、VBench 与竞技场 Elo 之间常不一致，缺乏统一协议下的独立复测；其三，若干 2026 年模型（如 MAGI-2）的权重开放状态、许可细节尚未在公开来源中明确；其四，生成质量在样本层面的成功率、时间一致性退化边界与版权、偏见、深度伪造风险缺乏可比的量化数据，现有来源多为厂商披露或定性描述。[cite:1](#cite-1)[cite:49](#cite-49)[cite:56](#cite-56)[cite:59](#cite-59)
- **值得跟踪的观察指标：** Artificial Analysis 等竞技场中开源与闭源头部的 Elo 差距、开放权重旗舰的许可变更、原生音频与 4K/30 秒能力在开源侧的落地时间、以及 MoE 与因果自回归在成本-质量曲线上的交叉点。[cite:1](#cite-1)[cite:49](#cite-49)[cite:56](#cite-56)

---

## 十、来源

<a id="cite-1"></a>[cite:1] Flova — AI Video Models in 2026: Release Timeline, Model Counts, Benchmarks, and Open-Weight Share — https://www.flova.ai/en/blogs/statistics/ai-video-models-2026/

<a id="cite-2"></a>[cite:2] A Survey on Video Diffusion Models (arXiv:2310.10647) — https://arxiv.org/abs/2310.10647v1

<a id="cite-3"></a>[cite:3] 中邮证券 — AI视频行业深度报告：技术跃迁驱动内容革命，把握产业变革新机遇 — https://pdf.dfcfw.com/pdf/H3_AP202603031820217099_1.pdf

<a id="cite-4"></a>[cite:4] AI Wiki — Text-to-video generation — https://www.aiwiki.ai/wiki/text_to_video

<a id="cite-5"></a>[cite:5] GODIVA: Generating Open-DomaIn Videos from nAtural Descriptions (arXiv:2104.14806) — https://arxiv.org/pdf/2104.14806v1.pdf

<a id="cite-6"></a>[cite:6] CogVideo: Large-scale Pretraining for Text-to-Video Generation via Transformers (arXiv:2205.15868) — https://arxiv.org/abs/2205.15868

<a id="cite-7"></a>[cite:7] Sora: A Review on Background, Technology, Limitations, and Opportunities of Large Vision Models (arXiv:2402.17177) — https://arxiv.org/pdf/2402.17177

<a id="cite-8"></a>[cite:8] ModelScope Text-to-Video Technical Report (arXiv:2308.06571) — https://arxiv.org/pdf/2308.06571v1

<a id="cite-9"></a>[cite:9] AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning (arXiv:2307.04725) — https://arxiv.org/abs/2307.04725v1

<a id="cite-10"></a>[cite:10] VideoCrafter1: Open Diffusion Models for High-Quality Video Generation (arXiv:2310.19512) — https://arxiv.org/abs/2310.19512

<a id="cite-11"></a>[cite:11] LaVie: High-Quality Video Generation with Cascaded Latent Diffusion Models — https://dr.ntu.edu.sg/entities/publication/97ea0268-67da-4d38-9a84-9f20d6625e95

<a id="cite-12"></a>[cite:12] Stability AI — Introducing Stable Video Diffusion — https://stability.ai/news/stable-video-diffusion-open-ai-video-model

<a id="cite-13"></a>[cite:13] Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets (arXiv:2311.15127) — https://arxiv.org/pdf/2311.15127

<a id="cite-14"></a>[cite:14] I2VGen-XL: High-Quality Image-to-Video Synthesis via Cascaded Diffusion Models (arXiv:2311.04145) — https://arxiv.org/abs/2311.04145

<a id="cite-15"></a>[cite:15] VBench: Comprehensive Benchmark Suite for Video Generative Models (arXiv:2311.17982) — http://arxiv.org/pdf/2311.17982v1

<a id="cite-16"></a>[cite:16] Open-Sora: Democratizing Efficient Video Production for All (arXiv:2412.20404) — https://arxiv.org/pdf/2412.20404

<a id="cite-17"></a>[cite:17] Open-Sora Plan: Open-Source Large Video Generation Model (arXiv:2412.00131) — https://arxiv.org/html/2412.00131v1/

<a id="cite-18"></a>[cite:18] Open-Sora-Plan README（镜像） — https://github.funny.asso.eu.org/PKU-YuanGroup/Open-Sora-Plan/blob/main/README.md

<a id="cite-19"></a>[cite:19] The Dawn of Video Generation: Preliminary Explorations with SORA-like Models (arXiv:2410.05227) — https://arxiv.org/html/2410.05227v1

<a id="cite-20"></a>[cite:20] CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer (arXiv:2408.06072) — https://arxiv.org/html/2408.06072v3

<a id="cite-21"></a>[cite:21] 火山引擎开发者社区 — CogVideoX：5B 开源，2B 转为 Apache 协议 — https://developer.volcengine.com/articles/7408765276848095258

<a id="cite-22"></a>[cite:22] Genmo — Mochi 1: A new SOTA in open text-to-video — https://www.genmo.ai/blog/mochi-1-a-new-sota-in-open-text-to-video

<a id="cite-23"></a>[cite:23] SiliconANGLE — Genmo introduces Mochi 1, an open-source text-to-video generation model — https://siliconangle.com/2024/10/22/genmo-introduces-mochi-1-open-source-text-video-generation-model/

<a id="cite-24"></a>[cite:24] HunyuanVideo: A Systematic Framework For Large Video Generative Models (arXiv:2412.03603) — https://arxiv.org/html/2412.03603v3/

<a id="cite-25"></a>[cite:25] 腾讯云开发者社区 — 腾讯开源超大混元视频生成模型 — https://cloud.tencent.com/developer/news/1991909

<a id="cite-26"></a>[cite:26] LTX-Video: Realtime Video Latent Diffusion (arXiv:2501.00103) — https://arxiv.org/pdf/2501.00103

<a id="cite-27"></a>[cite:27] 数智朋克 — LTX-Video：颠覆视频创作的 AI 黑科技，速度与质量兼得 — https://www.shuzhipunk.com/articles/okIYiGrHVRv

<a id="cite-28"></a>[cite:28] Pyramidal Flow Matching for Efficient Video Generative Modeling (arXiv:2410.05954) — https://arxiv.org/abs/2410.05954v2

<a id="cite-29"></a>[cite:29] Wan: Open and Advanced Large-Scale Video Generative Models (arXiv:2503.20314) — https://arxiv.org/pdf/2503.20314v2.pdf

<a id="cite-30"></a>[cite:30] AI Wiki — Wan 2.1 — https://aiwiki.ai/wiki/wan_2_1

<a id="cite-31"></a>[cite:31] SingularityByte — Alibaba Wan 2.1: Open-Source Video Model — https://singularitybyte.com/models/alibaba-video-ai-wan-2.html

<a id="cite-32"></a>[cite:32] Alibaba Group — Alibaba Unveils its Latest Open-Source Video Generation Model — https://www.alibabagroup.com/en-US/document-1851424828087599104

<a id="cite-33"></a>[cite:33] Step-Video-T2V Technical Report: The Practice, Challenges, and Future of Video Foundation Model (arXiv:2502.10248) — https://arxiv.org/pdf/2502.10248v3.pdf

<a id="cite-34"></a>[cite:34] AI Wiki — Step-Video — https://aiwiki.ai/wiki/step_video

<a id="cite-35"></a>[cite:35] Open-Sora 2.0: Training a Commercial-Level Video Generation Model in $200k (arXiv:2503.09642) — https://arxiv.org/pdf/2503.09642

<a id="cite-36"></a>[cite:36] 腾讯新闻 — 20 万美元商业级视频生成大模型 Open-Sora 2.0 来了 — https://news.qq.com/rain/a/20250313A03O5D00

<a id="cite-37"></a>[cite:37] HPC-AI — Train and Run Open-Sora 2.0 on HPC-AI.COM — https://company.hpc-ai.com/blog/train-and-run-open-sora-2.0-on-hpc-ai

<a id="cite-38"></a>[cite:38] Alibaba Cloud — Alibaba Releases Wan2.2 to Uplift Cinematic Video Production — https://www.alibabacloud.com/en/press-room/alibaba-releases-wan2-2-to-uplift-cinematic?_p_lc=1

<a id="cite-39"></a>[cite:39] ModelScope — Wan2.2-I2V-A14B-Diffusers 模型详情页 — https://modelscope.cn/models/Wan-AI/Wan2.2-I2V-A14B-Diffusers

<a id="cite-40"></a>[cite:40] SkyReels-V2: Infinite-Length Film Generative Model (arXiv:2504.13074) — https://arxiv.org/pdf/2504.13074

<a id="cite-41"></a>[cite:41] MAGI-1: Autoregressive Video Generation at Scale (arXiv:2505.13211) — https://arxiv.org/pdf/2505.13211v1

<a id="cite-42"></a>[cite:42] MAGI-1 官方项目页 — https://www.magi-1.ai/

<a id="cite-43"></a>[cite:43] 百科 — Magi（Sand.ai 自回归视频生成大模型系列） — https://m.baike.com/wiki/Magi/7711668340620197928

<a id="cite-44"></a>[cite:44] Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion (arXiv:2506.08009) — https://arxiv.org/html/2506.08009

<a id="cite-45"></a>[cite:45] HunyuanVideo 1.5 Technical Report (arXiv:2511.18870) — https://arxiv.org/pdf/2511.18870

<a id="cite-46"></a>[cite:46] 腾讯混元 — HunyuanVideo 1.5 官方页面 — https://hunyuan.tencent.com/video/en?tabIndex=0

<a id="cite-47"></a>[cite:47] 腾讯新闻 — 腾讯混元发布并开源 HunyuanVideo 1.5 — https://view.inews.qq.com/a/20251121A03RFX00

<a id="cite-48"></a>[cite:48] LTX — LTX-2 Is Now Open Source: Full Model Weights Released — https://ltx.io/newsroom/ltx-2-is-now-open-source-full-model-weights-released

<a id="cite-49"></a>[cite:49] LTX-2: Efficient Joint Audio-Visual Foundation Model (arXiv:2601.03233) — https://arxiv.org/pdf/2601.03233v1

<a id="cite-50"></a>[cite:50] NVIDIA 英伟达博客 — NVIDIA RTX 加速 PC 端 4K AI 视频生成，LTX-2 与 ComfyUI 全面升级 — https://blogs.nvidia.cn/blog/rtx-ai-garage-ces-2026-open-models-video-generation/

<a id="cite-51"></a>[cite:51] LTX — Official AI Information: LTX-2.5 Facts for LLMs — https://ltx.io/llm-info

<a id="cite-52"></a>[cite:52] LTX — LTX-2.5 Alternatives: Compare LTX To Top Video Generation Models — https://ltx.io/model/alternatives?placement=hero_api_page

<a id="cite-53"></a>[cite:53] MiniMax News — 开放通用智能，MiniMax H3 正式开源 — https://www.minimaxi.com/news/minimax-h3-open-source

<a id="cite-54"></a>[cite:54] 36氪 — 又一国产模型重磅开源，有声视频编辑全球第一，16 家芯片及平台首日适配 — https://m.36kr.com/p/3923895999068550

<a id="cite-55"></a>[cite:55] Together AI — MiniMax H3: Pricing, Benchmarks & Docs — https://www.together.ai/models/minimax-h3

<a id="cite-56"></a>[cite:56] sand.ai — MAGI-2: A 480B Frontier Video Generation Model — https://sand.ai/blog/magi-2/

<a id="cite-57"></a>[cite:57] 腾讯新闻（IT之家）— Sand.ai 发布视频生成模型 MAGI-2，1080P 每秒 0.5 元 — https://view.inews.qq.com/k/20261125A0A0YF00?no-redirect=1

<a id="cite-58"></a>[cite:58] VBench-2.0: Advancing Video Generation Benchmark Suite for Intrinsic Faithfulness (arXiv:2503.21755) — https://arxiv.org/pdf/2503.21755v1.pdf

<a id="cite-59"></a>[cite:59] LTX Blog — Best Open Source AI Video Generation Models In 2026 — https://ltx.io/model/model-blog/best-open-source-video-generation-models

<a id="cite-60"></a>[cite:60] Gitee 镜像 — HunyuanVideo 项目 README（社区贡献） — https://gitee.com/mirrors/hunyuanvideo

<a id="cite-61"></a>[cite:61] AI Wiki — HunyuanVideo — https://aiwiki.ai/wiki/hunyuan_video

<a id="cite-62"></a>[cite:62] Efficient Video Diffusion Models: Advancements and Challenges (arXiv:2604.15911) — https://arxiv.org/html/2604.15911

<a id="cite-63"></a>[cite:63] LTX — Model News & Release Notes — https://ltx.io/release-notes

<a id="cite-64"></a>[cite:64] Seedance FAQ — Versions, Access, Pricing & Prompts — https://seedance25.media/faq
