# 文生图（T2I）与图生图（I2I）领域发展脉络调研报告

## 摘要

- 文生图（Text-to-Image，T2I）与图生图（Image-to-Image，I2I）分别研究“由文本生成图像”与“以输入图像为基础生成新图像”。两条路线在 2014–2020 年由 GAN 与条件 GAN 奠基，在 2021 年由 DALL-E 带入自回归与大规模数据时代，在 2022 年由 GLIDE、DALL-E 2、Imagen、Stable Diffusion 完成向扩散模型的范式迁移，并在 2023 年进入可控生成与商业爆发期。[cite:5](#cite-5)[cite:13](#cite-13)[cite:19](#cite-19)[cite:20](#cite-20)[cite:22](#cite-22)[cite:24](#cite-24)
- 2024 年是架构转型年：Diffusion Transformer（DiT）、多模态 DiT（MMDiT）与 Rectified Flow/Flow Matching 取代 U-Net + DDPM 成为主流，Stable Diffusion 3、FLUX.1、SD3.5 与 Imagen 3 是代表；开放权重与闭源 API 形成双轨竞争。[cite:30](#cite-30)[cite:33](#cite-33)[cite:36](#cite-36)[cite:35](#cite-35)[cite:31](#cite-31)
- 2025 年是“原生多模态与统一编辑”年：GPT-4o 将图像生成内建于语言模型，Gemini 以 Nano Banana 系列主打图像编辑与角色一致性，FLUX.1 Kontext、Qwen-Image、Seedream 4.0、HunyuanImage 3.0、Z-Image 与 FLUX.2 把“生成 + 编辑 + 多图参考”合入单一模型。[cite:58](#cite-58)[cite:69](#cite-69)[cite:71](#cite-71)[cite:77](#cite-77)[cite:82](#cite-82)[cite:89](#cite-89)[cite:88](#cite-88)[cite:73](#cite-73)
- 2026 年前沿转向“先思考、再生成、可分层编辑、可交付生产”：GPT Image 2 引入推理与联网检索，Nano Banana 3 与 Seedream 5.0 Pro 支持对象隔离、图层拆分与透明背景，Qwen-Image-3.0 面向超长文本与复杂版式，FLUX 3.1 Image 强调 3 秒级生成编辑与 4K 输出。[cite:60](#cite-60)[cite:62](#cite-62)[cite:67](#cite-67)[cite:85](#cite-85)[cite:81](#cite-81)[cite:75](#cite-75)
- 图生图已从早期的像素级翻译（超分、修复、上色、风格迁移）扩展为五层能力栈：像素级变换、结构与姿态控制、文本指令编辑、参考图/身份一致性、多轮与分层可交付编辑；ControlNet、InstructPix2Pix、IP-Adapter、DreamBooth、LoRA、SDEdit 是这一栈的技术基石。[cite:6](#cite-6)[cite:25](#cite-25)[cite:26](#cite-26)[cite:37](#cite-37)[cite:38](#cite-38)[cite:39](#cite-39)[cite:40](#cite-40)[cite:42](#cite-42)
- 评测体系从 FID、CLIPScore 等分布/对齐指标，发展为 GenEval、T2I-CompBench、DPG-Bench、HPSv2 等细粒度与偏好基准，再扩展到 GEdit-Bench、ImgEdit、GenEval 2、GEditBench v2 与 GenArena；人类竞技场（LMArena、Artificial Analysis）成为模型排名的重要参考，但存在基准漂移、投票人群偏差与厂商自评口径不一致等问题。[cite:52](#cite-52)[cite:53](#cite-53)[cite:54](#cite-54)[cite:55](#cite-55)[cite:56](#cite-56)[cite:57](#cite-57)[cite:108](#cite-108)
- 采用规模已进入“周级十亿张”量级，但统计口径差异显著：第三方汇总称 OpenAI 在 2026 年 11 月每周生成约 40 亿张图像、Google Nano Banana 系列累计生成超过 500 亿张；Vercel AI Gateway 2026 年 6 月数据显示 GPT Image 与 Nano Banana 两大家族合计占该网关图像生成的 92%。这些数字来自特定平台或第三方汇编，不能直接外推为全市场总量。[cite:96](#cite-96)[cite:97](#cite-97)[cite:68](#cite-68)
- 主要争议集中在版权与训练数据、深度伪造与内容标识、开源许可限制、长文本渲染与编辑一致性、以及榜单饱和与评测失真；欧盟《人工智能法》第 50 条透明度义务于 2026 年进入扩大实施阶段，Getty Images 诉 Stability AI 案则体现了“模型是否存储侵权复制件”这一法律争点的复杂性。[cite:101](#cite-101)[cite:102](#cite-102)[cite:103](#cite-103)[cite:106](#cite-106)[cite:107](#cite-107)

---

## 技术演进图谱（Mermaid）

文生图与图生图的演进按主导范式划分为五个阶段：条件 GAN 与 CNN 翻译奠基、扩散模型接管、可控生成与商业爆发、原生多模态与统一编辑、思考式生成与分层编辑。图中节点标注“年份 · 名称”并附一句定位，箭头表示技术之间的继承、替代或融合关系。演进的主动力是条件建模能力与生成主干的换代：条件信号从类别、语义图与边缘扩展到自然语言、参考图与对话上下文，主干从 U-Net 加 DDPM 迁移到 DiT、MMDiT 与 Rectified Flow，文生图与图生图最终汇合为同一套统一条件生成能力栈。

> 图例：蓝色 = 关键论文｜绿色 = 关键模型或系统｜橙色 = 关键技术报告、规范或评测｜粉色 = 里程碑事件。

```mermaid
flowchart LR
  subgraph SG1["阶段一 · 奠基期（2014–2020）"]
    direction TB
    A["2017 · pix2pix<br/>U-Net 加 PatchGAN 统一条件图像翻译 · CVPR 2017"]:::paper
    B["2017 · CycleGAN<br/>循环一致性损失移除配对数据要求 · ICCV 2017"]:::paper
    C["2017 · StackGAN 与 AttnGAN<br/>两阶段堆叠与词级注意力开启 GAN 文生图"]:::paper
    D["2020 · DDPM<br/>去噪扩散模型在图像质量上首次逼近 GAN"]:::paper
  end
  subgraph SG2["阶段二 · 扩散转型期（2021–2022）"]
    direction TB
    E["2021 · DALL-E<br/>dVAE 分词加自回归 Transformer 的大规模文生图"]:::model
    F["2021 · LDM 论文<br/>潜空间扩散与交叉注意力条件注入"]:::paper
    G["2021 · SDEdit<br/>加噪强度成为保留原图程度的编辑旋钮"]:::paper
    H["2022 · DALL-E 2<br/>CLIP 潜变量加两阶段扩散并支持变体与编辑"]:::model
    I["2022 · Imagen<br/>冻结 T5-XXL 作文本编码器并提出 DrawBench"]:::model
    J["2022 · Stable Diffusion<br/>开放权重并可在消费级显卡运行"]:::model
    K["2022 · DiT<br/>纯 Transformer 主干替代 U-Net 并呈现扩展规律"]:::paper
  end
  subgraph SG3["阶段三 · 可控与商业期（2023–2024）"]
    direction TB
    L["2023 · ControlNet<br/>零卷积可训练分支注入边缘、深度与姿态条件"]:::paper
    M["2023 · SDXL<br/>U-Net 扩大约三倍并原生支持 1024 分辨率"]:::model
    N["2023 · GenEval 与 T2I-CompBench<br/>细粒度组合与能力分解评测基准"]:::report
    O["2024 · SD3<br/>MMDiT 与 Rectified Flow 完成架构换代"]:::model
    P["2024 · FLUX.1<br/>120 亿参数 MMDiT 开放权重新标杆"]:::model
    Q(["2024 · 里程碑：DiT 与流匹配成为主流<br/>SD3 与 FLUX.1 完成架构换代"]):::milestone
  end
  subgraph SG4["阶段四 · 统一多模态期（2025）"]
    direction TB
    R["2025 · GPT-4o 原生图像生成<br/>图像生成成为语言模型的原生输出"]:::model
    S["2025 · Nano Banana<br/>Gemini 2.5 Flash Image 主打快速编辑与角色一致性"]:::model
    T(["2025 · 里程碑：原生多模态与统一编辑<br/>生成、编辑与多图参考合入单一模型"]):::milestone
  end
  subgraph SG5["阶段五 · 推理与生产期（2026）"]
    direction TB
    U["2026 · GPT Image 2<br/>先思考再画的推理式图像模型"]:::model
    V["2026 · Nano Banana 3<br/>对象隔离、图层拆分与透明背景交付"]:::model
    W["2026 · Qwen-Image-2.0 技术报告<br/>全能图像生成基础模型统一生成与编辑"]:::report
    X(["2026 · 里程碑：思考式生成与分层编辑<br/>评测扩展到编辑一致性与人类对齐"]):::milestone
  end
  A -->|"非配对扩展"| B
  A -->|"翻译到编辑"| G
  D -->|"扩散模型基础"| F
  D -->|"像素空间扩散"| I
  F -->|"潜空间扩散"| J
  G -->|"重绘强度机制"| J
  C -->|"扩散替代 GAN"| J
  E -->|"路线切换"| H
  J -->|"U-Net 控制分支"| L
  J -->|"U-Net 扩容"| M
  M -->|"架构换代"| O
  K -->|"Transformer 主干"| O
  O -->|"MMDiT 与流匹配"| P
  O --> Q
  P --> Q
  Q -->|"原生多模态转向"| R
  R --> T
  S --> T
  T -->|"先思考再生成"| U
  S -->|"系列迭代"| V
  W --> X
  N -->|"评测维度升级"| X
  U --> X
  V --> X
  classDef paper fill:#e0e7ff,stroke:#1a56db,color:#1e293b
  classDef model fill:#d1fae5,stroke:#059669,color:#1e293b
  classDef report fill:#fef3c7,stroke:#d97706,color:#1e293b
  classDef milestone fill:#fce7f3,stroke:#db2777,color:#1e293b
```

```mermaid
timeline
  title 关键里程碑时间线
  2015 : AlignDRAW 提出 : 以说明文字为条件生成图像的首批尝试
  2017 : pix2pix 与 CycleGAN : 图像翻译范式确立并走向非配对
  2017 : StackGAN 与 AttnGAN : GAN 文生图进入多阶段与注意力时代
  2020 : DDPM 提出 : 扩散模型在质量上首次逼近 GAN
  2021 : DALL-E 发布 : 大规模自回归文生图进入公众视野
  2021 : LDM 论文 : 潜空间扩散把计算量降低约一个数量级
  2022 : Stable Diffusion : 开放权重让文生图走向大众化
  2022 : DALL-E 2 与 Imagen : 扩散模型全面超越 GAN 文生图
  2023 : ControlNet 与 SDXL : 可控生成与商业爆发同步到来
  2024 : SD3 与 FLUX.1 : DiT 与流匹配取代 U-Net 成为主流
  2025 : GPT-4o 原生图像生成 : 图像生成内建于语言模型
  2026 : GPT Image 2 : 先思考再画的推理式生成上线
  2026 : Nano Banana 3 : 对象隔离、图层拆分与透明背景交付
```

## 一、概念界定与研究范围

### 1.1 文生图与图生图的定义

文生图（Text-to-Image，T2I）指以自然语言描述为条件生成二维图像，学习条件分布 \(p(\text{image}\mid\text{text})\)；图生图（Image-to-Image，I2I，常写作 img2img）指以输入图像为起点，在保留部分内容的前提下改变风格、分辨率、内容、布局或语义，输出转换后的图像。两者的共同点在于“条件生成”，区别在于条件信号从纯文本扩展为图像、掩码、边缘、深度、姿态、参考图或其组合。[cite:5](#cite-5)[cite:27](#cite-27)[cite:47](#cite-47)

从系统视角看，典型文生图模型包含文本编码器、生成器（扩散模型、Transformer 或混合架构）与解码器三部分；典型图生图模型在生成器之前增加图像编码与条件注入路径，并通过加噪强度、掩码、适配器或统一的多模态序列把原图信息传入生成过程。随着原生多模态模型出现，文本与图像输入被编码到同一上下文，生成与编辑开始共享同一套参数与推理流程，“文生图”和“图生图”的边界因此变得模糊。[cite:5](#cite-5)[cite:27](#cite-27)[cite:54](#cite-54)[cite:62](#cite-62)

### 1.2 与相邻任务的边界

- **文生图与文生视频**：两者共享扩散/流匹配骨干、文本编码器与偏好对齐技术，但视频生成还需建模时间一致性与运动；2024 年后 DiT 与 Video Diffusion 的兴盛相互带动，此处仅在技术演进部分说明其交叉影响，不展开视频生成模型谱系。[cite:5](#cite-5)[cite:30](#cite-30)
- **图生图与图像编辑**：狭义的图生图包括超分辨率、去噪、上色、去模糊等“保持结构的内容变换”；图像编辑更强调语义层面的增删改、替换、重绘与指令遵循。两者可视为同一能力栈的不同层次。[cite:27](#cite-27)[cite:50](#cite-50)
- **图生图与定制化生成**：DreamBooth、Textual Inversion、LoRA 等方法通过少样本微调或适配器让模型记住特定主体或风格，推理时再以文本或参考图生成新图，属于“个性化/主体驱动生成”，在能力上连接文生图与图生图。[cite:49](#cite-49)[cite:40](#cite-40)[cite:41](#cite-41)[cite:42](#cite-42)
- **文生图与统一多模态模型**：2024 年后出现 Chameleon、Transfusion、Show-o、Emu3、Janus 等理解—生成统一模型；2025–2026 年 GPT Image、Gemini、Qwen-Image、HunyuanImage 3.0 等进一步把生成、编辑、推理与语言理解放在同一模型或同一训练框架中。[cite:51](#cite-51)[cite:89](#cite-89)[cite:62](#cite-62)

### 1.3 分析框架与阶段划分

报告按时间与技术范式双维度组织，并把“文生图”“图生图”“统一多模态生成”作为三条交叉线索。阶段划分如下，具体时间节点因不同研究者、厂商与统计口径而略有差异，正文在关键处标注来源与争议。

| 阶段 | 时间范围 | 主导范式 | 文生图代表 | 图生图/编辑代表 |
|---|---|---|---|---|
| 奠基期 | 2014–2020 | 条件 GAN、CNN 翻译网络、神经风格迁移 | StackGAN、AttnGAN | pix2pix、CycleGAN、SPADE、SRGAN |
| 扩散转型期 | 2021–2022 | 自回归 + 扩散模型，潜变量扩散 | DALL-E、GLIDE、DALL-E 2、Imagen、Stable Diffusion | SDEdit、Palette、Stable Diffusion img2img/inpainting [cite:25](#cite-25)[cite:26](#cite-26)[cite:24](#cite-24) |
| 可控与商业期 | 2023–2024 | U-Net Diffusion → DiT/MMDiT + Rectified Flow | SDXL、DALL-E 3、Midjourney、SD3、FLUX.1、SD3.5 | ControlNet、InstructPix2Pix、IP-Adapter、DreamBooth、LoRA、FLUX.1 Tools [cite:37](#cite-37)[cite:38](#cite-38)[cite:39](#cite-39)[cite:28](#cite-28)[cite:29](#cite-29)[cite:33](#cite-33)[cite:36](#cite-36) |
| 统一多模态期 | 2025 | 原生多模态、统一生成编辑、多图参考 | GPT-4o/GPT Image 1.x、Nano Banana、Seedream 4.0、Qwen-Image、FLUX.2 | FLUX.1 Kontext、Qwen-Image-Edit、Seedream 4.0 编辑、Nano Banana 系列 [cite:58](#cite-58)[cite:69](#cite-69)[cite:71](#cite-71)[cite:82](#cite-82)[cite:73](#cite-73) |
| 推理与生产期 | 2026 | 思考式生成、分层/矢量编辑、效率分层 | GPT Image 2.x、Nano Banana 2/3、Seedream 5.0/5.5、Qwen-Image 2.x/3.0、FLUX 3.1、Midjourney V8/V9 | 对象隔离、图层拆分、透明背景、多轮一致性、4K/8K 与开放权重小模型 [cite:60](#cite-60)[cite:67](#cite-67)[cite:85](#cite-85)[cite:81](#cite-81)[cite:75](#cite-75)[cite:46](#cite-46) |

---

## 二、前史：条件生成与图像翻译的奠基（2014–2020）

### 2.1 从 Caption 到像素：早期注意力生成

文本到图像的第一批神经网络尝试出现在 2015–2016 年。AlignDRAW 把 DRAW 的循环注意力机制扩展到以说明文字为条件，生成 32×32 的模糊图像；随后 Reed 等人的生成对抗文本到图像合成工作在 CUB 鸟类与 Oxford-102 花卉数据集上生成 64×64 图像，首次展示了“以自然语言控制视觉内容”的可行性，但画面仍远离照片级真实。[cite:1](#cite-1)[cite:2](#cite-2)[cite:5](#cite-5)

### 2.2 文生图的 GAN 时代：StackGAN 与 AttnGAN

2017–2020 年，GAN 成为文生图的主流。StackGAN 采用两阶段堆叠结构，先生成 64×64 草图再精炼到 256×256，把“草稿—精修”的思想引入文本条件生成；AttnGAN 引入词级注意力机制，使生成器在绘制不同区域时关注提示中的对应单词；MirrorGAN、DM-GAN、ControlGAN 等工作继续引入字幕重建一致性、动态记忆与通道级注意力。GAN 方法在 CUB、Oxford-102、MS-COCO 等受限领域取得明显进展，但受限于训练稳定性与多模态数据规模，难以泛化到开放域长提示，分辨率通常止步于 256×256。[cite:3](#cite-3)[cite:4](#cite-4)[cite:5](#cite-5)

### 2.3 图生图的 GAN 时代：pix2pix、CycleGAN 与 SPADE

图生图的现代化始于 pix2pix（2016 年 11 月公开预印本，CVPR 2017）。它把 U-Net 生成器、PatchGAN 判别器与 L1 重建损失组合为标准框架，将语义图转照片、边缘图转照片、上色、补全等任务统一为“图像到图像的条件映射”。pix2pix 的关键贡献不仅是结果，更是把“通用架构 + 对抗学习到的损失函数”确立为图像翻译范式，降低了对任务专用损失设计的依赖。[cite:6](#cite-6)[cite:27](#cite-27)

CycleGAN（2017 年 3 月公开预印本，ICCV 2017）进一步移除了配对数据要求，通过两个生成器与两个判别器构成双向映射，并用循环一致性损失约束 \(F(G(x))\approx x\)、\(G(F(x))\approx y\)；其“马转斑马”“夏天转冬天”演示广泛传播，使非配对图像翻译成为独立子领域。随后 pix2pixHD 把分辨率推向百万像素，StarGAN 用单一网络处理多域转换，MUNIT 解耦内容与风格编码，SPADE（GauGAN）以空间自适应归一化实现语义图到高保真照片的合成。[cite:7](#cite-7)[cite:27](#cite-27)[cite:8](#cite-8)

### 2.4 图像修复、超分、上色与风格迁移

与文本条件生成并行，图生图在低层视觉与图像修复方向积累了另一条谱系：

- **超分辨率**：SRGAN 结合对抗训练与 VGG 感知损失，首次实现 4 倍照片级超分，揭示纯像素均方误差会导致过度平滑；ESRGAN 改进残差稠密块与判别器，Real-ESRGAN 用高阶退化合成处理真实世界的模糊、压缩与噪点，成为流行的开源放大工具。扩散模型后来通过 SR3 与各类条件扩散继续推进这一方向。[cite:9](#cite-9)[cite:10](#cite-10)[cite:27](#cite-27)
- **神经风格迁移**：Gatys 等人用 VGG 特征的内容损失与 Gram 矩阵风格损失，在测试时优化图像以融合照片内容与名画风格；其后前馈网络把优化成本摊销到单次推理，推动实时风格迁移。[cite:11](#cite-11)[cite:27](#cite-27)
- **图像修复与补全**：从 PartialConv、DeepFill 的门控卷积，到 EdgeConnect 的“先补边缘再填色”，再到 LaMa 的快速傅里叶卷积全局感受野，修复模型逐步具备处理大掩码与高分辨率的能力；2022 年后 Stable Diffusion Inpaint 与 FLUX.1 Fill 将扩散修复带入主流创作工具。[cite:12](#cite-12)[cite:27](#cite-27)
- **上色与去噪**：Zhang 等人把上色建模为量化颜色分类，以表达模糊区域的不确定性；DeOldify 等工具曾广泛用于老照片与胶片修复，如今这类任务被纳入扩散编辑的通用能力。[cite:27](#cite-27)

### 2.5 自回归与离散 Token 路线：DALL-E 与 Parti

2021 年 1 月，OpenAI 发布 DALL-E，首次展示大规模文本—图像生成系统：用离散 VAE（dVAE）把 256×256 图像压缩为 32×32 的 1024 个图像 token，词表大小 8192，再训练 120 亿参数的自回归 Transformer 联合预测文本 token 与图像 token，并用 CLIP 对候选样本重排。DALL-E 能按“牛油果形状的扶手椅”等组合提示生成图像，引发公众对文生图的第一轮大规模关注。[cite:5](#cite-5)[cite:13](#cite-13)

2022 年 6 月，Google 的 Parti 把自回归路线扩展到 200 亿参数，使用 ViT-VQGAN 图像分词器，展示出较平滑的规模扩展曲线；同期 Meta 的 Make-A-Scene 引入可选的分割图条件，Google 的 Muse 用掩码 token 预测替代从左到右的自回归以提升速度。自回归路线与语言模型天然同构，适合统一多模态序列建模，但推理需要逐 token 采样，计算开销与顺序误差累积问题突出。[cite:5](#cite-5)[cite:14](#cite-14)

### 2.6 扩散模型的理论准备：DDPM、DDIM 与无分类器引导

扩散模型的思想可追溯至 Sohl-Dickstein 等人 2015 年的工作，而 2020 年的 DDPM 把前向加噪过程与学习去噪的马尔可夫链结合，在图像生成质量上首次逼近 GAN；DDIM 提出非马尔可夫确定性采样，显著减少采样步数并支持可逆潜变量编辑；Dhariwal 与 Nichol 的分类器引导证明了引导采样在质量上的潜力；Ho 与 Salimans 的无分类器引导（Classifier-Free Guidance，CFG）通过同时训练条件与无条件预测，在推理时线性外推条件与非条件分支，成为此后文生图与文生视频最通用的条件增强技术。[cite:15](#cite-15)[cite:16](#cite-16)[cite:17](#cite-17)[cite:19](#cite-19)

2021 年 12 月，Stable Diffusion 背后的潜变量扩散（Latent Diffusion Model，LDM）工作提出：先用预训练自编码器把图像压缩到潜空间，再在潜空间上做扩散，并通过交叉注意力注入文本、草图等条件。潜变量扩散将计算量降低约一个数量级，使 512×512 或更高分辨率的文生图能够在消费级显卡上训练与推理，为 Stable Diffusion 的开源与普及奠定基础。[cite:18](#cite-18)[cite:5](#cite-5)

### 2.7 阶段小结

| 方向 | 2014–2017 代表作 | 2018–2020 代表作 | 主要局限 |
|---|---|---|---|
| 文生图（GAN） | StackGAN、AttnGAN | MirrorGAN、DM-GAN、ControlGAN | 分辨率低（多 ≤256×256）、开放域泛化弱 [cite:3](#cite-3)[cite:4](#cite-4)[cite:5](#cite-5) |
| 文生图（自回归） | — | DALL-E、Parti（2021–2022） | 分辨率与 token 数受限、采样慢 [cite:13](#cite-13)[cite:14](#cite-14) |
| 图生图（GAN/CNN） | pix2pix、CycleGAN、SRGAN | pix2pixHD、SPADE、ESRGAN | 多为域内/任务专用、缺乏开放文本指令能力 [cite:6](#cite-6)[cite:7](#cite-7)[cite:8](#cite-8)[cite:9](#cite-9)[cite:10](#cite-10) |
| 修复与低层视觉 | 神经风格迁移、DeepFill | LaMa、Real-ESRGAN | 大掩码与复杂语义场景仍受限 [cite:11](#cite-11)[cite:12](#cite-12) |
| 生成模型基础 | DDPM（2020） | DDIM、CFG（2021–2022） | 尚未与大规模文本条件结合 [cite:15](#cite-15)[cite:16](#cite-16)[cite:17](#cite-17) |

资料来源：综合整理自原始论文与综述。[cite:5](#cite-5)[cite:27](#cite-27)[cite:47](#cite-47)

---

## 三、2021–2022：扩散模型接管与文生图大众化

### 3.1 GLIDE：文本条件扩散的第一次高质量展示

2021 年 12 月，OpenAI 的 GLIDE 将引导扩散用于文本条件图像合成：训练 35 亿参数的基础扩散模型与 15 亿参数的上采样模型，在 CLIP 引导与无分类器引导之间做系统比较，并以人类评估证明无分类器引导在照片真实感与文本一致性上更受偏好。GLIDE 还专门微调了文本条件的图像修复能力，并可与 SDEdit 结合把草图转成真实感编辑，第一次较完整地展示了“用自然语言迭代修改图像”的交互形态。[cite:19](#cite-19)

GLIDE 的局限同样清晰：未优化版本在单张 A100 上生成一张图约需 15 秒，仍远慢于 GAN 的单次前向；面对高度异常或复杂的提示会失败；作者也较早注意到深度伪造与虚假信息风险，并公开了经过数据过滤的小模型供研究。这些取舍在后续 DALL-E 2、Stable Diffusion 与各类开放模型中以不同方式被重新处理。[cite:19](#cite-19)

### 3.2 DALL-E 2：CLIP 潜变量与两阶段扩散

2022 年 4 月 6 日，OpenAI 发布 DALL-E 2。与 DALL-E 的自回归 token 预测不同，DALL-E 2 采用两阶段扩散：先由先验模型 \(P(z_i\mid y)\) 从文本生成 CLIP 图像嵌入，再由解码器 \(P(x\mid z_i,y)\) 从该嵌入生成图像，并接两个扩散上采样器把 64×64 提升到 256×256 与 1024×1024。训练时对 CLIP 嵌入做分类器无引导式丢弃，解码器同时接收可选的文本条件。[cite:20](#cite-20)[cite:21](#cite-21)

CLIP 潜变量的引入带来两个结构性后果：其一，图像生成被分解为“语义先验 + 视觉解码”，语言对齐与图像细节可以分别扩展；其二，由于 CLIP 嵌入可被反转，模型天然支持图像变体（variations）与基于文本的编辑，这使“图生图”从像素翻译扩展到语义编辑。DALL-E 2 公布的 1024×1024 生成能力，以及“鳄梨扶手椅”等示例，让文生图真正进入公众视野。[cite:20](#cite-20)[cite:21](#cite-21)

### 3.3 Imagen：语言模型作为文本编码器

2022 年 5 月，Google 发布 Imagen。其关键发现是：在纯文本语料上预训练的大语言模型（T5-XXL）作为文本编码器，对图文对齐的效果远好于单纯扩大图像扩散模型；Imagen 使用冻结的 T5-XXL 编码文本，先在 64×64 像素空间扩散，再用两个超分扩散模型升至 256×256 与 1024×1024，并结合无分类器引导与新的采样技术。[cite:22](#cite-22)

Imagen 在未使用 COCO 训练的情况下报告零样本 COCO FID-30K 为 7.27，显著优于 GLIDE 的 12.4 与同期 DALL-E 2 的 10.4（论文报告口径）；人类评估认为其图文对齐达到与 COCO 参考图像相当的水平。论文同时提出 DrawBench 提示集，系统评估组合性、数量、空间关系、复杂提示与罕见词等维度，这一“按能力维度构造提示”的评测思想影响了后续 GenEval、T2I-CompBench 与 DPG-Bench。[cite:22](#cite-22)[cite:52](#cite-52)[cite:53](#cite-53)

### 3.4 Stable Diffusion：潜变量扩散与开源大众化

2022 年 8 月 22 日，Stability AI 与慕尼黑大学、Runway 等合作方发布 Stable Diffusion。其技术基础是 2021 年 12 月的潜变量扩散（LDM）论文：借助预训练自编码器把图像压缩到潜空间，在潜空间训练扩散模型，并用交叉注意力引入文本条件；相比像素空间扩散，这一设计把计算量降低约一个数量级，使 512×512 生成可以在消费级 GPU 上运行。[cite:18](#cite-18)[cite:23](#cite-23)[cite:5](#cite-5)

Stable Diffusion 1.4 于 2022 年 8 月发布，1.5 于 2022 年 10 月发布；其检查点约 4GB，可在约 8GB 显存的消费级显卡上推理，模型以 CreativeML OpenRAIL-M 许可开放，训练数据来自 LAION-5B 等大规模图文对。开放的权重迅速催生社区微调模型、Web UI 与下游应用，使“本地运行、自由微调”成为与闭源 API 并行的另一条生态路线。[cite:5](#cite-5)[cite:23](#cite-23)[cite:24](#cite-24)

LAION-5B 本身包含约 58.5 亿个经 CLIP 过滤的图像—文本对，是 Stable Diffusion 等开放模型的重要数据基础；这种“网页抓取 + 自动过滤 + 开放权重”的组合在推动民主化的同时，也埋下了版权、隐私与有害内容治理的长期争议。[cite:24](#cite-24)[cite:23](#cite-23)[cite:48](#cite-48)

### 3.5 三条技术路线的同期对比

| 维度 | 自回归 + 离散 token | 像素空间扩散 | 潜变量扩散 |
|---|---|---|---|
| 代表模型 | DALL-E、Parti、Make-A-Scene、Muse | GLIDE、DALL-E 2、Imagen | LDM、Stable Diffusion |
| 生成方式 | 逐 token 预测，可接 CLIP 重排 | 逐步去噪，可接上采样扩散 | 潜空间逐步去噪，再解码到像素 |
| 优势 | 与语言模型同构、组合泛化好、易统一多模态 | 照片真实感与文本对齐强、引导成熟 | 计算效率高、消费级硬件可行、开源生态活跃 |
| 瓶颈 | 采样慢、误差累积、高分辨率 token 成本高 | 推理与训练算力大、像素空间高分辨率昂贵 | 依赖自编码器重建质量、对文本编码器与数据敏感 |
| 2022 年后的走向 | 并入统一多模态序列建模 | 高端闭源模型继续采用或与潜空间混合 | 成为开放模型与多数商业产品的主流基线 [cite:5](#cite-5)[cite:19](#cite-19)[cite:20](#cite-20)[cite:22](#cite-22)[cite:18](#cite-18) |

### 3.6 扩散时代的图生图：SDEdit、Palette 与原生 img2img

扩散模型不仅改变了文生图，也重新定义了图生图。SDEdit（2021 年 8 月）的核心做法是：对用户提供的草图、色块或粗糙图像先加入一定强度的高斯噪声，再从中间时间步开始反向扩散，使输出既保留输入结构又具备真实感；噪声强度成为“保留原图程度”的自然旋钮，这一机制后来成为 Stable Diffusion 等工具中 “img2img” 滑块和重绘强度的直接基础。[cite:25](#cite-25)[cite:27](#cite-27)

Palette（2021 年 11 月）则把上色、修复、外扩与 JPEG 压缩修复统一为一个条件扩散模型，在多个任务上超过专用 GAN 模型；Stable Diffusion 在发布时即内置原生图生图与修复模式，使“上传一张图 + 输入提示词 + 调整强度”成为开放生态最常用工作流之一。[cite:26](#cite-26)[cite:27](#cite-27)[cite:5](#cite-5)

### 3.7 商业化起点：Midjourney、DALL-E 2 与 Stable Diffusion 同台

2022 年 2 月，Midjourney 在 Discord 上线并发布 V1 模型，随后于 7 月 12 日开放公测；其艺术风格与社区共创机制使其成为最早形成订阅收入的图像生成产品之一。与之相对，DALL-E 2 走的是封闭 API + 邀请制路线，Stable Diffusion 走开放权重路线；三者在 2022 年下半年共同完成了文生图从“研究演示”到“大众产品”的跨越。[cite:44](#cite-44)[cite:5](#cite-5)

### 3.8 2022 年末的格局

到 2022 年底，行业形成了三个清晰事实：其一，扩散模型在照片真实感与文本对齐上全面超越 GAN 文生图；其二，潜变量扩散 + 开放权重让社区成为创新最快的一极；其三，图生图从早期任务专用模型转向以扩散为共同底座，img2img、inpainting、SDEdit 类编辑成为标准能力。与此同时，提示遵循、文字渲染、手部与复杂场景结构、训练数据版权等问题被集中暴露，直接构成 2023 年的研究议程。[cite:5](#cite-5)[cite:48](#cite-48)

---

## 四、2023：可控性革命与商业爆发

### 4.1 文生图基础模型的代际提升

2023 年，文生图模型从“能生成”转向“生成得更好、更可控、更能读懂提示”：

- **Stable Diffusion 2.x 与 SDXL**：SD 2.0/2.1 改用新的文本编码器与 VAE，质量提升但社区生态未及 1.5；2023 年 7 月的 SDXL 把 U-Net 扩大约三倍（约 26 亿参数），引入第二个文本编码器，原生支持 1024×1024 训练，并配以精炼模型进行后置图生图增强，公开基准显示其质量已可与当时的黑盒最先进模型竞争。[cite:28](#cite-28)[cite:5](#cite-5)
- **DALL-E 3**：OpenAI 在 2023 年 9 月公布 DALL-E 3，其核心方法是“用更好的图文描述训练”：先训练专用图像描述器，对训练集图像重新生成高描述性、准确的合成字幕，再用这些字幕训练文生图模型，显著改善提示遵循。DALL-E 3 还通过 ChatGPT 集成，把“对话式改图”推向大众用户。[cite:29](#cite-29)[cite:5](#cite-5)
- **Midjourney V5 与 V6**：Midjourney 在 2022 年 11 月发布 V4，2023 年 3 月发布 V5，2023 年 12 月发布 V6；V6 提升长提示理解、画面一致性与文本生成能力，并引入图像提示与 Remix 等能力。Midjourney 以美学质量与社区体验见长，在“付费图像生成”市场长期占据重要位置。[cite:44](#cite-44)[cite:45](#cite-45)
- **Adobe Firefly 与垂直玩家**：Adobe 于 2023 年 3 月 22 日发布 Firefly 家族，首期聚焦图像生成与文字特效，并强调与 Creative Cloud 工作流的整合；Ideogram 等初创公司以文字渲染与海报排版为差异点切入；Google 在 2023 年 12 月推出 Imagen 2。市场从“模型能力比拼”开始转向“模型 + 工作流 + 版权承诺 + 分发渠道”的综合竞争。[cite:43](#cite-43)[cite:5](#cite-5)

### 4.2 图生图的技术重心：从翻译到可控编辑

2023 年，图生图从“风格/域翻译”转向“可控生成与个性化”，出现了多层技术积累：

**第一层，结构条件控制。** ControlNet（2023 年 2 月）把预训练扩散模型的 U-Net 复制为可训练分支，通过零初始化卷积与锁定原模型连接，使边缘图、深度图、法线图、人体姿态、分割图等条件可以在不破坏原模型的情况下注入；它既支持单一条件，也支持多条件叠加，可在有或无文本提示时控制生成结构，成为 Stable Diffusion 生态最广泛使用的控制插件之一。[cite:37](#cite-37)

**第二层，文本指令编辑。** InstructPix2Pix（2022 年 11 月）用 GPT-3 生成编辑指令、再用 Stable Diffusion 生成编辑前后配对数据，训练扩散模型直接按自然语言指令修改图像，首次把“ instruct-based image editing ”做成通用监督任务；此外 Prompt-to-Prompt、Null-text Inversion、DiffEdit 等无训练方法通过操作交叉注意力或反转/掩蔽潜变量实现局部编辑，构成“零样本编辑”路线。[cite:38](#cite-38)[cite:27](#cite-27)

**第三层，主体与风格个性化。** DreamBooth（2022 年 8 月）用少量主体图像微调扩散模型，把特定对象绑定到稀有标识符；Textual Inversion（2022 年 8 月）学习新的伪词嵌入以表示概念；LoRA（2021 年提出）通过低秩分解高效微调大模型，使社区能在消费级硬件上训练角色、画风与姿势适配器。这些方法让“给一个参考主体，再生成不同场景”的图生图能力迅速普及。[cite:40](#cite-40)[cite:41](#cite-41)[cite:42](#cite-42)[cite:49](#cite-49)

**第四层，图像提示与参考条件。** IP-Adapter（2023 年 8 月）通过解耦交叉注意力，把参考图像作为图像提示与文本提示并列注入扩散模型，仅需约 2200 万新增参数即可复用已有模型，成为参考图驱动生成、风格迁移与角色一致性的通用组件。[cite:39](#cite-39)[cite:27](#cite-27)

### 4.3 开源生态与许可格局

2023 年，Stable Diffusion 社区形成以基础模型（SD 1.5/SDXL）、微调模型（Checkpoint、LoRA）、控制插件（ControlNet、IP-Adapter）、工作流工具（Web UI、ComfyUI 等）为核心的层级生态。其许可安排呈多样性：早期模型采用 CreativeML OpenRAIL-M，SDXL 等采用包含可接受使用政策的开放许可；这既降低了研究与个人创作门槛，也让“模型权重、微调产物与生成内容能否商用”成为企业与创作者必须逐项核对的问题。[cite:24](#cite-24)[cite:5](#cite-5)[cite:28](#cite-28)[cite:42](#cite-42)

### 4.4 版权争议进入公共议程

2023 年起，训练数据版权问题从学术讨论进入诉讼与监管。Getty Images 认为 Stability AI 的 Stable Diffusion 模型涉及版权、数据库权利、商标与仿冒等主张，并在英国提起诉讼；美国的多起艺术家与图像公司诉讼也围绕“使用受保护作品训练模型是否构成侵权”“模型权重是否属于侵权复制件”展开。这些争议在 2024–2026 年逐步形成判决与监管规则，详见第八章。[cite:101](#cite-101)[cite:102](#cite-102)[cite:48](#cite-48)

### 4.5 2023 年文生图与图生图能力矩阵

| 能力 | 2022 年状态 | 2023 年进展 | 代表工作 |
|---|---|---|---|
| 开放域文生图 | 扩散模型进入大众视野 | 美学与真实感快速提升，商业产品爆发 | SDXL、DALL-E 3、Midjourney V5/V6、Firefly [cite:28](#cite-28)[cite:29](#cite-29)[cite:44](#cite-44)[cite:43](#cite-43) |
| 提示遵循与文字渲染 | 复杂提示与长文本易失败 | 字幕重描述、双文本编码器、垂直文字模型改进 | DALL-E 3、SDXL、Ideogram [cite:29](#cite-29)[cite:28](#cite-28)[cite:5](#cite-5) |
| 结构/姿态控制 | 依赖专门模型或弱条件 | ControlNet 可插拔多条件控制 | ControlNet [cite:37](#cite-37) |
| 文本指令编辑 | 以图像翻译与风格迁移为主 | InstructPix2Pix + 无训练编辑 | InstructPix2Pix、Prompt-to-Prompt [cite:38](#cite-38)[cite:27](#cite-27) |
| 主体/风格个性化 | 需为每个主体重新训练模型 | DreamBooth、Textual Inversion、LoRA 平民化 | DreamBooth、LoRA [cite:40](#cite-40)[cite:42](#cite-42) |
| 参考图提示 | 需显式结构条件或微调 | IP-Adapter 等适配器实现图像提示 | IP-Adapter [cite:39](#cite-39) |
| 评测 | 以 FID、CLIPScore 为主 | GenEval、T2I-CompBench 等细粒度基准出现 | GenEval、T2I-CompBench [cite:52](#cite-52)[cite:53](#cite-53) |

资料来源：综合整理自各模型论文、官方公告与综述。[cite:5](#cite-5)[cite:47](#cite-47)

---

## 五、2024：DiT/Flow 架构转型与开放生态分化

### 5.1 从 U-Net 到 Transformer：扩散主干的换代

2022 年 12 月，Peebles 与 Xie 提出 DiT（Diffusion Transformer）：在潜空间把噪声图像切分为 patch，用纯 Transformer 替代 U-Net，并证明以 Gflops 衡量的前向计算量越大、FID 越低，呈现清晰的扩展规律。DiT 起初主要作为 ImageNet 类别条件生成的架构验证，2023 年被 PixArt 等文生图工作采用；2024 年，Stable Diffusion 3 与 FLUX.1 把它推向文生图主流。[cite:30](#cite-30)[cite:47](#cite-47)

Stable Diffusion 3 在 2024 年 2 月公布、3 月发布论文《Scaling Rectified Flow Transformers for High-Resolution Image Synthesis》。其核心改动包括：用 Rectified Flow 替代标准扩散目标，使噪声与数据由直线路径连接，从而支持更少步数采样；提出 MMDiT，为图像与文本 token 使用独立权重同时允许双向注意力；改进噪声采样时间表，让中间路径获得更高权重；采用 16 通道潜空间自编码器。论文报告其最大模型在人评中对视觉美学、提示遵循与文字排版的表现优于当时的闭源与开源模型；SD3 Medium 于 2024 年 6 月发布。[cite:33](#cite-33)[cite:34](#cite-34)[cite:5](#cite-5)

Black Forest Labs（由前 Stable Diffusion 核心成员创立）于 2024 年 8 月 1 日发布 FLUX.1 家族：120 亿参数的 MMDiT 架构、Rectified Flow 训练，提供闭源 API 的 [pro]、开放权重但非商用的 [dev]、以及 4 步蒸馏、Apache 2.0 许可的 [schnell]。FLUX.1 在细节、提示遵循与风格多样性上迅速成为开放模型的新标杆，也确立了 BFL 作为独立模型供应商的地位。[cite:36](#cite-36)[cite:5](#cite-5)

2024 年 10 月 22 日，Stability AI 发布 Stable Diffusion 3.5，包括 81 亿参数的 Large、蒸馏 4 步的 Large Turbo，以及 10 月 29 日追加的约 25 亿参数 Medium，并以 Stability AI Community License 免费供商业与非商业使用。Google 的 Imagen 3 于 2024 年 8 月公开论文，采用潜变量扩散并报告在质量评估中优于同期模型；DALL-E 3 则继续通过 ChatGPT 分发，Midjourney 于 2024 年 7 月 30 日发布 V6.1。[cite:35](#cite-35)[cite:31](#cite-31)[cite:5](#cite-5)[cite:45](#cite-45)

### 5.2 图生图与编辑：工具化与统一化的萌芽

2024 年的图生图生态呈现两条并行趋势。一方面，Stable Diffusion 插件生态继续成熟：ControlNet 结构化条件、IP-Adapter 图像提示、DreamBooth/LoRA 个性化、Inpainting/Outpainting 与超分放大被整合进 Web UI、ComfyUI 等工作流，形成可复用的“节点式”创作管线。另一方面，研究者开始尝试把多种图生图任务统一到一个模型：FLUX.1 Tools（2024 年 11 月）提供 FLUX.1 Fill（修复外扩）、Depth/Canny（结构与边缘条件）、Redux（图像变体）等专用工具；Emu Edit 把指令编辑视为多任务问题，覆盖十余种技能；OmniGen 等尝试在单一框架中处理文生图、编辑与条件生成。[cite:27](#cite-27)[cite:50](#cite-50)[cite:49](#cite-49)

在指令编辑数据侧，MagicBrush 等人工标注数据集为“自然语言指令—编辑前后图像”提供高质量监督，后续 GEdit-Bench、ImgEdit 等评测都沿用或扩展了这一范式；综述指出，2024 年之前指令编辑主要依赖合成数据与单一任务微调，2024 年后开始走向多任务联合训练与统一模型。[cite:50](#cite-50)[cite:78](#cite-78)

### 5.3 统一生成与理解模型的早期探索

2024 年出现一批“理解与生成统一”的探索：Chameleon 用单一 Transformer 在文本与图像 token 上混合训练；Transfusion 在自回归 Transformer 中并通过扩散头处理图像 patch；Show-o 把自回归与离散扩散统一到一个模型；Emu3 以 token 预测实现图像生成与理解；Janus 解耦视觉理解与生成的编码路径。这些模型在通用多模态理解与生成基准上尚不及专门模型，但验证了“同一网络既能看懂也能画出”的可行性，为 2025 年 GPT-4o、Gemini、BAGEL 与 HunyuanImage 3.0 的路线提供了直接先例。[cite:51](#cite-51)[cite:91](#cite-91)

### 5.4 效率、加速与许可分化

2024 年，采样加速从研究走向默认配置：LCM、SDXL Turbo、FLUX.1 [schnell] 等通过对抗蒸馏、一致性蒸馏或少步蒸馏把生成压缩到 1–4 步；与此同时，量化、剪枝、内存优化与批处理让消费级显卡的可用性提高。效率开始成为模型差异化的重要维度，而不仅是工程优化。[cite:47](#cite-47)[cite:36](#cite-36)

许可格局在 2024 年进一步分裂：Stable Diffusion 3.5 采用允许免费商用的社区许可证；FLUX.1 [dev] 为开放权重但非商业许可，[schnell] 为 Apache 2.0；Google Imagen 与 OpenAI DALL-E 3 保持闭源 API；Midjourney 保持订阅制服务。对下游企业而言，选择模型不仅是质量选择，也是数据合规、许可成本与供应商锁定风险的组合决策。[cite:35](#cite-35)[cite:36](#cite-36)[cite:31](#cite-31)

### 5.5 训练数据的治理冲击

2023 年 12 月，LAION-5B 因数据集内出现疑似儿童性虐待材料（CSAM）链接被暂停访问，引发对超大规模网页抓取数据的系统性审视；2024 年 8 月 30 日，LAION 发布经过去重与安全清理的 Re-LAION-5B，并声明修复了斯坦福互联网观察所报告的问题。该事件直接影响了后续模型的训练数据筛选、许可披露与合规审查，也促使企业和研究机构更重视数据来源审计。[cite:104](#cite-104)[cite:105](#cite-105)

### 5.6 2024 年小结

| 维度 | 2024 年变化 | 代表事件/模型 |
|---|---|---|
| 主流架构 | U-Net → MMDiT + Rectified Flow | SD3、FLUX.1、SD3.5 [cite:33](#cite-33)[cite:36](#cite-36)[cite:35](#cite-35) |
| 开源与闭源 | 开放权重阵营出现强模型，许可更细分 | FLUX.1 dev/schnell、SD3.5、DALL-E 3 [cite:36](#cite-36)[cite:35](#cite-35)[cite:5](#cite-5) |
| 图生图 | 插件生态成熟，统一编辑开始探索 | ControlNet/IP-Adapter/LoRA 工作流、FLUX.1 Tools [cite:27](#cite-27)[cite:37](#cite-37)[cite:39](#cite-39) |
| 统一多模态 | 理解+生成单一网络的技术验证 | Chameleon、Transfusion、Show-o、Emu3、Janus [cite:51](#cite-51) |
| 数据治理 | 网页抓取数据集进入安全与合规审查 | LAION-5B 下架与 Re-LAION-5B [cite:104](#cite-104)[cite:105](#cite-105) |
| 评测 | 细粒度组合与人类偏好基准扩展 | GenEval、T2I-CompBench、HPSv2 [cite:52](#cite-52)[cite:53](#cite-53)[cite:54](#cite-54) |

资料来源：综合整理自各模型论文、官方公告与综述。[cite:47](#cite-47)[cite:48](#cite-48)

---

## 六、2025：原生多模态、统一编辑与“一句话改图”

### 6.1 GPT-4o：把图像生成放进语言模型

2025 年 3 月 25–26 日，OpenAI 把原生图像生成集成进 GPT-4o 并向所有 ChatGPT 用户推送。与 DALL-E 3 作为独立扩散服务被调用不同，GPT-4o 在同一多模态模型中联合学习图像与文本分布，使图像生成能够利用对话上下文、内置世界知识与上传图片，并在生成后根据用户反馈连续修改。官方强调的能力包括精确文本渲染、复杂指令遵循、同时处理约 10–20 个物体、基于参考图的生成与风格转换，以及 C2PA 来源元数据；官方也承认模型并非完美，生成一张图可能需长达约一分钟。[cite:58](#cite-58)

这股能力直接转化为采用规模：据第三方论文引用，GPT-4o 免费开放图像生成后的第一周，超过 1.3 亿用户创建了逾 7 亿张图像；OpenAI 随后在 2025 年 3–4 月通过 GPT Image 1 向开发者开放 API，并在 ChatGPT 中提供图像编辑与多轮迭代。[cite:59](#cite-59)[cite:62](#cite-62)

GPT-4o 的意义不在于再次刷新画质，而在于改变了交互范式：图像生成成为语言模型的“原生输出”，文本、图像与对话上下文共享同一推理轨迹，这使“边聊边改”“上传图片接着说”成为默认体验，也把 OpenAI 与 Google、字节、阿里拉入同一场“原生多模态”竞赛。[cite:58](#cite-58)[cite:68](#cite-68)

### 6.2 Google：Nano Banana 与 Gemini 图像模型

2025 年 8 月，Google 推出 Gemini 2.5 Flash Image，并以“Nano Banana”代称在社区中走红。其定位是“最先进的图像生成与编辑、角色一致性与速度”，在 Gemini App 与 API 中提供，发布时即登上 LMArena 图像编辑榜前列。[cite:69](#cite-69)在此之前，Google 在 2025 年 5 月的 I/O 上推出 Imagen 4，主打画质与文字排版，并宣布将推出比 Imagen 3 快至多 10 倍的快速版本。[cite:32](#cite-32)

2025 年 11 月 20 日，Google DeepMind 发布 Nano Banana Pro（Gemini 3 Pro Image），基于 Gemini 3 Pro 构建，主打多语言准确文字渲染、信息图与幻灯片生成、最多 14 张参考图与最多 5 个人物的一致性、以及最高 4K 输出；模型接入 Gemini App、Google Ads、Google AI Studio 与 Workspace，并用 SynthID 水印标识生成内容。据 Google 后续披露，截至 2025 年 10 月，Nano Banana 系列已生成超过 50 亿张图像，说明图像编辑已成为 Gemini 的高频消费功能。[cite:65](#cite-65)[cite:68](#cite-68)

### 6.3 开放模型与统一生成编辑：FLUX.1 Kontext、Qwen-Image、Seedream 4.0、HunyuanImage 3.0、Z-Image、FLUX.2

2025 年也是开放与半开放模型在“统一生成与编辑”上快速追赶的一年：

- **FLUX.1 Kontext（2025 年 5 月 29 日）**：Black Forest Labs 发布生成与编辑一体的 Flow Matching 模型家族，以“文本 + 图像”作为上下文进行 in-context 生成，支持局部编辑与生成式上下文任务；论文强调相较此前编辑模型，其在对象与角色保持上更稳定，适合多轮迭代。Kontext 随后进入 Adobe Photoshop 等创作工具，成为开放模型参与专业工作流的代表。[cite:71](#cite-71)[cite:72](#cite-72)
- **Qwen-Image（2025 年 8 月 4 日）**：阿里通义千问发布 200 亿参数 MMDiT 图像基础模型，重点突破复杂文字渲染（含多行排版、段落语义与中英文）与精确图像编辑；技术报告显示其在 GenEval、DPG、OneIG-Bench 等生成基准与 GEdit、ImgEdit 等编辑基准上取得领先结果，并在其自建 AI Arena 中作为唯一开源模型排名第三，仅次于 Imagen 4 Ultra 预览版约 30 Elo。[cite:77](#cite-77)[cite:78](#cite-78)
- **HunyuanImage 3.0（2025 年 9 月）**：腾讯发布基于自回归框架的原生多模态模型，总参数超过 800 亿、推理时每 token 激活约 130 亿；引入原生链式思考（Chain-of-Thought）训练，报告称其为当时参数量最大的开源图像生成模型，并公开图像生成模块代码与权重。发布初期仅开放文生图能力，图生图与多轮编辑被列为后续版本计划。[cite:89](#cite-89)[cite:90](#cite-90)
- **Seedream 4.0（2025 年 9 月）**：字节跳动 Seed 团队发布统一文生图、图像编辑与多图组合的高效扩散 Transformer，配合高压缩 VAE 支持原生 1K–4K 生成；报告称在无 LLM/VLM 提示增强下生成 2K 图像最快约 1.8 秒，并在 MagicBench 4.0 的 325 条文生图、300 条单图编辑与 100 条多图编辑提示上评估，厂商报告其在 Artificial Analysis Arena 的文生图与单图编辑两条赛道均排名第一。由于评估由厂商主导，这些排名应视为厂商自评证据。[cite:82](#cite-82)[cite:83](#cite-83)
- **Z-Image（2025 年 11 月 27 日）**：阿里通义团队发布 60 亿参数的可扩展单流 DiT（S3-DiT），强调“反规模至上”：全训练流程约 31.4 万 H800 GPU 小时、约 62.8 万美元；Turbo 版本在 H800 上达到亚秒级推理并可在 16GB 以下显存消费级硬件运行，同时支持中英双语文字渲染，并派生出指令编辑模型 Z-Image-Edit。[cite:88](#cite-88)
- **FLUX.2（2025 年 11 月 25 日）**：Black Forest Labs 发布新一代统一生成与编辑模型，把 240 亿参数的 Mistral-3 视觉语言模型与 Rectified Flow Transformer 耦合，支持最多 10 张参考图、最高约 400 万像素输出与复杂文字排版；其中 FLUX.2 [dev] 为 320 亿参数开放权重模型，可单 checkpoint 完成文生图与多参考图编辑，商用需另行授权。[cite:73](#cite-73)
- **开源统一多模态**：字节 BAGEL 以开源统一架构同时处理文本、图像与视频的理解与生成，目标对标 GPT-4o 与 Gemini 2.0 的原生多模态能力；OmniGen2 采用文本与图像双解码路径、解耦图像分词器，统一文生图、图像编辑与上下文生成，并保留原有多模态理解能力。[cite:91](#cite-91)[cite:92](#cite-92)

### 6.4 图生图能力在 2025 年的质变

2025 年的图生图不再是“上传图片 + 低强度重绘”，而是出现了三类可用性跃迁。其一，**指令编辑成为主交互**：用户用一句自然语言描述修改意图，模型需要在“指令遵循”与“未编辑区域一致性”之间取得平衡；GPT-4o、Gemini 2.5 Flash Image、FLUX.1 Kontext、Qwen-Image-Edit 与 Seedream 4.0 都把这一能力作为核心卖点。[cite:50](#cite-50)[cite:58](#cite-58)[cite:69](#cite-69)[cite:71](#cite-71)[cite:77](#cite-77)[cite:82](#cite-82)

其二，**参考图与角色一致性成为独立能力**：FLUX.2 支持最多 10 张参考图，Nano Banana Pro 支持多人物与多对象一致，Seedream 4.0 支持多图组合与超过十张参考图的结构稳定；这些能力把图生图从“单图编辑”扩展到“多参考主体合成”。[cite:73](#cite-73)[cite:65](#cite-65)[cite:82](#cite-82)

其三，**多轮对话式编辑**：模型需要记住前几轮编辑结果并保持未改动区域，GPT-4o 的对话上下文、Kontext 的多轮稳定性与 Nano Banana 系列的连续编辑共同把这一体验产品化。综述将这一阶段概括为从“任务专用编辑模型”向“统一多模态指令编辑系统”的转变。[cite:58](#cite-58)[cite:72](#cite-72)[cite:50](#cite-50)

### 6.5 2025 年评测与榜单的扩展

随着生成与编辑统一，评测从“文生图质量”扩展为“生成 + 编辑 + 一致性 + 指令遵循 + 文字渲染”的多维评估：Qwen-Image 技术报告同时使用 DPG、GenEval、OneIG-Bench、TIIF、CVTG-2K、LongText-Bench、ChineseWord、GEdit-Bench 与 ImgEdit；Seedream 4.0 自建 MagicBench 4.0 与 DreamEval。行业层面，LMArena 与 Artificial Analysis 的图像竞技场成为用户感知排名的主要来源，但投票人群、提示分布与匿名机制会系统性影响结果，需要与学术基准交叉验证。[cite:78](#cite-78)[cite:82](#cite-82)[cite:108](#cite-108)[cite:109](#cite-109)

### 6.6 2025 年主要模型一览

| 时间 | 模型/系统 | 机构 | 开放程度 | 关键能力 |
|---|---|---|---|---|
| 2025-03 | GPT-4o 原生图像生成 | OpenAI | 闭源 | 原生多模态、对话式生成与改图、文字渲染、C2PA [cite:58](#cite-58) |
| 2025-05 | FLUX.1 Kontext | Black Forest Labs | 闭源/开放权重并存 | In-context 生成与编辑、多轮一致性 [cite:71](#cite-71) |
| 2025-08 | Gemini 2.5 Flash Image（Nano Banana） | Google | 闭源 | 快速编辑、角色一致性、API [cite:69](#cite-69) |
| 2025-08 | Qwen-Image / Qwen-Image-Edit | 阿里通义 | 开放权重 | 20B MMDiT、复杂中英文文字渲染、精确编辑 [cite:77](#cite-77)[cite:78](#cite-78) |
| 2025-09 | HunyuanImage 3.0 | 腾讯混元 | 开放权重（图像模块） | 80B+ MoE、自回归原生多模态、CoT [cite:89](#cite-89)[cite:90](#cite-90) |
| 2025-09 | Seedream 4.0 | 字节跳动 Seed | 闭源 API | 统一文生图/编辑/多图组合、1K–4K、2K 约 1.8 秒 [cite:82](#cite-82)[cite:83](#cite-83) |
| 2025-11 | Nano Banana Pro | Google DeepMind | 闭源 | Gemini 3 Pro、多语言文字、4K、14 参考图 [cite:65](#cite-65) |
| 2025-11 | Z-Image / Z-Image-Edit | 阿里通义 | 开放权重 | 6B S3-DiT、低成本训练、亚秒 Turbo、双语渲染 [cite:88](#cite-88) |
| 2025-11 | FLUX.2 | Black Forest Labs | 开放权重（dev 32B）/API | 统一生成编辑、10 参考图、4MP、VLM+Flow [cite:73](#cite-73) |
| 2025-12 | GPT Image 1.5 | OpenAI | 闭源 | GPT-5 骨干、编辑速度最高提升约 4 倍 [cite:61](#cite-61)[cite:62](#cite-62) |

资料来源：综合整理自各机构官方公告、技术报告与第三方汇总。[cite:47](#cite-47)[cite:48](#cite-48)[cite:5](#cite-5)

---

## 七、2026：思考式生成、分层编辑与效率分层

### 7.1 年度总览

截至 2026 年 12 月，文生图与图生图的前沿呈现三个共同方向。第一，**推理进入生成回路**：模型在生成前先规划布局、核对空间关系、检索外部知识，生成后再自检；第二，**编辑从“改像素”走向“改对象与图层”**：对象隔离、图层拆分、透明背景、矢量文字与可编辑 SVG 成为新卖点；第三，**效率与开放权重分层**：从 0.4B 级端侧模型到 80B 级 MoE 模型同时存在，开放权重模型在许可与规模上分化，闭源模型继续占据综合质量与生态入口。以下按机构梳理关键发布，并区分官方口径与第三方报道。

### 7.2 OpenAI：从 GPT Image 1.5 到 GPT Image 2.x

2025 年 12 月推出的 GPT Image 1.5 把生成能力迁移到 GPT-5 骨干，官方称其改图速度最高提升约 4 倍；2026 年 4 月 21 日，OpenAI 发布 GPT Image 2（产品名 ChatGPT Images 2.0，API 快照 `gpt-image-2-2026-04-21`），这是其首个“先思考再画”的图像模型：在生成像素前先做推理规划，理解用户真实意图、考虑空间关系与文字位置；Thinking 模式下可联网搜索实时信息，一次提示最多生成 8 张图，并可在返回前自检结果。产品提供 Instant 与 Thinking 两种模式，ChatGPT 内最高 2K、API 测试版提供更高分辨率；OpenAI 未公开该模型是扩散、自回归还是混合架构，第三方报道称其为“面向图像的通用 GPT”。[cite:61](#cite-61)[cite:62](#cite-62)[cite:60](#cite-60)

GPT Image 2 的公开评测集中在文字渲染与信息图：第三方汇总称其在拉丁、中日韩、印地语与孟加拉语等文字上达到约 99% 的字符级准确率，能处理菜单、幻灯片、地图与多格漫画；但同一来源也指出，超过数百字符的超长文本仍会退化，精确 logo 几何仍不可靠。[cite:62](#cite-62) 2026 年下半年，OpenAI 继续快速迭代：GPT Image 2.5 在第三方竞技场中长时间位居前列，GPT Image 2.6 Sunburst 于 2026 年 11 月 4 日发布，主打密集构图、文字密集版式与跨次编辑的细节一致性，称相较 2.5 生成速度提升约 50%，并提供从 low 到 max 的质量档位、透明背景与自定义尺寸；Microsoft Azure 目录与 OpenRouter 均列出该版本快照。[cite:63](#cite-63)[cite:64](#cite-64)[cite:108](#cite-108)[cite:109](#cite-109)

### 7.3 Google：Nano Banana 2、Nano Banana 3 与分层编辑

2026 年 2 月 26 日，Google 发布 Nano Banana 2，将 Nano Banana Pro 的高级能力与 Gemini Flash 的速度结合，强化主体一致性、精确指令遵循与 Google 搜索/广告场景分发，并继续使用 SynthID 与 C2PA 内容凭证标识生成内容。其定位是把“Pro 级能力”降到可高频迭代的价格与延迟。[cite:66](#cite-66)

2026 年 12 月 8 日，Google 发布 Nano Banana 3，明确把“精确创作控制”作为核心：用户可通过点击、涂鸦或提示隔离对象像素边界；把一张扁平图像拆分为背景、物体与文字等独立图层，并自动补全被遮挡区域；按十六进制色值精确改色、按字体名称调整文字；生成透明背景素材；在 API 与 Google Flow 中输出 SVG，使文字保持可编辑、图层可继续调整；支持最高 8K 放大与更好的多轮角色/光照/布局一致性。该模型在 Gemini App、Google AI Studio、Gemini API、Google Flow 以及 Adobe、Figma 等合作工具中提供。[cite:67](#cite-67)

此外，Google 在 2026 年还推出 Nano Banana 2 Lite（`gemini-3.1-flash-lite-image`），定位为最快、最具成本效益的 Gemini 图像模型，并建议原 Nano Banana 开发者迁移，以在速度与成本上获得提升；这说明模型家族已按“质量旗舰—均衡主力—低成本高频”分层。[cite:70](#cite-70)

### 7.4 字节跳动：Seedream 5.0 与“会思考的设计模型”

2026 年 2 月 13 日，字节跳动 Seed 发布 Seedream 5.0 Lite。与 4.0 相比，其重点不是分辨率或速度，而是理解、推理与生成的综合提升：模型采用多模态统一架构，强化对参考图特征与模糊指令的理解，内置科技、人文等行业世界知识，并首次为 Seedream 引入实时检索增强，可联网获取最新资讯用于时效性海报等创作；官方称其综合评测 Elo 超过 Seedream 4.5。[cite:84](#cite-84)

2026 年 7 月 8 日，Seedream 5.0 Pro 发布，主打“生产级设计”：把数据、概念与密集文字转为专业排版；支持点选、圈选、草图渲染、色彩与材质替换、图层分离与多图融合的交互式精准编辑；提升真实影像与皮肤材质质感；支持十余种语言的输入与渲染。官方公布其上线火山方舟体验中心，并陆续接入豆包与即梦。2026 年 11 月，字节又迭代出 Seedream 5.5；第三方汇总显示其与 Seedream 5.0 Pro 分别覆盖“高精度编辑”和“高性价比量产”场景。[cite:85](#cite-85)[cite:87](#cite-87)

### 7.5 阿里巴巴：Qwen-Image 2.0/2.1/3.0

Qwen-Image 在 2025 年 8 月以 20B MMDiT 开源模型确立了“复杂中英文文字渲染”的差异点；2026 年，阿里把生成与编辑统一推进到新版本。Qwen-Image-2.0 技术报告（2026 年 5 月）提出“全能图像生成基础模型”：以 Qwen3-VL 作为条件编码器，与 MMDiT 联合建模条件与目标，支持最长约 1000 token 的指令，面向幻灯片、海报、信息图、漫画等文字密集场景，显著提升多语言文字保真度与排版；人类评估显示其在生成与编辑上均明显优于前代 Qwen-Image。[cite:79](#cite-79)

2026 年 7 月，阿里发布 Qwen-Image-3.0 与 Qwen-Image-3.0-Pro，支持最高约 4500 token 的长文本输入与高密度图内排版，可一次生成报纸、分镜、菜单、试卷等复杂版式；2026 年 12 月更新的 Qwen-Image-2.1-Pro 则把视觉生成组件压缩到 70 亿参数、32 层单流 DiT，并结合混合粒度注意力与前缀 KV 缓存复用以降低推理成本，定位为统一文生图与图像编辑的高性价比模型。[cite:81](#cite-81)[cite:80](#cite-80)

### 7.6 Black Forest Labs：FLUX.2 [klein]、FLUX 3 与 FLUX 3.1 Image

2026 年 1 月 15 日，BFL 推出 FLUX.2 [klein] 家族，把统一生成与编辑压入紧凑架构，端到端推理可低于一秒；其中 4B 与 9B 版本运行仅需约 13GB 显存，4B 以 Apache 2.0 开放权重，9B 采用 FLUX 非商业许可。这与 FLUX.2 [dev] 的 32B 形成“大模型质量 + 小模型交互速度”的分层。[cite:74](#cite-74)[cite:76](#cite-76)

2026 年 7 月 23 日，BFL 宣布 FLUX 3——一个在图像、视频与音频上联合训练的多模态模型；其图像产品 FLUX 3 Image 于 2026 年 10 月 1 日上线，并推出约 56 亿参数的开放权重 FLUX 3 Image Klein。2026 年 12 月 3 日，FLUX 3.1 Image 正式可用，支持文生图、局部与全局编辑、多参考图合成、手绘掩码与结构化边界框控制，最高 4K（约 1680 万像素），提供 quality 与 fast 两种模式；BFL 官方博客称其可在 3 秒内完成生成与编辑，并宣称质量领先于 Nano Banana 2.1，这类竞品对比属于厂商声明，需独立评测验证。[cite:75](#cite-75)[cite:110](#cite-110)

### 7.7 Midjourney：V8 系列与 V9

Midjourney 在 2026 年进入高频迭代：V8 Alpha 于 3 月 17 日上线，V8.1 于 4 月 30 日发布（HD 模式速度与价格优化），V8.2 于 7 月 24 日成为默认版本并聚焦美学与个性化；2026 年 12 月 9 日，V9 成为默认模型，提示词长度可达 V8.2 的四倍，文字渲染（含长段落）更可靠，细节与纹理更清晰，并引入 Thinking 模式的新实现、4K 放大器、单向平铺参数 `--tile x/y` 以及更新后的 V8.2 Edit Model 用于编辑 V9 图像。Midjourney 的路线与“对话式编辑器”不同，仍以美学质量与社区设计流程为核心，但已明显加强文字与编辑能力。[cite:44](#cite-44)[cite:45](#cite-45)[cite:46](#cite-46)

### 7.8 其他参与者与效率模型

- **Microsoft**：Microsoft Foundry 文档列出 MAI-Image-2.7-Flash（预览版，版本日期 2026-11-02），支持文生图与图生图编辑，显示微软以企业级 Foundry 渠道进入图像模型市场；第三方榜单称 MAI-Image-2.7 系列在 Artificial Analysis 编辑榜领先。[cite:94](#cite-94)[cite:108](#cite-108)
- **Ideogram**：2026 年 12 月 9 日上线 Ideogram 4.6 Dev，约 93 亿参数的开放权重生成与编辑模型，支持自然语言或 JSON 进行精确编辑，是“可编程编辑接口”与开放权重结合的代表。[cite:93](#cite-93)
- **端侧与超小模型**：2026 年 12 月的 DreamLite2 以 0.39B 参数、混合扩散 Transformer 实现在设备端图像生成与编辑，反映“高质量小模型 + 端侧部署”正成为独立研究方向。[cite:95](#cite-95)

### 7.9 2026 年评测与榜单：更多维度，也更多分歧

2026 年的评测研究集中在三个问题。第一，**旧基准漂移**：GenEval 2 指出，随着模型输出分布变化，GenEval 与人类判断的一致性明显下降，原有基准出现“饱和假象”，因此提出更稳健、更具挑战性的新基准。[cite:55](#cite-55) 第二，**编辑基准升级**：GEditBench v2 扩展到 23 类任务、覆盖复杂开放场景，并提出 PVC-Judge 成对评估模型与 VCReward-Bench 以衡量视觉一致性评估的人机一致性。[cite:56](#cite-56) 第三，**人类对齐竞技场**：GenArena 等工作尝试研究视觉生成任务中人类对齐评测应如何设计；LMArena 与 Artificial Analysis 则继续提供大规模 pairwise 投票排名。[cite:57](#cite-57)

截至 2026 年 12 月中旬，第三方汇总显示：在 Arena 文生图榜（12 月 8 日）GPT-Image-2.5 Sunburst 以 1429 分领先；在 Artificial Analysis 文生图榜，GPT-Image-2.6 Sunburst 在 max 质量档以 1266 分领先；编辑榜上，Arena 由 GPT-Image-2.5 Sunburst 领先，Artificial Analysis 则由 MAI-Image-2.7 领先；Nano Banana 3 在 Arena 多图编辑榜位列第二；FLUX 3.1 Image 与 Seedream 5.5 在性价比上有较强表现。另一份 LMArena 快照（12 月 16 日）称 GPT-Image-2.5 Sunburst 以 1428 分、106,442 票位列文生图第一，并以 1518 分位列编辑第一。不同榜单的模型名称、投票样本与汇总方式不同，分数不可直接互换，应以同一平台同一时间截面为准。[cite:108](#cite-108)[cite:109](#cite-109)

### 7.10 2026 年关键事件时间线

| 时间 | 事件 | 类型 | 来源 |
|---|---|---|---|
| 2026-01-15 | FLUX.2 [klein] 发布（4B/9B，亚秒级，13GB 显存） | 开放权重效率模型 | [cite:74](#cite-74)[cite:76](#cite-76) |
| 2026-02-13 | Seedream 5.0 Lite：推理与实时检索增强 | 商业模型 | [cite:84](#cite-84) |
| 2026-02-26 | Nano Banana 2（Pro 能力 + Flash 速度） | 商业模型 | [cite:66](#cite-66) |
| 2026-03-17 起 | Midjourney V8 Alpha / V8.1 / V8.2 | 商业模型 | [cite:44](#cite-44)[cite:46](#cite-46) |
| 2026-04-21 | GPT Image 2 / ChatGPT Images 2.0（思考、联网检索） | 商业模型 | [cite:60](#cite-60)[cite:62](#cite-62) |
| 2026-05 | Qwen-Image-2.0 技术报告（统一生成与编辑） | 技术报告 | [cite:79](#cite-79) |
| 2026-07-08 | Seedream 5.0 Pro（分层编辑、交互式精准编辑） | 商业模型 | [cite:85](#cite-85) |
| 2026-07 | Qwen-Image-3.0 / 3.0-Pro（4.5K token 长文本与复杂版式） | 商业/开放系列 | [cite:81](#cite-81) |
| 2026-07-23 | FLUX 3 多模态模型宣布 | 模型家族 | [cite:110](#cite-110) |
| 2026-11-02 | MAI-Image-2.7-Flash 预览版 | 企业模型 | [cite:94](#cite-94) |
| 2026-11-04 | GPT Image 2.6 Sunburst | 商业模型 | [cite:63](#cite-63)[cite:64](#cite-64) |
| 2026-12-03 | FLUX 3.1 Image（3 秒级、4K/16.8MP、掩码与框控） | 商业模型 | [cite:75](#cite-75)[cite:76](#cite-76) |
| 2026-12-08 | Nano Banana 3（对象隔离、图层拆分、透明背景、8K 放大） | 商业模型 | [cite:67](#cite-67) |
| 2026-12-09 | Midjourney V9 默认上线；Ideogram 4.6 Dev 开放权重上线 | 商业/开放模型 | [cite:46](#cite-46)[cite:93](#cite-93) |

资料来源：综合整理自各机构官方公告与第三方汇总。[cite:5](#cite-5)[cite:47](#cite-47)

---

## 八、技术演进主线、产业生态与局限

### 8.1 生成范式的五代演进

| 阶段 | 核心机制 | 代表工作 | 优势 | 主要瓶颈 |
|---|---|---|---|---|
| 条件 GAN | 生成器与判别器对抗，条件通过拼接或注意力注入 | StackGAN、AttnGAN、pix2pix、CycleGAN | 单次前向、推理快、结构清晰 | 训练不稳定、模式覆盖有限、分辨率与开放域受限 [cite:3](#cite-3)[cite:4](#cite-4)[cite:6](#cite-6)[cite:7](#cite-7) |
| 自回归/离散 token | VQ 分词 + 逐 token 预测 | DALL-E、Parti、Muse、Emu3 | 与语言模型同构、组合与统一建模潜力大 | 采样慢、误差累积、高分辨率成本高 [cite:13](#cite-13)[cite:14](#cite-14)[cite:51](#cite-51) |
| 像素/潜空间扩散 | 逐步去噪，交叉注意力注入文本 | GLIDE、DALL-E 2、Imagen、Stable Diffusion | 真实感与文本对齐强，编辑可控 | 多步采样成本高，依赖自编码器与数据质量 [cite:19](#cite-19)[cite:20](#cite-20)[cite:22](#cite-22)[cite:18](#cite-18) |
| DiT + Flow Matching | Transformer 主干 + Rectified Flow | SD3、FLUX.1、SD3.5、Imagen 3 | 扩展规律清晰、文字与排版更好、采样路径更直 | 训练算力大、许可与开放程度分化 [cite:30](#cite-30)[cite:33](#cite-33)[cite:36](#cite-36)[cite:35](#cite-35)[cite:31](#cite-31) |
| 原生多模态 + 推理 | 语言模型/统一 Transformer 直接建模文本与图像，加入思考与检索 | GPT-4o、GPT Image 2、Gemini/Nano Banana、Qwen-Image、Seedream、HunyuanImage 3.0 | 对话式交互、上下文一致、世界知识与工具调用 | 架构不透明、成本与延迟、评测与安全治理滞后 [cite:58](#cite-58)[cite:62](#cite-62)[cite:65](#cite-65)[cite:79](#cite-79)[cite:85](#cite-85)[cite:89](#cite-89) |

综述性研究把这一演进归纳为三类范式并存而非简单替代：GAN 在低延迟、单步生成场景仍具价值；自回归模型在统一多模态与语言接口上具备优势；扩散/流模型在开放域质量与可控性上仍占主导。实际产品往往是多范式的混合体。[cite:47](#cite-47)[cite:48](#cite-48)[cite:51](#cite-51)

### 8.2 图生图能力栈的五层结构

结合 2016–2026 年的代表工作，图生图可以拆解为从低层到高层的五层能力，越往上语义越强、对一致性与指令理解的要求越高：

| 层级 | 能力 | 代表方法 | 关键机制 |
|---|---|---|---|
| L1 像素级变换 | 超分、去噪、上色、修复、去模糊 | SRGAN、ESRGAN、Real-ESRGAN、LaMa、Palette、Stable Diffusion Inpaint | 退化建模、感知/对抗损失、掩码条件、扩散先验 [cite:9](#cite-9)[cite:10](#cite-10)[cite:12](#cite-12)[cite:26](#cite-26)[cite:27](#cite-27) |
| L2 结构与域控制 | 语义图/边缘/深度/姿态控制、风格与域翻译 | pix2pix、CycleGAN、SPADE、ControlNet、FLUX.1 Depth/Canny | 配对/非配对翻译、条件分支、零卷积、空间对齐 [cite:6](#cite-6)[cite:7](#cite-7)[cite:8](#cite-8)[cite:37](#cite-37)[cite:27](#cite-27) |
| L3 文本指令编辑 | 用自然语言增删改、替换、风格化 | InstructPix2Pix、Prompt-to-Prompt、Null-text Inversion、DiffEdit | 合成指令数据、交叉注意力操控、反转与掩蔽 [cite:38](#cite-38)[cite:27](#cite-27) |
| L4 参考与身份保持 | 指定主体/风格/多图参考生成 | DreamBooth、Textual Inversion、LoRA、IP-Adapter、FLUX.1 Kontext、FLUX.2、Nano Banana Pro | 少样本微调、适配器、图像提示、参考 token 拼接、VLM 条件 [cite:40](#cite-40)[cite:41](#cite-41)[cite:42](#cite-42)[cite:39](#cite-39)[cite:71](#cite-71)[cite:73](#cite-73)[cite:65](#cite-65) |
| L5 多轮与分层交付 | 连续编辑、对象隔离、图层、矢量与透明背景 | GPT-4o、GPT Image 2、Nano Banana 3、Seedream 5.0 Pro、Qwen-Image 编辑系列 | 对话上下文、对象级表征、图层分解、SVG/透明通道 [cite:58](#cite-58)[cite:62](#cite-62)[cite:67](#cite-67)[cite:85](#cite-85)[cite:79](#cite-79) |

这五层并非严格串行：现代统一模型可以在同一模型中同时覆盖 L2–L5，但 L1 的低层保真仍是评价编辑质量的重要维度；反过来，超分与修复模型也开始借助文生图先验处理复杂场景。能力栈的意义在于解释为什么“图生图”从单一任务演化为一个产品类别：它需要同时解决像素保真、结构约束、语义理解、身份一致性与可交付格式。[cite:50](#cite-50)[cite:47](#cite-47)

### 8.3 统一多模态的路线之争

2025–2026 年，统一生成与理解主要有四条技术路线：其一，**原生自回归/混合 token**，以语言模型为主干，把图像编码为离散或连续 token 后与文本共同预测，代表包括 HunyuanImage 3.0（自回归框架 + 扩散式图像建模 + 原生 CoT）、OpenAI GPT-4o/GPT Image（具体架构未公开）与部分 Gemini 模型；其二，**MMDiT + 流匹配**，文本与图像 token 在同一 Transformer 中交互但保留模态特定权重，代表为 SD3、FLUX.1、Qwen-Image、FLUX.2；其三，**解耦双塔/双解码器**，如 OmniGen2 用独立文本与图像解码路径、独立图像分词器，以保留原有理解能力；其四，**模块化组合**，由 VLM 负责推理与提示改写、扩散/Flow 模型负责生成，GPT Image 2 与 Seedream 5.0 的“先思考再画”在系统层面接近这种分工。[cite:89](#cite-89)[cite:51](#cite-51)[cite:33](#cite-33)[cite:77](#cite-77)[cite:73](#cite-73)[cite:92](#cite-92)[cite:62](#cite-62)[cite:85](#cite-85)

路线之争的核心取舍在于：自回归/统一 token 更容易共享语言知识、支持任意模态交错与推理，但高分辨率图像 token 数量与采样成本高；MMDiT + 流匹配在图像质量、文字渲染与训练稳定性上更成熟，但理解与生成往往需要独立的编码器或后期融合；解耦架构工程上更易复用现有 VLM，却可能限制跨模态深层交互。2026 年的领先闭源模型普遍不公开底层细节，使这场路线之争难以仅凭公开论文判定，需观察开放权重模型与消融研究。[cite:51](#cite-51)[cite:47](#cite-47)[cite:62](#cite-62)[cite:48](#cite-48)

### 8.4 效率、成本与部署分层

2025–2026 年，模型规模从“越大越好”转向分层：一端是 80B 级 MoE 的 HunyuanImage 3.0（总参数 800 亿、每 token 激活 130 亿）与 32B 的 FLUX.2 [dev]、20B 的 Qwen-Image、24B VLM 的 FLUX.2；另一端是 6B 的 Z-Image、4B/9B 的 FLUX.2 [klein]、7B 视觉组件的 Qwen-Image-2.1-Pro 与 0.39B 的 DreamLite2。[cite:89](#cite-89)[cite:73](#cite-73)[cite:77](#cite-77)[cite:88](#cite-88)[cite:74](#cite-74)[cite:80](#cite-80)[cite:95](#cite-95)

成本差异同样显著：Z-Image 以约 31.4 万 H800 GPU 小时、约 62.8 万美元完成全流程训练，并提供 H800 上亚秒级、消费级显卡可用的 Turbo 版本；FLUX.2 [klein] 强调低于一秒的端到端推理与约 13GB 显存；DreamLite2 把参数压到 0.39B 以面向移动端；Seedream 4.0 则通过高压缩 VAE、对抗蒸馏、分布匹配、量化与推测解码，把 2K 生成压缩到约 1.8 秒。这些进展使“高质量生成”与“实时交互/端侧部署”之间的边界持续下移。[cite:88](#cite-88)[cite:74](#cite-74)[cite:95](#cite-95)[cite:82](#cite-82)

在工程部署侧，闭源模型以 API 与订阅制提供稳定吞吐，开放权重模型依赖量化、编译与推理框架（如 ComfyUI 工作流、消费级 GPU 的 fp8 实现）实现本地运行；FLUX.2 [dev] 与 [klein] 的 fp8 实现、ComfyUI 集成即为例证。对企业而言，选择开源或闭源不仅取决于质量，还取决于数据是否可出境、许可是否允许商用、以及推理成本能否随业务规模线性扩展。[cite:73](#cite-73)[cite:74](#cite-74)[cite:35](#cite-35)[cite:36](#cite-36)

### 8.5 评测体系的演进

文生图评测经历了从“分布距离”到“细粒度能力”再到“编辑与人类对齐”的三阶段：

| 阶段 | 代表指标/基准 | 测量对象 | 局限 |
|---|---|---|---|
| 分布与语义对齐 | FID、IS、CLIPScore、ImageReward/HPSv2 | 样本真实感、图文相似度、人类偏好 | FID 对分布与样本量敏感；CLIPScore 易被对抗；偏好模型可能继承训练偏差 [cite:54](#cite-54) |
| 组合与能力分解 | GenEval、T2I-CompBench、DPG-Bench、OneIG-Bench | 对象数量、颜色、位置、属性绑定、复杂提示、文字渲染 | 提示集与检测器有限，存在“刷榜”与饱和风险 [cite:52](#cite-52)[cite:53](#cite-53)[cite:78](#cite-78) |
| 编辑与一致性 | GEdit-Bench、ImgEdit、GEditBench v2、MagicBrush | 指令遵循、未编辑区域保持、结构一致性、多图编辑 | 评估模型本身可能偏差；真实用户分布难覆盖 [cite:78](#cite-78)[cite:50](#cite-50)[cite:56](#cite-56) |
| 人类对齐与动态竞技场 | LMArena、Artificial Analysis、GenArena、厂商 AI Arena | 成对偏好、Elo、任务分榜 | 投票人群与提示来源偏差、模型版本快速变化、分数不可跨平台比较 [cite:108](#cite-108)[cite:109](#cite-109)[cite:57](#cite-57) |
| 基准漂移修正 | GenEval 2 | 对模型输出分布变化的稳健性 | 发布时间短，覆盖模型与任务仍有限 [cite:55](#cite-55) |

综述指出，2024 年以后的评测正从单一 FID/CLIPScore 转向“自动指标 + 多模态大模型评审 + 人类竞技场”的组合，但没有任何单一指标能同时衡量美学、提示遵循、文字正确性、编辑一致性与安全性；因此厂商白皮书中的自评排名与第三方榜单需要分开解读。[cite:48](#cite-48)[cite:50](#cite-50)[cite:57](#cite-57)

### 8.6 数据、版权与治理

训练数据是文生图与图生图争议的根源。LAION-5B 等网页抓取数据集使开放模型得以快速规模化，但其版权、隐私与有害内容问题在 2023–2024 年集中爆发：2023 年 12 月 LAION-5B 因 CSAM 链接被下架，2024 年 8 月 Re-LAION-5B 经过清理后重新发布。此后，模型提供方更强调数据过滤、许可披露与来源溯源，但数据授权的规模化机制仍未解决。[cite:24](#cite-24)[cite:104](#cite-104)[cite:105](#cite-105)

法律层面的标志性案件是 Getty Images 诉 Stability AI。英国高等法院 2025 年判决（[2025] EWHC 2863 (Ch)）处理了主要与次要版权侵权、数据库权利、商标侵权与仿冒等主张；Getty 在庭审后期放弃了部分主张，法院未支持其“模型权重构成侵权复制件”的次要侵权主张，但支持了商标侵权主张，并在事实认定中涉及 Stability 在训练中使用 Getty 版权作品的问题。Getty 在 2025 年第三季度财报中称，法院确认其商标出现在 AI 生成输出中构成侵权，并确认其受版权保护作品被用于训练 Stable Diffusion；其后的上诉法院程序（[2026] EWCA Civ 1599）拒绝了 Getty 的二次侵权上诉。需要注意，Getty 的表述属于当事方对判决的解读，具体权利边界仍取决于各法域与个案事实。[cite:101](#cite-101)[cite:102](#cite-102)[cite:103](#cite-103)

监管方面，欧盟《人工智能法》第 50 条要求生成内容以机器可读形式标记、深度伪造内容向用户披露；欧盟委员会 2026 年 7 月 31 日宣布扩大实施相关透明度规则，要求交互式 AI 告知用户其对象为 AI，AI 生成或修改的图像、视频、音频须作出标识并带有机器可读标记。工业界则以 C2PA 内容凭证与 SynthID 隐式水印作为技术回应：OpenAI 称 GPT-4o 生成的所有图像均带 C2PA 元数据，Google 在 Nano Banana 2/3 中同时使用 SynthID 与 C2PA。[cite:106](#cite-106)[cite:107](#cite-107)[cite:58](#cite-58)[cite:66](#cite-66)[cite:67](#cite-67)

### 8.7 产业格局、采用数据与市场规模

截至 2026 年，市场形成“闭源前沿 + 开放权重生态 + 垂直工具”的三层结构。闭源前沿由 OpenAI（GPT Image 2.x）、Google（Nano Banana/Gemini）、字节跳动（Seedream 5.x）与 Midjourney 领衔，并以 API、订阅与产品分发变现；开放权重生态由黑森林实验室（FLUX）、阿里通义（Qwen-Image、Z-Image）、腾讯混元（HunyuanImage）、Stability AI、Ideogram（4.6 Dev）等构成，许可从 Apache 2.0、社区许可到非商业许可不等；垂直工具与工作流侧则有 Adobe Firefly、Microsoft MAI、Canva、Figma、ComfyUI 生态与各类 API 聚合平台。Seedream 4.5 等迭代继续在 4K 一致性、多图执行与文字渲染上竞争，说明商用工作流对“可预测的一致性”需求高于单纯的画质提升。[cite:58](#cite-58)[cite:65](#cite-65)[cite:85](#cite-85)[cite:46](#cite-46)[cite:73](#cite-73)[cite:77](#cite-77)[cite:88](#cite-88)[cite:89](#cite-89)[cite:35](#cite-35)[cite:93](#cite-93)[cite:43](#cite-43)[cite:94](#cite-94)[cite:86](#cite-86)

**采用数据（口径有限，不能外推全市场）**：

- GPT-4o 原生图像生成上线首周，超过 1.3 亿用户创建逾 7 亿张图像；OpenAI 图像生成还出现“一周新增 100 万用户”的爆发式增长报道。[cite:59](#cite-59)[cite:5](#cite-5)
- Google 称截至 2025 年 10 月 Nano Banana 系列生成超过 50 亿张图像；第三方 2026 年汇编称 Google 累计生成超过 500 亿张。[cite:68](#cite-68)[cite:96](#cite-96)
- 第三方汇编称 OpenAI 在 2026 年 11 月每周约生成 40 亿张图像、日均超过 5 亿张，9 月为每周超过 30 亿张。[cite:96](#cite-96)
- Vercel AI Gateway 2026 年 6 月生产数据：GPT Image 家族占该网关图像生成量的 53%、图像支出的 52%；Nano Banana 占图像量约 39%、支出约 43%；两大家族合计占 92%。该数据仅代表使用 Vercel AI Gateway 的开发者流量，不覆盖 ChatGPT 消费端、自建部署或本地模型。[cite:97](#cite-97)
- Atlas Cloud 基于 2026 年 1–10 月使用数据称，Seedream 5.0 Pro 出现在 52% 的图像账户中，GPT Image 2.5 Sunburst 出现在 20% 的账户中。该样本同样受平台客户结构与任务类型影响。[cite:100](#cite-100)

**市场规模的统计冲突**：Fortune Business Insights 估算全球“AI 图像生成器”市场 2025 年为 4.125 亿美元、2026 年为 4.843 亿美元，到 2034 年增至 17.476 亿美元，2026–2034 年复合年增长率 17.40%，北美 2025 年占 40.34%；而 Bot Memo 汇总称 Adobe 在 2026 财年第二季度 Firefly 年度经常性收入接近 3 亿美元、AI 优先业务 ARR 超过 5 亿美元且同比翻三倍。两者差距巨大，原因在于统计口径不同：前者可能仅覆盖独立图像生成软件/服务，后者包含嵌入创意套件的 AI 功能与订阅收入。引用市场规模时必须说明定义与范围，不能将二者直接比较或相加。[cite:98](#cite-98)[cite:99](#cite-99)

### 8.8 主要局限与争议

- **文字与版式**：尽管 DALL-E 3、Qwen-Image、Seedream 4.0/5.0、GPT Image 2 与 Nano Banana 系列均把文字渲染作为重点，超长段落、罕见文字、复杂表格与精确 logo 几何仍会出错；第三方称 GPT Image 2 在数百字符后长文本会退化。[cite:29](#cite-29)[cite:77](#cite-77)[cite:62](#cite-62)
- **指令遵循与一致性权衡**：Seedream 4.0 技术报告（厂商自评）指出，GPT-Image 在指令响应上强但一致性较弱，Gemini 2.5 Flash Image 在保持原图方面强但在风格迁移、视角变换与中文文字编辑上较弱，Seedream 4.0 试图在两者间取平衡；这种“改得多”与“保得真”的张力仍然存在于所有编辑模型中。[cite:82](#cite-82)
- **多轮与长时程一致性**：角色、光照、排版在多轮编辑后容易漂移；Nano Banana 3 与 GPT Image 2 都把多轮一致性作为核心改进，但公开可复现的长期一致性评测仍不足。[cite:67](#cite-67)[cite:62](#cite-62)
- **评测可靠性**：GenEval 2 揭示的基准漂移说明，模型能力的快速变化会让旧基准与人类判断脱节；竞技场投票又受提示分布、用户群体与匿名策略影响；厂商自评（如 Artificial Analysis 排名声明）需要与第三方结果交叉验证。[cite:55](#cite-55)[cite:108](#cite-108)[cite:82](#cite-82)
- **开放权重差距与许可不确定性**：闭源模型在推理、分层编辑和工具集成上领先，开放权重模型在许可上分化（Apache 2.0、社区许可、非商业许可并存），企业采用需要逐版本审查；FLUX.2 [dev] 与 [klein] 9B 的非商业条款即为例证。[cite:73](#cite-73)[cite:74](#cite-74)[cite:35](#cite-35)[cite:36](#cite-36)
- **安全、版权与滥用**：训练数据版权、深度伪造、CSAM 与未经同意的肖像生成是长期风险；技术标识（C2PA、SynthID）只能缓解而无法根除，法律与平台治理仍在演进中。[cite:104](#cite-104)[cite:101](#cite-101)[cite:106](#cite-106)[cite:107](#cite-107)
- **资源与成本**：前沿模型训练需要数万至数十万 GPU 小时与大规模数据，推理延迟与能耗制约实时交互；效率模型虽降低门槛，但能力与闭源旗舰仍有差距。[cite:88](#cite-88)[cite:89](#cite-89)[cite:73](#cite-73)

---

## 九、主要结论与展望

### 9.1 主要结论

**第一，文生图与图生图已从两条技术路线汇合为“统一条件生成”问题。** 2016 年的 pix2pix/CycleGAN 与 2017 年的 StackGAN/AttnGAN 分别解决“图像到图像翻译”与“文本到图像合成”；2022 年扩散模型把两者统一在同一去噪框架下；2025–2026 年的原生多模态模型进一步把文本、图像、对话上下文、参考图与编辑指令统一到一个推理流程中。未来讨论“文生图”还是“图生图”将越来越少，讨论“统一多模态生成与编辑”会越来越多。[cite:6](#cite-6)[cite:3](#cite-3)[cite:19](#cite-19)[cite:58](#cite-58)[cite:62](#cite-62)

**第二，架构演进的主线是“更强的条件建模 + 更高效的序列建模”。** 从 GAN 的对抗学习，到扩散模型的逐步去噪，再到 DiT/MMDiT 与 Rectified Flow 的统一 token 交互，生成质量的提升始终伴随条件注入方式的升级（拼接 → 交叉注意力 → 双流注意力 → 原生多模态上下文）；2026 年的“思考式生成”则是把推理能力作为新的条件来源。[cite:30](#cite-30)[cite:33](#cite-33)[cite:36](#cite-36)[cite:62](#cite-62)

**第三，图生图的商业化依赖“可控性”而非单纯画质。** ControlNet、IP-Adapter、DreamBooth、LoRA、InstructPix2Pix 等 2022–2023 年的工作，把图生图从研究演示变成创作者可复用的工具；2025–2026 年的 Nano Banana、Seedream、Qwen-Image、GPT Image 与 FLUX Kontext 则把“一句话改图、多参考一致性、图层化交付”做成产品核心。能在指令遵循与原始内容保持之间取得平衡的模型，比画质略高但编辑不可控的模型更具实用价值。[cite:37](#cite-37)[cite:39](#cite-39)[cite:38](#cite-38)[cite:71](#cite-71)[cite:85](#cite-85)[cite:67](#cite-67)

**第四，开放权重与闭源前沿形成“交替领先 + 分层共存”。** 2022 年 Stable Diffusion 以开放权重引爆生态；2024 年 FLUX.1 与 SD3.5 把开放模型带入 DiT/Flow 时代；2025–2026 年 Qwen-Image、Z-Image、HunyuanImage 3.0、FLUX.2 与 Ideogram 4.6 Dev 在特定能力（中文文字、低成本、统一编辑、小尺寸）上追近闭源，但综合质量、推理与产品集成仍以闭源旗舰为标杆。开放侧的 Apache 2.0/社区/非商业许可分化，使用户必须在自由与成本之间做选择。[cite:24](#cite-24)[cite:36](#cite-36)[cite:35](#cite-35)[cite:88](#cite-88)[cite:89](#cite-89)[cite:93](#cite-93)

**第五，评测与治理正在成为技术落地的瓶颈。** 基准从 FID 走向组合能力、编辑一致性与人类竞技场，但基准漂移、投票偏差与厂商自评使“排行榜”越来越像市场信息而非科学结论；与此同时，版权诉讼、数据治理与欧盟透明度规则要求模型提供方披露来源、标识生成内容并尊重许可。技术创新与合规能力将成为下一阶段竞争力的两面。[cite:55](#cite-55)[cite:56](#cite-56)[cite:57](#cite-57)[cite:101](#cite-101)[cite:106](#cite-106)[cite:107](#cite-107)

### 9.2 趋势与不确定性

- **趋势一：生成模型“编辑器化”。** 2026 年所有主要厂商都把“对象隔离、图层、透明背景、可编辑文字、矢量输出”作为重点；未来的文生图模型将更像“可对话的设计工具”，而不是一次性图像采样器。[cite:67](#cite-67)[cite:85](#cite-85)[cite:62](#cite-62)[cite:81](#cite-81)
- **趋势二：推理与工具调用成为标配。** GPT Image 2 的 Thinking + 网页搜索、Seedream 5.0 Lite 的实时检索、HunyuanImage 3.0 的原生 CoT 都指向同一方向：生成前先理解、生成中可检索、生成后可校验；这会把图像生成与搜索、代码、排版、设计系统更紧密地连接起来。[cite:62](#cite-62)[cite:84](#cite-84)[cite:89](#cite-89)
- **趋势三：效率分层与端侧化。** 从 0.39B 的 DreamLite2、4B 的 FLUX.2 [klein] 到 6B 的 Z-Image，小模型在质量和速度上持续逼近上一代大模型；“云端旗舰 + 端侧/私有化小模型”的混合部署可能成为企业默认架构。[cite:95](#cite-95)[cite:74](#cite-74)[cite:88](#cite-88)
- **主要不确定性**：其一，OpenAI、Google 等闭源模型未公开底层架构与数据，路线判断只能依赖第三方评测与行为观察；其二，第三方榜单（LMArena、Artificial Analysis 及各类汇总）的模型命名、投票样本与时间截面不同，排名可能快速变化，且存在第三方自评与厂商自评的激励偏差；其三，市场规模与采用量统计口径差异巨大（如 Fortune Business Insights 与 Adobe ARR 的对比），不能直接外推；其四，版权与监管判决仍在演化，Getty 案的上诉结果、欧盟透明度规则的具体执行与美国诉讼进展都存在法域差异；其五，生成内容的长期偏见、深度伪造与 CSAM 风险无法仅靠水印解决，需要平台、模型方与法律共同治理；其六，部分 2026 年底发布的新模型仅见官方博客或第三方平台，尚缺同行评议与独立复现。[cite:62](#cite-62)[cite:108](#cite-108)[cite:109](#cite-109)[cite:98](#cite-98)[cite:99](#cite-99)[cite:101](#cite-101)[cite:103](#cite-103)[cite:106](#cite-106)[cite:107](#cite-107)
- **值得跟踪的指标**：统一模型在长文本与多语种排版上的字符级准确率；多轮编辑的一致性衰减曲线；图层/矢量输出在真实设计工作流中的采用率；小模型在消费级硬件上的推理延迟与质量差距；开放权重模型的许可变化；LMArena 与 Artificial Analysis 的跨平台一致性；以及版权判决对训练数据授权市场的影响。[cite:55](#cite-55)[cite:67](#cite-67)[cite:74](#cite-74)[cite:101](#cite-101)[cite:108](#cite-108)


---

## 十、来源

<a id="cite-1"></a>[cite:1] arXiv:1511.02793 — Generating Images from Captions with Attention (AlignDRAW) — https://arxiv.org/abs/1511.02793

<a id="cite-2"></a>[cite:2] arXiv:1605.05396 — Generative Adversarial Text to Image Synthesis — https://arxiv.org/abs/1605.05396

<a id="cite-3"></a>[cite:3] arXiv:1612.03242 — StackGAN: Text to Photo-realistic Image Synthesis with Stacked Generative Adversarial Networks — https://arxiv.org/abs/1612.03242

<a id="cite-4"></a>[cite:4] arXiv:1711.10485 — AttnGAN: Fine-Grained Text to Image Generation with Attentional Generative Adversarial Networks — https://arxiv.org/abs/1711.10485

<a id="cite-5"></a>[cite:5] AI Wiki — Text-to-Image Models — https://aiwiki.ai/wiki/text-to-image_models

<a id="cite-6"></a>[cite:6] arXiv:1611.07004v2 — Image-to-Image Translation with Conditional Adversarial Networks (pix2pix) — https://arxiv.org/abs/1611.07004v2

<a id="cite-7"></a>[cite:7] arXiv:1703.10593v7 — Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks (CycleGAN) — https://arxiv.org/abs/1703.10593v7

<a id="cite-8"></a>[cite:8] arXiv:1903.07291 — Semantic Image Synthesis with Spatially-Adaptive Normalization (SPADE) — https://arxiv.org/abs/1903.07291

<a id="cite-9"></a>[cite:9] arXiv:1609.04802 — Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network (SRGAN) — https://arxiv.org/abs/1609.04802

<a id="cite-10"></a>[cite:10] arXiv:2107.10833 — Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data — https://arxiv.org/abs/2107.10833

<a id="cite-11"></a>[cite:11] arXiv:1508.06576 — A Neural Algorithm of Artistic Style — https://arxiv.org/abs/1508.06576

<a id="cite-12"></a>[cite:12] arXiv:2109.07161 — Resolution-robust Large Mask Inpainting with Fourier Convolutions (LaMa) — https://arxiv.org/abs/2109.07161

<a id="cite-13"></a>[cite:13] arXiv:2102.12092 — Zero-Shot Text-to-Image Generation (DALL-E) — https://arxiv.org/abs/2102.12092

<a id="cite-14"></a>[cite:14] arXiv:2206.10789 — Scaling Autoregressive Models for Content-Rich Text-to-Image Generation (Parti) — https://arxiv.org/abs/2206.10789

<a id="cite-15"></a>[cite:15] arXiv:2006.11239 — Denoising Diffusion Probabilistic Models (DDPM) — https://arxiv.org/abs/2006.11239

<a id="cite-16"></a>[cite:16] arXiv:2010.02502 — Denoising Diffusion Implicit Models (DDIM) — https://arxiv.org/abs/2010.02502

<a id="cite-17"></a>[cite:17] arXiv:2207.12598 — Classifier-Free Diffusion Guidance — https://arxiv.org/abs/2207.12598

<a id="cite-18"></a>[cite:18] arXiv:2112.10752 — High-Resolution Image Synthesis with Latent Diffusion Models — https://arxiv.org/abs/2112.10752

<a id="cite-19"></a>[cite:19] arXiv:2112.10741 — GLIDE: Towards Photorealistic Image Generation and Editing with Text-Guided Diffusion Models — https://arxiv.org/abs/2112.10741

<a id="cite-20"></a>[cite:20] arXiv:2204.06125 — Hierarchical Text-Conditional Image Generation with CLIP Latents (DALL-E 2) — https://arxiv.org/abs/2204.06125

<a id="cite-21"></a>[cite:21] AI Wiki — DALL-E 2 — https://aiwiki.ai/wiki/dall_e_2

<a id="cite-22"></a>[cite:22] arXiv:2205.11487 — Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding (Imagen) — https://arxiv.org/abs/2205.11487

<a id="cite-23"></a>[cite:23] Stability AI — Celebrating one year(ish) of Stable Diffusion … and what a year it's been! — https://stability.ai/news/celebrating-one-year-of-stable-diffusion

<a id="cite-24"></a>[cite:24] arXiv:2210.08402 — LAION-5B: An open large-scale dataset for training next generation image-text models — https://arxiv.org/abs/2210.08402

<a id="cite-25"></a>[cite:25] arXiv:2108.01073 — SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations — https://arxiv.org/abs/2108.01073

<a id="cite-26"></a>[cite:26] arXiv:2111.05826 — Palette: Image-to-Image Diffusion Models — https://arxiv.org/abs/2111.05826

<a id="cite-27"></a>[cite:27] AI Wiki — Image-to-Image Models — https://aiwiki.ai/wiki/image-to-image_models

<a id="cite-28"></a>[cite:28] arXiv:2307.01952 — SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis — https://arxiv.org/abs/2307.01952

<a id="cite-29"></a>[cite:29] OpenAI — Improving Image Generation with Better Captions (DALL-E 3) — https://cdn.openai.com/papers/dall-e-3.pdf

<a id="cite-30"></a>[cite:30] arXiv:2212.09748 — Scalable Diffusion Models with Transformers (DiT) — https://arxiv.org/abs/2212.09748

<a id="cite-31"></a>[cite:31] arXiv:2408.07009 — Imagen 3 — https://arxiv.org/abs/2408.07009

<a id="cite-32"></a>[cite:32] Google Blog — Fuel your creativity with new generative media models and tools (Imagen 4, May 2025) — https://blog.google/innovation-and-ai/products/generative-media-models-io-2025/

<a id="cite-33"></a>[cite:33] arXiv:2403.03206 — Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (Stable Diffusion 3) — https://arxiv.org/abs/2403.03206

<a id="cite-34"></a>[cite:34] Stability AI — Stable Diffusion 3: Research Paper — https://stability.ai/news-updates/stable-diffusion-3-research-paper

<a id="cite-35"></a>[cite:35] Stability AI — Introducing Stable Diffusion 3.5 — https://stability.ai/news-updates/introducing-stable-diffusion-3-5

<a id="cite-36"></a>[cite:36] Black Forest Labs — Announcing Black Forest Labs (FLUX.1, August 1, 2024) — https://bfl.ai/blog/24-08-01-bfl

<a id="cite-37"></a>[cite:37] arXiv:2302.05543 — Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet) — https://arxiv.org/abs/2302.05543

<a id="cite-38"></a>[cite:38] arXiv:2211.09800 — InstructPix2Pix: Learning to Follow Image Editing Instructions — https://arxiv.org/abs/2211.09800

<a id="cite-39"></a>[cite:39] arXiv:2308.06721 — IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models — https://arxiv.org/abs/2308.06721

<a id="cite-40"></a>[cite:40] arXiv:2208.12242 — DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation — https://arxiv.org/abs/2208.12242

<a id="cite-41"></a>[cite:41] arXiv:2208.01618 — An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion — https://arxiv.org/abs/2208.01618

<a id="cite-42"></a>[cite:42] arXiv:2106.09685 — LoRA: Low-Rank Adaptation of Large Language Models — https://arxiv.org/abs/2106.09685

<a id="cite-43"></a>[cite:43] Adobe — Adobe Unveils Firefly, a Family of new Creative Generative AI Models (March 2023) — https://www.adobe.com/content/dam/cc/hk_en/newsroom/pdf/2023/Adobe_Unveils_Firefly_a_Family_of_new_Creative_Generative_AI_HK_EN_20230328.pdf

<a id="cite-44"></a>[cite:44] AI Wiki — Midjourney — https://aiwiki.ai/wiki/midjourney

<a id="cite-45"></a>[cite:45] Midjourney Documentation — Legacy Features — https://docs.midjourney.com/hc/en-us/articles/33329788681101-Legacy-Features

<a id="cite-46"></a>[cite:46] Midjourney Documentation — Version — https://docs.midjourney.com/hc/en-us/articles/32199405667853-Version

<a id="cite-47"></a>[cite:47] arXiv:2411.16164 — Text-to-Image Synthesis: A Decade Survey — https://arxiv.org/abs/2411.16164

<a id="cite-48"></a>[cite:48] arXiv:2505.02527 — Text to Image Generation and Editing: A Survey — https://arxiv.org/abs/2505.02527

<a id="cite-49"></a>[cite:49] arXiv:2502.13081 — Personalized Image Generation with Deep Generative Models: A Decade Survey — https://arxiv.org/abs/2502.13081

<a id="cite-50"></a>[cite:50] arXiv:2607.25642 — Instruction-based Image Editing: A Survey on Data, Models, Evaluation, and Applications — https://arxiv.org/abs/2607.25642

<a id="cite-51"></a>[cite:51] arXiv:2505.02567 — Unified Multimodal Understanding and Generation Models: Advances, Challenges, and Opportunities — https://arxiv.org/abs/2505.02567

<a id="cite-52"></a>[cite:52] arXiv:2310.11513 — GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment — https://arxiv.org/abs/2310.11513

<a id="cite-53"></a>[cite:53] NeurIPS 2023 — T2I-CompBench: A Comprehensive Benchmark for Open-world Compositional Text-to-image Generation — https://papers.nips.cc/paper_files/paper/2023/file/f8ad010cdd9143dbb0e9308c093aff24-Paper-Datasets_and_Benchmarks.pdf

<a id="cite-54"></a>[cite:54] arXiv:2306.09341 — Human Preference Score v2: A Solid Benchmark for Evaluating Human Preferences of Text-to-Image Synthesis — https://arxiv.org/abs/2306.09341

<a id="cite-55"></a>[cite:55] arXiv:2512.16853 — GenEval 2: Addressing Benchmark Drift in Text-to-Image Evaluation — https://arxiv.org/abs/2512.16853

<a id="cite-56"></a>[cite:56] arXiv:2603.28547 — GEditBench v2: A Human-Aligned Benchmark for General Image Editing — https://arxiv.org/html/2603.28547

<a id="cite-57"></a>[cite:57] arXiv:2602.06013 — GenArena: How Can We Achieve Human-Aligned Evaluation for Visual Generation Tasks? — https://arxiv.org/html/2602.06013

<a id="cite-58"></a>[cite:58] OpenAI — Introducing 4o Image Generation — https://openai.com/index/introducing-4o-image-generation/

<a id="cite-59"></a>[cite:59] USENIX — The Democratization of AI Image Generation: An Emerging Threat to Privacy and Trust — https://www.usenix.org/sites/default/files/the_democratization_of_ai_image_generation__an_emerging_threat_to_privacy_and_trust.pdf

<a id="cite-60"></a>[cite:60] OpenAI — Introducing ChatGPT Images 2.0 (April 21, 2026) — https://openai.com/zh-Hans-CN/index/introducing-chatgpt-images-2-0/

<a id="cite-61"></a>[cite:61] OpenAI (via Public) — The new ChatGPT Images is here (GPT Image 1.5) — https://www.pubt.io/view/DFE7B110E3B3D88FC3A6D9055FBC3B71508CB553

<a id="cite-62"></a>[cite:62] AI Wiki — GPT Image 2 — https://aiwiki.ai/wiki/gpt_image_2

<a id="cite-63"></a>[cite:63] OpenRouter — GPT Image 2.6 Sunburst — https://openrouter.ai/openai/gpt-image-2.6-sunburst-20261104

<a id="cite-64"></a>[cite:64] Microsoft Foundry / Azure — gpt-image-2.6-sunburst — https://ai.azure.com/catalog/models/gpt-image-2.6-sunburst

<a id="cite-65"></a>[cite:65] Google Blog — Introducing Nano Banana Pro (Nov 20, 2025) — https://blog.google/innovation-and-ai/products/nano-banana-pro/

<a id="cite-66"></a>[cite:66] Google Blog — Nano Banana 2: Combining Pro capabilities with lightning-fast speed (Feb 26, 2026) — https://blog.google/innovation-and-ai/technology/ai/nano-banana-2/

<a id="cite-67"></a>[cite:67] Google Blog — Nano Banana 3 brings precise creative control to your images (Dec 8, 2026) — https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/

<a id="cite-68"></a>[cite:68] Google Blog — Nano Banana AI image editing coming to Lens, Photos and more — https://blog.google/technology/ai/nano-banana-google-products/

<a id="cite-69"></a>[cite:69] Google Blog — Nano Banana: updated image editing model (Gemini 2.5 Flash Image) — https://blog.google/products/gemini/updated-image-editing-model/

<a id="cite-70"></a>[cite:70] Google Blog — Start building with Nano Banana 2 Lite and Gemini Omni Flash — https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-omni-flash-nano-banana-2-lite/

<a id="cite-71"></a>[cite:71] Black Forest Labs — Introducing FLUX.1 Kontext and the BFL Playground (May 29, 2025) — https://bfl.ai/blog/flux-1-kontext

<a id="cite-72"></a>[cite:72] arXiv:2506.15742 — FLUX.1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space — https://arxiv.org/abs/2506.15742

<a id="cite-73"></a>[cite:73] Black Forest Labs — FLUX.2: Frontier Visual Intelligence (Nov 25, 2025) — https://bfl.ai/blog/flux-2

<a id="cite-74"></a>[cite:74] Black Forest Labs — FLUX.2 [klein]: Towards Interactive Visual Intelligence — https://bfl.ai/blog/flux2-klein-towards-interactive-visual-intelligence

<a id="cite-75"></a>[cite:75] Black Forest Labs — Introducing FLUX 3.1 Image (Dec 3, 2026) — https://bfl.ai/blog/flux-3-1

<a id="cite-76"></a>[cite:76] Black Forest Labs — Release Notes — https://docs.bfl.ml/release-notes

<a id="cite-77"></a>[cite:77] Qwen Blog — Qwen-Image: Crafting with Native Text Rendering (Aug 4, 2025) — https://qwenlm.github.io/blog/qwen-image/

<a id="cite-78"></a>[cite:78] arXiv:2508.02324 — Qwen-Image Technical Report — https://arxiv.org/abs/2508.02324

<a id="cite-79"></a>[cite:79] arXiv:2605.10730 — Qwen-Image-2.0 Technical Report — https://arxiv.org/abs/2605.10730

<a id="cite-80"></a>[cite:80] Alibaba Cloud Model Studio — qwen-image-2.1-pro — https://help.aliyun.com/zh/model-studio/qwen-image-2-1-pro

<a id="cite-81"></a>[cite:81] QwenCloud — Model releases (qwen-image-3.0-pro) — https://docs.qwencloud.com/changelog/models

<a id="cite-82"></a>[cite:82] arXiv:2509.20427 — Seedream 4.0: Toward Next-generation Multimodal Image Generation — https://arxiv.org/abs/2509.20427

<a id="cite-83"></a>[cite:83] ByteDance Seed — Seedream 4.0 Officially Released: Beyond Drawing, Into Imagination — https://seed.bytedance.com/en/blog/seedream-4-0-officially-released-beyond-drawing-into-imagination

<a id="cite-84"></a>[cite:84] 字节跳动 Seed — “思考”更深，生成更准｜Seedream 5.0 Lite 发布 — https://seed.bytedance.com/zh/blog/deeper-thinking-more-accurate-generation-introducing-seedream-5-0-lite

<a id="cite-85"></a>[cite:85] 字节跳动 Seed — 不止“生成”，更懂“设计”｜Seedream 5.0 Pro 发布 — https://research.doubao.com/zh/blog/beyond-generation-it-understands-design-introducing-seedream-5-0-pro

<a id="cite-86"></a>[cite:86] BytePlus — BytePlus Unveils Seedream 4.5: Precision-Focused Upgrade — https://www.byteplus.com/zh-CN/blog/seedream4-5

<a id="cite-87"></a>[cite:87] AI Wiki — Seedream — https://aiwiki.ai/wiki/seedream

<a id="cite-88"></a>[cite:88] arXiv:2511.22699 — Z-Image: An Efficient Image Generation Foundation Model with Single-Stream Diffusion Transformer — https://arxiv.org/abs/2511.22699

<a id="cite-89"></a>[cite:89] arXiv:2509.23951 — HunyuanImage 3.0 Technical Report — https://arxiv.org/abs/2509.23951

<a id="cite-90"></a>[cite:90] 澎湃新闻 — 全球AI生图新王诞生！腾讯混元图像3.0登顶了 — https://m.thepaper.cn/newsdetail_forward_31730593

<a id="cite-91"></a>[cite:91] ByteDance Seed — BAGEL: The Open-Source Unified Multimodal Model - An All-in-One Model! — https://seed.bytedance.com/en/blog/seed-research-bagel-the-open-source-unified-multimodal-model-an-all-in-one-model

<a id="cite-92"></a>[cite:92] arXiv:2506.18871 — OmniGen2: Exploration to Advanced Multimodal Generation — https://arxiv.org/abs/2506.18871

<a id="cite-93"></a>[cite:93] 虎嗅 — Ideogram 4.6 Dev图像生成编辑模型开源（2026-12-11） — https://m.huxiu.com/ainews/16937.html

<a id="cite-94"></a>[cite:94] Microsoft Learn — Deploy and use MAI image models in Microsoft Foundry — https://learn.microsoft.com/zh-hk/azure/foundry/foundry-models/how-to/use-foundry-models-mai-image

<a id="cite-95"></a>[cite:95] arXiv:2612.12225v3 — DreamLite2: Efficient On-Device Image Generation and Editing with Hybrid Diffusion Transformer — https://arxiv.org/html/2612.12225v3

<a id="cite-96"></a>[cite:96] SQ Magazine — AI Image Generation Statistics 2026: Volume, Users, Risks — https://sqmagazine.co.uk/ai-image-generation-statistics/

<a id="cite-97"></a>[cite:97] Vercel — AI Gateway Production Index, July 2026 — https://vercel.com/blog/ai-gateway-production-index-july-2026

<a id="cite-98"></a>[cite:98] Fortune Business Insights — AI Image Generator Market Size, Share & Industry Growth 2034 — https://www.fortunebusinessinsights.com/ai-image-generator-market-108604

<a id="cite-99"></a>[cite:99] Bot Memo — AI Art Statistics 2026: Market, Law, and Creators — https://botmemo.com/ai-art-statistics

<a id="cite-100"></a>[cite:100] Atlas Cloud — Model Mix 2026: Which image, video, audio and language models builders use — https://links.atlascloud.ai/hubfs/243025884/model-mix-2026/model-mix-2026.pdf?hsLang=en

<a id="cite-101"></a>[cite:101] England and Wales High Court — Getty Images v Stability AI, Approved Judgment [2025] EWHC 2863 (Ch) — https://www.judiciary.uk/wp-content/uploads/2025/11/Getty-Images-v-Stability-AI.pdf

<a id="cite-102"></a>[cite:102] Getty Images — Getty Images Reports Third Quarter 2025 Results — https://gettyimages.gcs-web.com/news-releases/news-release-details/getty-images-reports-third-quarter-2025-results

<a id="cite-103"></a>[cite:103] England and Wales Court of Appeal — Getty v Stability [2026] EWCA Civ 1599 — https://www.bailii.org/ew/cases/EWCA/Civ/2026/1599.pdf

<a id="cite-104"></a>[cite:104] LAION — Releasing Re-LAION-5B: transparent iteration on LAION-5B with additional safety fixes (Aug 30, 2024) — https://laion.ai/blog/relaion-5b/

<a id="cite-105"></a>[cite:105] arXiv:2506.17185v1 — A Common Pool of Privacy Problems: Legal and Technical Lessons from a Large-Scale Web-Scraped Machine Learning Dataset — https://arxiv.org/pdf/2506.17185v1

<a id="cite-106"></a>[cite:106] European Commission — Transparency obligations under Article 50 of the AI Act — https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act

<a id="cite-107"></a>[cite:107] 新华网 — 欧盟宣布扩大实施《人工智能法》（2026-07-31） — https://www.news.cn/world/20260731/8fa97d0aefa2467fbfa39096050c1378/c.html

<a id="cite-108"></a>[cite:108] IoT Digital Twin PLM — Image Generation Model Leaderboard: December 2026 — https://iotdigitaltwinplm.com/image-generation-model-leaderboard-december-2026-nano-banana-3-gpt-image-flux-seedream-compared-elo-editing-benchmarks/

<a id="cite-109"></a>[cite:109] 17NAS — Best AI Image Generators 2026: Model Leaderboard (LMArena snapshot, Dec 16, 2026) — https://17nas.com/image-leaderboard.php?f=cn&lang=en-US

<a id="cite-110"></a>[cite:110] AI Wiki — Flux (text-to-image model) — https://aiwiki.ai/wiki/flux
