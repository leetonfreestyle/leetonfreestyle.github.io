# 端侧大模型部署与 NPU 模型压缩领域发展脉络调研报告

> 调研截止日期：2026-12-19｜覆盖时间范围：2015 年至 2026 年 12 月｜研究对象：终端与边缘侧大语言模型及多模态模型的压缩方法、NPU 工具链、推理引擎、芯片平台与端侧模型

## 摘要

- 端侧大模型部署指在手机、PC、车机、机器人、可穿戴与嵌入式设备上本地完成十亿至数百亿参数模型的推理。它与云端推理的根本差异在于约束结构：内存容量与内存带宽决定解码吞吐，电池与散热决定可持续算力，NPU 的整数矩阵单元、静态 shape 编译与算子覆盖决定压缩格式能否真正落地。[cite:32](#cite-32)[cite:38](#cite-38)[cite:39](#cite-39)
- 发展脉络可分为四段：2015–2019 年以剪枝、定点量化与移动端 CNN 架构搜索为主；2020–2022 年 MCUNet 把 TinyML 推向微控制器，整数算术量化与低比特训练奠定 NPU 友好范式；2023–2024 年 GPTQ、AWQ、SmoothQuant、SparseGPT、Wanda、Minitron 等把压缩对象转向十亿参数以上的 Transformer，llama.cpp、ExecuTorch、MLC-LLM、QNN、Core ML 等工具链成型；2025–2026 年进入“QAT 常态化、极限低比特、端侧智能体与 MoE”阶段。[cite:1](#cite-1)[cite:2](#cite-2)[cite:24](#cite-24)[cite:5](#cite-5)[cite:7](#cite-7)[cite:16](#cite-16)[cite:20](#cite-20)
- 量化是端侧压缩的主线：W8A8 适合具备整数向量单元的 NPU，W4A16 与“w4+w8 混合层”是当前手机 NPU 运行 3B–8B 模型的主流格式，W4A8、子 4-bit 与 INT2 正在 2026 年的新平台上出现；PTQ 负责快速适配，QAT 负责把 2-bit/4-bit 精度损失压到可接受范围，Gemma 3、Gemma 4 与 Apple 端侧模型均把 QAT 作为正式发布格式。[cite:2](#cite-2)[cite:6](#cite-6)[cite:7](#cite-7)[cite:12](#cite-12)[cite:45](#cite-45)[cite:86](#cite-86)[cite:56](#cite-56)
- 剪枝与蒸馏承担“减小参数规模”的职责：SparseGPT 与 Wanda 证明十亿级模型可一次性稀疏化，Sheared LLaMA、Minitron 把结构化剪枝与知识蒸馏组合成可复现的小模型产线，Gemma 2 的 2B/9B 与 Apple 端侧模型均以蒸馏替代单纯下一词预测训练。[cite:16](#cite-16)[cite:17](#cite-17)[cite:19](#cite-19)[cite:20](#cite-20)[cite:44](#cite-44)[cite:55](#cite-55)
- 工具链呈现“通用框架 + 芯片厂商 SDK”双层结构：llama.cpp 以 GGUF 与 K-quants 占据社区生态，ExecuTorch、LiteRT-LM、ONNX Runtime GenAI、MLC-LLM 提供跨平台导出与运行时，高通 QNN/QAIRT/AI Hub、联发科 NeuroPilot、Apple Core ML 与 ANE、华为 MindIE/CANN、瑞芯微 RKNN/RKLLM、Arm KleidiAI/Ethos-U 负责把压缩后的图映射到具体 NPU。[cite:58](#cite-58)[cite:63](#cite-63)[cite:89](#cite-89)[cite:60](#cite-60)[cite:61](#cite-61)[cite:62](#cite-62)[cite:64](#cite-64)[cite:97](#cite-97)[cite:99](#cite-99)
- 2022–2024 年已有跨代际事件，2026 年的新变化集中体现为“平台侧把 30B MoE 作为端侧卖点、模型侧把 1GB 内存占用作为目标、工具链侧把 LLM 纳入系统服务”：第六代骁龙 8 超级至尊版与天玑 9600 Pro 均宣称支持 30B 级 MoE 端侧运行，Gemma 4 E2B 文本模型经 QAT 后小于 1GB，LFM2.5-1.2B-Thinking 在手机内不足 900MB，Qwen3.5-0.8B 已进入 RKLLM 支持列表。[cite:72](#cite-72)[cite:77](#cite-77)[cite:86](#cite-86)[cite:108](#cite-108)[cite:62](#cite-62)
- 系统层优化决定同一压缩模型的真实体验：异构调度把 prefill 交给 NPU、把对异常值敏感的浮点算子与解码留给 CPU/GPU；投机解码在端侧以自投机草稿、硬件协同草稿等形式落地；KV cache 压缩通过局部/全局注意力配比、跨层共享、低比特缓存与闪存卸载缓解长上下文内存压力。[cite:32](#cite-32)[cite:38](#cite-38)[cite:34](#cite-34)[cite:67](#cite-67)[cite:45](#cite-45)[cite:56](#cite-56)[cite:14](#cite-14)[cite:35](#cite-35)
- 评测口径仍是争议焦点：MLPerf Client 与 MLPerf Mobile 强调真实负载下的首 token 延迟与生成吞吐，Geekbench AI 与 AI Benchmark 提供分精度分项，但 TOPS 峰值、平台合并算力与端到端 tokens/s 之间缺乏统一换算；2026 年多项表征研究进一步指出手机 NPU 在解码阶段常落后于 CPU，说明“压缩格式—硬件单元—调度策略”必须协同设计。[cite:102](#cite-102)[cite:103](#cite-103)[cite:105](#cite-105)[cite:107](#cite-107)[cite:109](#cite-109)[cite:38](#cite-38)[cite:39](#cite-39)
- 趋势上，端侧部署正从“把云端模型裁小”转向“面向 NPU 联合设计模型架构、压缩格式与运行时”：2-bit/混合精度 QAT、逐层嵌入与可弹性伸缩结构、端云分流与隐私保证、以及以智能体任务为单位的多模型编排，将成为 2027 年前后的主要竞争维度。[cite:84](#cite-84)[cite:56](#cite-56)[cite:82](#cite-82)[cite:77](#cite-77)[cite:44](#cite-44)

## 技术演进图谱（Mermaid）

该领域 2015–2026 年的演进可按“模型规模跃迁 + 硬件形态变化”划分为四个阶段：卷积时代的剪枝与整数推理、TinyML 与十亿级 Transformer 量化的起点、Transformer 压缩方法爆发与端侧工具链成型、QAT 常态化与极限内存下的端侧智能体。图中节点按年份与阶段排列，标出关键论文、关键模型或系统、关键技术报告与基准、里程碑事件四类对象，箭头表示方法的继承、替代或融合关系。演进的主动力是内存带宽与 NPU 整数矩阵单元对压缩格式的双向塑造，压缩从离线后处理逐步变为架构与工具链协同设计的一部分。

> 图例：蓝色 = 关键论文｜绿色 = 关键模型或系统｜橙色 = 关键技术报告、规范或评测｜粉色 = 里程碑事件。

```mermaid
flowchart LR
  subgraph SG1["2015–2019 · 卷积压缩与整数推理"]
    direction TB
    DC["2015 · Deep Compression<br/>剪枝、量化聚类与霍夫曼编码的三段式压缩"]:::paper
    IA["2017–2018 · 整数算术量化<br/>伪量化训练与 8 位整数推理范式"]:::paper
    MN["2018 · MnasNet<br/>把真实手机延迟纳入架构搜索目标"]:::paper
    OFA["2019 · Once-for-All<br/>超网按硬件配置生成特化子网络"]:::paper
    DB["2019 · DistilBERT<br/>教师软标签蒸馏出六成参数学生模型"]:::paper
  end
  subgraph SG2["2020–2022 · TinyML 与十亿级量化起点"]
    direction TB
    MCU["2020 · MCUNet<br/>TinyNAS 与 TinyEngine 联合设计微控制器推理"]:::paper
    LORA["2021 · LoRA<br/>冻结基座仅训练低秩矩阵，显著降低适配存储"]:::paper
    I8["2022 · LLM.int8()<br/>发现激活离群通道并提出混合精度分解"]:::paper
    M1(["2020 · 里程碑：TinyML 登上微控制器<br/>内存与能耗取代算力成为主约束"]):::milestone
  end
  subgraph SG3["2023–2024 · Transformer 压缩爆发与工具链成型"]
    direction TB
    GPTQ["2022–2023 · GPTQ<br/>二阶误差补偿把权重量化到 3–4 位"]:::paper
    SQ["2022–2023 · SmoothQuant<br/>逐通道缩放均衡激活与权重的量化难度"]:::paper
    LQAT["2023 · LLM-QAT<br/>无数据蒸馏式量化感知训练"]:::paper
    QS["2024 · QServe<br/>W4A8KV4 量化格式与计算核协同设计"]:::paper
    NPU["2024 · llm.npu<br/>首个系统化利用手机 NPU 加速 prefill 的工作"]:::paper
    L32["2024 · Llama 3.2 1B/3B<br/>首日适配高通与联发科并经 ExecuTorch 分发"]:::model
    M2(["2024 · 里程碑：端侧模型与工具链成型<br/>通用框架与厂商 SDK 形成双层栈"]):::milestone
  end
  subgraph SG4["2025–2026 · QAT 常态化与端侧智能体"]
    direction TB
    G3R["2025 · Gemma 3 技术报告与 QAT 检查点<br/>int4 内存表与 5:1 局部全局注意力配比"]:::report
    G3N["2025 · Gemma 3n<br/>MatFormer 嵌套结构与逐层嵌入压低内存"]:::model
    APL["2025 · Apple 端侧约 3B 模型<br/>2-bit QAT、KV 共享与 LoRA 适配器"]:::model
    SD8["2026 · 第六代骁龙 8 超级至尊版<br/>Element Accelerator 与 30B MoE 端侧落地"]:::model
    G4["2026 · Gemma 4 QAT 版本<br/>移动专用格式使 E2B 文本模型低于 1GB"]:::report
    MLP["2026 · MLPerf Mobile v6.0<br/>移动基准首次纳入端侧 LLM 测试与 NPU 加速"]:::report
    MX["2026 · MixFold<br/>原生 3-bit 与对称 2-bit 按输出通道分组对齐矩阵单元"]:::paper
    M3(["2026 · 里程碑：30B MoE 与 1GB 目标<br/>端侧竞争转向智能体与极限内存"]):::milestone
  end
  DC -->|"剪枝加量化流水线"| IA
  MN -->|"硬件延迟感知搜索"| OFA
  OFA -->|"弹性嵌套结构思想"| G3N
  DB -->|"蒸馏替代参数规模"| G3R
  IA -->|"伪量化节点与直通估计器"| LQAT
  IA -->|"QAT 方法源头"| G3R
  MCU -->|"模型与系统协同设计方法论"| NPU
  MCU -->|"TinyNAS 加 TinyEngine"| M1
  M1 -->|"能耗优先的评价习惯"| NPU
  LORA -->|"低秩适配器"| APL
  I8 -->|"平移离群值到权重侧"| SQ
  I8 -->|"保留高精度激活的 W4A16 路线"| GPTQ
  SQ -->|"激活量化路线"| QS
  GPTQ -->|"W4A16 权重格式"| L32
  GPTQ -->|"per-channel int4 导出"| G3R
  LQAT -->|"量化感知训练常态化"| G3R
  LQAT -->|"数据自由 QAT"| G4
  QS -->|"量化格式与系统协同"| MX
  NPU -->|"NPU 微架构约束"| MX
  L32 -->|"成为移动基准测试模型"| MLP
  L32 -->|"端侧模型谱系成型"| M2
  APL -->|"端侧能力服务化"| M3
  G3R -->|"QAT 作为正式发布格式"| G4
  G3N -->|"逐层嵌入与嵌套子网"| G4
  SD8 -->|"MoE 落地端侧"| M3
  G4 -->|"1GB 内存目标"| M3
  classDef paper fill:#e0e7ff,stroke:#1a56db,color:#1e293b
  classDef model fill:#d1fae5,stroke:#059669,color:#1e293b
  classDef report fill:#fef3c7,stroke:#d97706,color:#1e293b
  classDef milestone fill:#fce7f3,stroke:#db2777,color:#1e293b
```

```mermaid
timeline
  title 关键里程碑时间线
  2015 : Deep Compression : 剪枝量化与编码确立三段式压缩
  2017 : 整数算术量化 : 伪量化训练与 8 位整数推理成型
  2018 : MnasNet : 把真实设备延迟纳入架构搜索
  2019 : Once-for-All : 超网按硬件配置生成特化子网
  2020 : MCUNet : 深度推理下沉到微控制器
  2021 : LoRA : 低秩适配成为端侧任务定制载体
  2022 : LLM.int8() : 揭示激活离群值并给出混合精度分解
  2023 : LLM-QAT : 量化感知训练扩展到十亿级模型
  2024 : Llama 3.2 与 ExecuTorch : 端侧模型与分发工具链同步成型
  2025 : Gemma 3 QAT 检查点 : QAT 成为端侧模型正式发布格式
  2025 : Gemma 3n : MatFormer 与逐层嵌入实现弹性内存
  2026 : Gemma 4 QAT : E2B 文本模型内存降到 1GB 以下
  2026 : MLPerf Mobile v6.0 : 移动基准首次纳入端侧 LLM 测试
```

## 一、概念界定：端侧部署的约束模型与压缩三要素

### 1.1 端侧、边缘与嵌入式：研究对象的边界

端侧大模型部署（on-device LLM deployment）指把参数量在数亿到数百亿之间的语言模型或多模态模型，放到用户直接持有的终端或靠近数据源的边缘设备上执行推理，而不是把请求发往数据中心。按照算力与内存量级，现有文献与工程实践大致把承载设备分为三档：一是智能手机、平板、AI PC 与车机，典型内存 8–64 GB，配备独立 NPU 或 GPU，可运行 1B–8B 稠密模型，2026 年的新平台开始宣称支持 30B 级混合专家模型[cite:72](#cite-72)[cite:77](#cite-77)；二是单板计算机、边缘盒子与机器人控制器，例如瑞芯微 RK3588 的 6 TOPS NPU、NVIDIA Jetson AGX Thor 的 128 GB 统一内存与 2070 FP4 TFLOPS，覆盖 1B–70B 模型[cite:98](#cite-98)[cite:93](#cite-93)[cite:35](#cite-35)；三是微控制器与超低功耗 IoT 设备，典型内存为几十 KB 到几 MB，只能运行关键词唤醒、视觉唤醒词等小模型，是 TinyML 的领地[cite:24](#cite-24)[cite:104](#cite-104)。

与“边缘计算”一词相比，端侧部署更强调单设备、单用户、离线可用与隐私不出端；与“端云协同”相比，它只描述推理发生的位置，不限定是否回退到云端。Apple 在 2024 年把端侧模型与 Private Cloud Compute 组成两级推理架构，2025 年进一步把端侧约 3B 模型通过 Foundation Models framework 开放给开发者，是端侧与云端分工的典型样本[cite:82](#cite-82)[cite:83](#cite-83)[cite:56](#cite-56)。该领域的研究对象因此同时包含四件事：模型如何变小（压缩）、变小后如何在异构硬件上跑得快（编译与调度）、如何在有限内存中管理权重与 KV cache（内存系统）、以及如何衡量真实收益（评测）。

### 1.2 四类硬约束：内存与带宽、功耗与热、NPU 算子与精度、调度与编译

端侧部署与云端推理的第一个差别是解码阶段受内存带宽而非算力支配。自回归解码每生成一个 token，都要把全部权重从内存读入计算单元一次，算术强度约为每个权重 2 次浮点运算，远低于现代矩阵单元的峰值算力点。Apple 在 MLX 与 M5 的实测中明确指出，首 token 之后的逐词生成“由内存带宽而非算力界定”[cite:80](#cite-80)。用 \(P\) 表示参数量、\(b_w\) 表示每个权重的平均比特数、\(BW_{mem}\) 表示可用内存带宽、\(F_{peak}\) 表示有效算力，则单 token 解码时间的下界可写为：

\[
T_{dec} \approx \max\left(\frac{P \cdot b_w / 8}{BW_{mem}},\ \frac{2P}{F_{peak}}\right)
\]

其中第一项是权重搬运时间，第二项是计算时间。对 3B 参数模型，即使压到 4-bit，权重也要搬运约 1.5 GB；若手机可用带宽为 50 GB/s 量级，仅搬运就需约 30 ms，对应理论上限约 33 tokens/s，这解释了为什么高通 AI Hub 上 Llama 3.2 3B 在旗舰手机 NPU 上的解码速度为 24.8 tokens/s 量级，而同一平台的 prefill 可达 1673 tokens/s[cite:65](#cite-65)。prefill 阶段可并行处理整段提示，属于算力受限，NPU 的整数矩阵单元优势明显；decode 阶段属于带宽受限，CPU、GPU 与 NPU 的差距缩小，调度策略随之改变[cite:38](#cite-38)[cite:94](#cite-94)。

第二个差别来自内存容量，尤其是长上下文下的 KV cache。对层数 \(L\)、KV 头数 \(H_{kv}\)、每头维度 \(d_h\)、上下文长度 \(s\)、每元素比特数 \(b_{kv}\) 的模型：

\[
M_{KV} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot s \cdot \frac{b_{kv}}{8}
\]

Gemma 3 技术报告给出的实测表明，若采用全局注意力，32k 上下文时 KV cache 可占去模型权重大约 60% 的额外内存；把局部与全局注意力层比例改为 5:1、滑动窗口缩到 1024 后，该比例降到 15% 以下[cite:45](#cite-45)。Apple 2025 端侧模型通过让后半部分 Transformer 块共享前半部分的 KV cache，把 KV 内存与首 token 延迟同时降低约 37.5%[cite:56](#cite-56)。这使 KV 压缩从“加速技巧”上升为“能否放下模型”的约束条件。

第三个差别是 NPU 的算子与精度约束。手机与 PC 的 NPU 为卷积与 Transformer 设计，矩阵单元通常只原生支持少数整型位宽：高通 Hexagon 以 INT8/INT16 整数矩阵运算为核心，并通过“NPU 加异构计算”的白皮书说明浮点算子与异常值需由 CPU/GPU 协同处理[cite:68](#cite-68)[cite:69](#cite-69)；Apple Neural Engine 的权重量化参数在编译期被烘焙进程序，且 Core ML 不提供直接编程接口，2026 年的 Orion 工作整理了 20 条 MIL 中间表示、内存布局、编译限制与数值行为约束[cite:42](#cite-42)。这直接导致三类工程现象：其一，分组量化在 NPU 上可能被拆成多个子矩阵乘再以浮点归约，llm.npu 测得最高 10.7 倍的额外开销[cite:32](#cite-32)；其二，LayerNorm、Softmax 等浮点算子难以完全消除，需要回退到 CPU 或 GPU 执行[cite:32](#cite-32)[cite:67](#cite-67)；其三，不支持的位宽（如 3-bit、非对称 2-bit）要么在向量单元上解量化而抵消收益，要么迫使硬件增加原生数据类型，MixFold 在骁龙 8 Elite Gen 5 上用手工映射的原生整型运算才实现 1.16–1.41 倍解码加速[cite:39](#cite-39)。

第四个差别是调度与图编译。端侧 NPU 往往要求静态 shape，而提示长度天然可变；为不同长度重新编译图在手机上可能耗时数秒，llm.npu 报告 Gemma-2B 的图准备约需 11 秒[cite:32](#cite-32)。因此端侧引擎普遍采用预编译固定长度分块、动态形状回退、算子融合与内存复用等策略，这些策略与量化格式、权重布局相互耦合，构成“模型压缩—编译器—运行时”共同设计的问题[cite:36](#cite-36)[cite:40](#cite-40)。

| 约束类别 | 端侧典型条件 | 对模型与压缩的要求 | 代表证据与工作 |
|---|---|---|---|
| 内存容量 | 手机 8–16 GB、PC 16–64 GB、MCU 百 KB 级 | 权重比特数、KV cache 共享与低比特缓存、MoE 专家卸载 | Gemma 3 内存表、KIVI、Apple KV 共享 [cite:45](#cite-45)[cite:14](#cite-14)[cite:56](#cite-56) |
| 内存带宽 | 手机 LPDDR 数十 GB/s、PC 与 Jetson 更高 | 解码阶段必须降比特数，W4A16/INT4 成为主流 | MLX M5 结论、AI Hub 实测 [cite:80](#cite-80)[cite:65](#cite-65) |
| 功耗与散热 | 手机数瓦、笔记本数十瓦、机器人 130 W | 每瓦 token 数、峰值功耗与能效比纳入选型 | 天玑 9500 峰值功耗降 56%、Jetson Thor 130 W [cite:75](#cite-75)[cite:93](#cite-93) |
| NPU 算子与精度 | 原生 INT8/INT16，部分支持 FP8/INT2；静态 shape | 通道/分组粒度受硬件限制，浮点算子需回退，位宽需对齐矩阵单元 | llm.npu、MixFold、Orion [cite:32](#cite-32)[cite:39](#cite-39)[cite:42](#cite-42) |
| 调度与编译 | 图准备慢、异构单元共享内存 | 预编译分块、乱序调度、异构切分与同步 | HeteroInfer、sd.npu、AMD 混合路径 [cite:33](#cite-33)[cite:34](#cite-34)[cite:94](#cite-94) |

### 1.3 压缩三要素与“精度—延迟—内存—功耗”权衡

现有文献通常把端侧模型压缩归纳为三类基本手段，并辅以参数高效微调作为补偿。第一类是**表示精度**的压缩，即量化：把权重、激活与 KV cache 从 16 位浮点映射到 8 位、4 位乃至 2 位的整数或低精度浮点，可分为训练后量化（PTQ）与量化感知训练（QAT）[cite:3](#cite-3)[cite:2](#cite-2)[cite:9](#cite-9)。第二类是**结构稀疏**的压缩，即剪枝：移除不重要的权重、通道、注意力头或整层，得到非结构化稀疏或可直接被硬件利用的结构化稀疏[cite:16](#cite-16)[cite:17](#cite-17)[cite:18](#cite-18)[cite:19](#cite-19)。第三类是**参数规模与知识迁移**的压缩，即蒸馏与小模型设计：用大模型作为教师训练更小的学生，或直接以更优的数据配比与架构训练小模型，还包括低秩适配与矩阵分解等低秩方法[cite:25](#cite-25)[cite:21](#cite-21)[cite:20](#cite-20)[cite:15](#cite-15)。

三类手段并非等价替代，而是作用在不同瓶颈上。量化直接降低权重体积与带宽需求，是解码吞吐最直接的杠杆，但受限于硬件支持的数据类型与激活异常值；剪枝在通用 GPU 上收益不稳定，在支持结构化稀疏或通道裁剪的 NPU 上才容易变现；蒸馏不改变单个权重的表示，而是用更少参数逼近教师能力，通常与量化、剪枝叠加使用[cite:20](#cite-20)[cite:44](#cite-44)。工业界的实际流程也印证了这种叠加：Gemma 3 先以蒸馏预训练 1B–27B 模型，再对每个模型做约 5000 步 QAT 以导出 per-channel int4、per-block int4 与 switched fp8 格式[cite:45](#cite-45)[cite:85](#cite-85)；Minitron 流程先做深度或宽度剪枝，再用教师蒸馏恢复精度，得到 4B 与 8B 的压缩模型[cite:20](#cite-20)。

“精度—延迟—内存—功耗”四方权衡因此不存在单一最优点。同一模型在高端手机 NPU 上以 W4A16 运行可能质量最优，在低端 IoT NPU 上则必须退到 W8A8 或更小结构；在插电的 AI PC 上可以接受 INT8 激活以换取更高吞吐，在电池供电的手机上则要优先降低峰值功耗[cite:67](#cite-67)[cite:94](#cite-94)。端侧部署的工程决策，本质上是在给定硬件能力集合中选择压缩组合与执行路径。

### 1.4 与相邻研究领域的边界

端侧大模型压缩与云端量化推理共享算法基础，但评价函数不同：云端以吞吐与单位成本为主，端侧更关注单用户延迟、峰值内存与功耗[cite:36](#cite-36)。与 TinyML 相比，端侧大模型的参数规模高出三到四个数量级，量化误差在生成任务上会被自回归放大，因此需要更细粒度的离群值处理与训练补偿[cite:24](#cite-24)[cite:6](#cite-6)[cite:7](#cite-7)。与体系结构研究相比，该领域既依赖芯片提供的整型矩阵能力与共享内存，也反向影响芯片规格：2026 年新一代移动平台把 INT4/INT2、混合注意力、共享内存扩容与 MoE 支持作为核心卖点，说明模型压缩与硬件演进已经形成双向塑造关系[cite:72](#cite-72)[cite:77](#cite-77)[cite:75](#cite-75)。

## 二、前史：移动端 CNN 压缩、TinyML 与早期量化、蒸馏、NAS

### 2.1 2015–2018：剪枝、定点化与整数算术推理

端侧模型压缩的方法源头在卷积网络时代。2015 年的 Deep Compression 把剪枝、权重量化聚类与霍夫曼编码串成一条流水线，在 ImageNet 级别网络上把模型体积压缩数十倍而不显著损失精度，确立了“去除冗余连接—减少表示位宽—熵编码”三段式思路[cite:1](#cite-1)。这一时期的压缩目标是存储与带宽而非生成质量，评测以分类精度与模型大小为主，与后来大语言模型关注的自回归误差累积不同。

2017 年底提交、2018 年正式发表的整数算术量化工作为 NPU 友好推理奠定了数学形式。该工作提出在训练时模拟量化，使推理阶段仅用 8 位整数矩阵乘与 32 位整数累加即可完成前向计算，并给出零点（zero-point）与缩放因子的仿射映射，使 8 位模型可以直接映射到当时新兴的移动端 DSP 与专用加速器[cite:2](#cite-2)。这套“训练时伪量化、部署时整数算术”的范式至今仍是高通、联发科、Arm 等平台 QAT 流程的基础，2025 年 Gemma 3、2026 年 Gemma 4 的 QAT 工作都直接引用该工作作为方法源头[cite:45](#cite-45)[cite:86](#cite-86)。2021 年的量化综述与白皮书进一步把量化划分为均匀/非均匀、对称/非对称、逐张量/逐通道，以及 PTQ/QAT 的分类体系，并系统讨论了量化粒度与硬件效率的权衡[cite:3](#cite-3)。

### 2.2 2018–2020：硬件感知 NAS 与 Once-for-All

当压缩从“压缩单个网络”扩展到“搜索适合硬件的小网络”时，硬件感知神经架构搜索（hardware-aware NAS）成为移动端模型设计的主流。2018 年的 MnasNet 把真实手机上的推理延迟直接纳入搜索目标，而不是使用 FLOPs 作为代理，并提出分解式分层搜索空间以兼顾网络多样性与搜索成本[cite:22](#cite-22)。这一转变意义深远：延迟由内存访问、算子支持与并行度共同决定，用 FLOPs 近似的“小模型”在 NPU 上未必快，这一结论在 2026 年关于 NPU 解码瓶颈的研究中再次被验证[cite:38](#cite-38)。

2019 年的 Once-for-All 提出训练一个支持多宽度、多深度、多分辨率的超网，再在不重新训练的情况下为不同硬件配置生成特化子网络；其训练与搜索思路后来演化为“弹性模型”与嵌套结构，2025 年 Gemma 3n 的 MatFormer 设计即把这一思想推广到 Transformer 全部组件[cite:23](#cite-23)[cite:84](#cite-84)。同一时期移动端 CNN 的设计经验——深度可分离卷积、倒残差结构、通道注意力——为后来端侧 Transformer 的算子选择提供了对照。

### 2.3 2019–2021：蒸馏与小模型预训练

蒸馏路线在自然语言处理上早于大语言模型兴起。2019 年的 DistilBERT 用教师模型的软标签训练参数量约为 BERT 六成的学生模型，保留约九成以上的语言理解能力，同时显著降低推理延迟，证明了“小模型 + 教师监督”可以替代部分参数规模[cite:25](#cite-25)。这一阶段的学生模型主要面向分类、问答等判别任务，蒸馏损失以 logits 的交叉熵或 KL 散度为主；到 2023 年之后的生成式阶段，蒸馏被用于十亿级模型的预训练与后训练，目标扩展到长文本生成与指令遵循[cite:21](#cite-21)[cite:44](#cite-44)[cite:45](#cite-45)。

与此同时，参数高效微调开始与压缩交叉。2021 年的 LoRA 提出冻结基座权重、仅训练低秩分解矩阵，使下游适配的存储量下降数个数量级，并可在推理时把低秩增量合并回主干[cite:15](#cite-15)。低秩思想后来分化出两条端侧相关路径：一是把低秩适配作为端侧个性化与任务切换的载体，例如 Apple 端侧模型以小型适配器扩展任务能力、Android 侧提供 LoRA 微调接口[cite:56](#cite-56)[cite:76](#cite-76)；二是把低秩结构用于压缩与训练补偿，例如 QLoRA 在 4-bit 冻结基座上训练低秩适配器，使单卡微调大模型成为可能[cite:8](#cite-8)。

### 2.4 2020–2022：TinyML 与微控制器上的深度学习

微控制器（MCU）侧的研究把压缩推向极限。2020 年的 MCUNet 联合设计 TinyNAS 架构搜索与 TinyEngine 轻量推理引擎，在内存只有数百 KB、主频数十 MHz 的商用 MCU 上实现 ImageNet 级图像分类，其核心约束是 SRAM 与 Flash 容量，而非带宽或算力峰值[cite:24](#cite-24)。同一研究线推动了“系统—算法协同设计”的方法论：模型结构、量化方案、算子实现与内存规划必须一起优化，这一方法论在端侧大模型时代以“模型—编译器—NPU 协同”的形式重现[cite:36](#cite-36)[cite:42](#cite-42)。

MLPerf Tiny 基准的建立使这一细分领域有了统一评测口径，其任务包括关键词识别、视觉唤醒词、图像分类与异常检测，强调延迟、能耗与模型精度三者同时报告；到 2026 年，该基准已迭代到 v1.4，参与方从 MCU 厂商扩展到专用低功耗 NPU 厂商[cite:104](#cite-104)。TinyML 积累的“以能耗而非算力为中心”的评价习惯，对 2025–2026 年手机与 PC 的每瓦 token 指标产生了直接影响。

### 2.5 从 CNN 时代到 Transformer 时代的断层

2020 年之后，端侧部署面临的模型从百万参数的卷积网络跃迁到十亿参数的 Transformer，前史方法并不都能直接迁移。量化方面，卷积网络激活分布相对平滑，8 位整数量化通常足够；大语言模型的激活存在幅度极大的离群通道，逐张量 8 位量化会导致显著精度下降，迫使 2022–2023 年出现 LLM.int8()、SmoothQuant、AWQ 等通道级或分组级方法[cite:4](#cite-4)[cite:6](#cite-6)[cite:7](#cite-7)。剪枝方面，卷积网络的通道剪枝可以直接转化为结构化稀疏，而 Transformer 的注意力头与 MLP 中间维度剪枝需要处理残差连接与头间依赖，出现 LLM-Pruner、Sheared LLaMA 等结构化方案[cite:18](#cite-18)[cite:19](#cite-19)。NAS 方面，端侧大模型更常使用“弹性结构 + 蒸馏”而不是从零搜索，因为预训练成本高昂，Gemma 3n 的 MatFormer 与嵌入按层拆分设计都是在已训练主干上做弹性化[cite:84](#cite-84)。

| 阶段 | 时间 | 核心问题 | 代表工作与节点 |
|---|---|---|---|
| 压缩与定点化起步 | 2015–2017 | 如何把 CNN 装入移动设备 | Deep Compression、移动端 CNN 结构 [cite:1](#cite-1) |
| 整数算术量化 | 2017–2019 | 如何只用整数运算推理 | 整数算术量化与伪量化训练 [cite:2](#cite-2) |
| 硬件感知 NAS | 2018–2020 | 如何按真实延迟而非 FLOPs 设计模型 | MnasNet、Once-for-All [cite:22](#cite-22)[cite:23](#cite-23) |
| 蒸馏与小模型 | 2019–2021 | 小模型能否逼近大模型能力 | DistilBERT、LoRA [cite:25](#cite-25)[cite:15](#cite-15) |
| TinyML | 2020–2022 | 微控制器内存与能耗约束下的推理 | MCUNet、MLPerf Tiny [cite:24](#cite-24)[cite:104](#cite-104) |
| 走向 Transformer | 2021–2023 | 十亿级模型如何压缩与部署 | 量化综述、LLM.int8()、GPTQ、AWQ [cite:3](#cite-3)[cite:4](#cite-4)[cite:5](#cite-5)[cite:7](#cite-7) |

这张阶段表显示，端侧压缩的每一次范式更替都由“模型规模跃迁 + 硬件形态变化”共同驱动：CNN 时代的关键词是存储与 SRAM，TinyML 时代是能耗与微控制器，Transformer 时代则变为权重带宽、KV cache 与 NPU 整数矩阵单元。理解这条前史，有助于判断后续方法为何在精度、粒度与硬件映射上呈现当前形态。

## 三、量化与压缩方法谱系

### 3.1 量化基础：仿射映射、粒度与硬件位宽

均匀仿射量化把浮点张量 \(w\) 映射为 \(b\) 位整数 \(q\)，再在推理时恢复近似值 \(\hat{w}\)：

\[
q = \mathrm{clip}\left(\left\lfloor \frac{w}{s} \right\rceil + z,\ 0,\ 2^b - 1\right), \qquad \hat{w} = s \cdot (q - z)
\]

其中 \(s\) 为缩放因子，\(z\) 为零点，\(\lfloor \cdot \rceil\) 表示取整；对称量化令 \(z=0\) 且整数范围取带符号区间，非对称量化用零点吸收分布的偏移[cite:3](#cite-3)[cite:2](#cite-2)。粒度决定每个 \(s\)（与 \(z\)）覆盖的元素范围：逐张量最快但误差最大，逐通道按输出通道共享参数，逐组则把每行切成固定大小的组。粒度越细，精度通常越好，但硬件需要支持“分组缩放后再归约”，而多数手机 NPU 并不原生支持该操作，这是算法与硬件之间最尖锐的冲突之一[cite:32](#cite-32)[cite:39](#cite-39)。

按权重与激活分别定精度，可得到端侧常见的格式族：W8A8 表示 8 位权重、8 位激活，最契合整数矩阵单元；W4A16 表示 4 位权重、16 位激活，精度损失小且直接减半权重带宽，成为手机 NPU 上 3B–8B 模型最普遍的部署格式[cite:65](#cite-65)[cite:66](#cite-66)；W4A8 进一步压缩激活带宽，服务于高并发或长提示场景[cite:12](#cite-12)；W4A4 与 W2/W3 等更低比特格式则依赖更强的训练补偿或硬件原生数据类型[cite:13](#cite-13)[cite:39](#cite-39)[cite:11](#cite-11)。KV cache 可以单独量化，2-bit 或 4-bit 缓存可在长上下文下显著减少 \(M_{KV}\)[cite:14](#cite-14)[cite:45](#cite-45)。

### 3.2 训练后量化：从 8 位激活到 4 位权重与低比特 KV

训练后量化（PTQ）只需少量校准数据甚至无需反向传播，是端侧模型适配不同芯片的第一选择。2022 年的 LLM.int8() 发现大语言模型激活中存在幅度可达其他通道数十倍的离群特征，提出用混合精度分解把离群通道保留为 16 位、其余用 8 位矩阵乘，首次在十亿级模型上实现几乎无损的 8 位推理[cite:4](#cite-4)。这一发现直接催生了两条路线：一条是把离群值“平移到权重侧”的 SmoothQuant，通过逐通道缩放把激活与权重的量化难度均衡化，使 W8A8 在十亿级模型上可用[cite:6](#cite-6)；另一条是保留高精度激活、只压权重的 W4A16 路线。

2022–2023 年的 GPTQ 与 AWQ 代表权重 4-bit 化的两种思路。GPTQ 基于二阶近似逐层求解权重量化误差补偿，可在数小时内把 175B 参数模型压到 3–4 位并保持可接受困惑度[cite:5](#cite-5)；AWQ 观察到权重中仅约 1% 的显著通道对精度至关重要，通过按激活幅度缩放显著通道来保护它们，在保持 W4A16 精度的同时更易映射到硬件[cite:7](#cite-7)。2024 年的 QServe 把 W4A8KV4 与计算核、KV cache 管理协同设计，说明“量化格式 + 系统实现”联合优化才能把理论比特收益转化为吞吐[cite:12](#cite-12)；Atom 则探索 W4A4 低比特推理在服务端的可行性，为端侧极低比特提供参考[cite:13](#cite-13)。

社区生态中的 llama.cpp 走的是另一条工程化路线：它定义 GGUF 容器与一系列 K-quants 格式，用 256 个权重的“超块”加子块二级缩放降低参数开销。例如 Q4_K_M 有效位宽约为 4.5 bit/权重，Q3_K_S 约为 3.44 bit/权重，部分敏感张量提升到 Q6_K 以换取质量[cite:43](#cite-43)[cite:58](#cite-58)。2026 年的统一评估工作对 Llama-3.1-8B-Instruct 的多种 llama.cpp 量化做了系统对比，为“选哪个量化档位”提供了可复现参考[cite:43](#cite-43)。在 KV 侧，KIVI 提出无需训练的逐通道非对称 2-bit 缓存量化，把 KV 内存降到 2-bit 量级同时保持长上下文精度[cite:14](#cite-14)；Gemma 3 报告则直接给出 32k 上下文下 bf16、int4、per-block int4 与 switched fp8 四种格式的权重与 KV 内存占用[cite:45](#cite-45)。

### 3.3 量化感知训练：端侧正式发布格式的必经之路

量化感知训练（QAT）在训练或微调阶段模拟量化噪声，让模型参数适应低比特表示。前文提到的整数算术量化工作给出了伪量化节点与直通估计器的基本做法[cite:2](#cite-2)；2023 年的 LLM-QAT 进一步提出无数据蒸馏式 QAT，用原始模型自身的生成结果作为监督，在 4-bit 权重与 4-bit KV 下恢复大部分精度[cite:9](#cite-9)；2024 年的 EfficientQAT 通过分块训练与初始化策略降低 QAT 显存与时间成本，使 2-bit 量化在数十亿参数模型上变得可行[cite:10](#cite-10)。

端侧厂商把 QAT 视为正式交付流程的一部分。高通在 2022 年即公开其 AIMET 工具中的 QAT 功能，支持在量化噪声下微调并同步更新量化编码参数[cite:74](#cite-74)；到 2025 年，ExecuTorch 的高通后端文档直接提供 `prepare_qat_pt2e` 与 `QnnQuantizer` 的 QAT 路径，与 PTQ 共用同一导出管线[cite:64](#cite-64)。2025 年 Google 为 Gemma 3 发布 QAT 检查点，使 27B 模型可在消费级显卡上本地运行[cite:85](#cite-85)；Gemma 3 报告说明每个模型通常只需约 5000 步微调即可得到 per-channel int4、per-block int4 与 switched fp8 三种格式，并以非量化检查点的概率分布作为目标[cite:45](#cite-45)。2026 年 Gemma 4 的 QAT 版本进一步覆盖 Q4_0 与一种面向移动端的新格式，使 E2B 文本模型（不含逐层嵌入）内存占用降到 1 GB 以下[cite:86](#cite-86)。Apple 2025 端侧约 3B 模型采用 2-bit 量化感知训练，并把 KV cache 共享与量化一起纳入架构建模[cite:56](#cite-56)。面向移动端的 TorchAO QAT 工作流则展示了“TorchTune 微调—ExecuTorch 下发—XNNPACK 后端”的完整链路，目标设备包括手机与智能眼镜[cite:37](#cite-37)。

QAT 在端侧普及的原因并不只是精度：它让模型在训练阶段就对齐目标推理引擎的位宽、粒度与算子集合，避免 PTQ 之后再做逐层敏感度分析、混合精度回退与手工调参，这对需要同时面向数十款机型的手机厂商尤为关键[cite:74](#cite-74)[cite:64](#cite-64)。

### 3.4 剪枝与稀疏：非结构化、半结构化与结构化

剪枝的目标可写为在稀疏度约束下最小化输出偏差：

\[
\min_{M \in \{0,1\}^{d}} \ \left\| W X - (M \odot W) X \right\|_2^2 \quad \mathrm{s.t.}\ \ \frac{1}{d}\sum_{i} M_i \ge 1 - \rho
\]

其中 \(W\) 为权重矩阵，\(X\) 为校准输入，\(M\) 为保留掩码，\(\rho\) 为目标稀疏率，\(\odot\) 为逐元素乘。SparseGPT 利用 Hessian 近似一次性求解该问题，可在 175B 模型上实现约 50%–60% 的非结构化稀疏而困惑度几乎不变[cite:16](#cite-16)；Wanda 用权重幅度与输入激活范数的乘积作为重要性度量，无需二阶信息与再训练即可达到与 SparseGPT 接近的效果[cite:17](#cite-17)。这两项工作证明十亿级模型存在显著冗余，但非结构化稀疏需要稀疏矩阵单元或专用内核才能转化为端侧延迟收益，通用手机 NPU 并不支持随机稀疏，因此其端侧影响更多体现在“为结构化剪枝提供重要性依据”上[cite:16](#cite-16)[cite:17](#cite-17)。

结构化剪枝直接减少参数与计算，更契合 NPU。LLM-Pruner 依据梯度与激活信息评估通道与注意力头的重要性，在少量数据上微调即可得到结构化稀疏模型[cite:18](#cite-18)；Sheared LLaMA 把剪枝目标写成在多个目标尺寸下最小化蒸馏损失，通过动态批加载训练一族小模型[cite:19](#cite-19)；Minitron 把深度剪枝（直接删层）与联合隐藏维/注意力/MLP 宽度剪枝结合，再用教师蒸馏恢复精度，从 Llama 3.1 8B 与 Mistral NeMo 12B 分别得到 4B 与 8B 模型，并强调在无原始训练数据条件下仍可完成压缩[cite:20](#cite-20)。这类“剪枝 + 蒸馏”流水线已成为工业界产出端侧尺寸模型的标准工序，其产物往往再经过 QAT 进入 NPU 部署阶段[cite:20](#cite-20)[cite:45](#cite-45)。

### 3.5 蒸馏：从概率对齐到分布匹配

生成式阶段的蒸馏既用于预训练，也用于后训练与压缩恢复。MiniLLM 指出传统正向 KL 蒸馏在生成任务上会高估教师分布的低概率区域，提出反向 KL 目标与策略梯度优化，使小模型更集中于教师的高概率模式[cite:21](#cite-21)。Gemma 2 的 2B 与 9B 模型直接以更大模型的 logits 作为预训练目标，而不是仅做下一词预测，使其在同尺寸中取得领先表现[cite:44](#cite-44)；Gemma 3 延续并加强蒸馏，每个 token 从教师分布中采样 256 个 logits，学生以交叉熵拟合该分布[cite:45](#cite-45)；Gemma 4 技术报告进一步扩充了稠密与 MoE 的尺寸族，蒸馏仍是小尺寸版本的核心训练手段[cite:46](#cite-46)。Apple 的端侧约 3B 模型同样以服务器模型为教师，通过 distillation 与强化学习获得超出同尺寸基线的质量[cite:56](#cite-56)[cite:81](#cite-81)。蒸馏与量化的边界在端侧趋于模糊：QAT 用非量化模型概率作为目标，本质上也是一种自蒸馏[cite:45](#cite-45)[cite:9](#cite-9)。

### 3.6 低秩、适配器与弹性结构

低秩方法在端侧承担两类角色。其一是以 LoRA、QLoRA 为代表的参数高效微调：QLoRA 用 4-bit 量化冻结基座并训练低秩适配器，大幅降低微调显存，使个人设备或单卡微调成为可能[cite:8](#cite-8)[cite:15](#cite-15)；在端侧运行时，Apple 的 Foundation Models framework 允许用 LoRA 适配器对端侧模型做任务定制，Android 与联发科平台也提供端侧 LoRA 训练或适配能力[cite:83](#cite-83)[cite:76](#cite-76)。其二是以 MobileLLM、弹性结构为代表的“为端侧设计的小模型”：MobileLLM 系统研究了亚十亿参数模型的深度、宽度、嵌入共享与分组查询注意力配置，指出在极小参数预算下“深而窄”优于“宽而浅”[cite:57](#cite-57)；Gemma 3n 的 MatFormer 把嵌套结构扩展到全部 Transformer 组件，配合逐层嵌入与激活参数概念，使单一模型可按设备内存弹性选择子模型[cite:84](#cite-84)。

| 方法族 | 代表工作 | 压缩对象 | 精度恢复手段 | 端侧适配要点 |
|---|---|---|---|---|
| 通道缩放 PTQ | LLM.int8()、SmoothQuant | 激活与权重 8 位 | 离群通道 16 位或缩放均衡 | 需硬件支持逐通道向量运算 [cite:4](#cite-4)[cite:6](#cite-6) |
| 误差补偿权重量化 | GPTQ、AWQ | 权重 3–4 位 | 二阶补偿或显著通道保护 | W4A16 最适合 NPU 带宽约束 [cite:5](#cite-5)[cite:7](#cite-7) |
| 低位宽系统协同 | QServe、Atom、KIVI | 权重/激活/KV 4–2 位 | 核融合与特定格式 | 需算子与内存系统共同设计 [cite:12](#cite-12)[cite:13](#cite-13)[cite:14](#cite-14) |
| QAT | LLM-QAT、EfficientQAT、Gemma QAT | 权重 4–2 位、KV 4 位 | 训练时模拟量化噪声 | 直接对齐引擎位宽与粒度 [cite:9](#cite-9)[cite:10](#cite-10)[cite:85](#cite-85)[cite:86](#cite-86) |
| 稀疏与剪枝 | SparseGPT、Wanda、LLM-Pruner、Sheared LLaMA、Minitron | 权重、通道、层 | 一次性重建或蒸馏微调 | 结构化剪枝才便于 NPU 利用 [cite:16](#cite-16)[cite:17](#cite-17)[cite:18](#cite-18)[cite:19](#cite-19)[cite:20](#cite-20) |
| 蒸馏 | MiniLLM、Gemma 2/3/4、Apple 模型 | 参数规模 | 反向 KL、logits 采样蒸馏 | 常与剪枝、量化叠加 [cite:21](#cite-21)[cite:44](#cite-44)[cite:45](#cite-45)[cite:46](#cite-46)[cite:56](#cite-56) |
| 低秩与弹性 | LoRA、QLoRA、MobileLLM、MatFormer | 适配增量或子网 | 低秩更新、嵌套训练 | 适配器切换与弹性推理 [cite:15](#cite-15)[cite:8](#cite-8)[cite:57](#cite-57)[cite:84](#cite-84) |

总体来看，端侧压缩的方法谱系在 2023–2026 年经历了从“单一算法”到“算法组合 + 硬件对齐”的收敛：PTQ 负责低成本探索，QAT 负责正式交付，剪枝与蒸馏负责确定尺寸，低秩与弹性结构负责在有限内存中提供可选容量。真正决定部署成败的，是这些组合能否与目标 NPU 的数据类型、算子集合和内存层级对齐。

## 四、推理引擎与 NPU 工具链

### 4.1 社区与通用推理栈

端侧推理工具链分为两层：通用推理框架负责模型导出、量化、图优化与运行时抽象，芯片厂商 SDK 负责把图编译到具体 NPU 并暴露设备能力。通用层的代表是 llama.cpp、MLC-LLM、ExecuTorch 与 ONNX Runtime GenAI。

llama.cpp 以 C/C++ 实现、零依赖和丰富的量化格式著称，其底层 ggml 库支持 CPU、Metal、Vulkan、CUDA 以及高通 Hexagon NPU 等后端；2026 年的仓库已经提供统一的 `llama` 命令行工具、从 Hugging Face 直接拉取 GGUF 模型以及 OpenAI 兼容服务，示例中包括 Qwen3.5-0.8B 的 GGUF 版本[cite:58](#cite-58)。llama.cpp 定义了 GGUF 容器与 K-quants 系列，使“下载即运行”的本地推理成为可能，其量化档位选择直接影响端侧内存占用与解码速度[cite:43](#cite-43)。它的局限在于对 NPU 的利用以算子卸载为主，难以像厂商 SDK 那样调度整图。

MLC-LLM 走编译路线，基于 Apache TVM 与机器学习编译技术把模型编译为目标平台的原生可执行库，支持 Vulkan、Metal、OpenCL、WebGPU 与 WASM 等后端，覆盖 iOS、Android、macOS、Windows、Linux 与浏览器；其 MLCEngine 提供统一的高性能运行时与 OpenAI 兼容接口[cite:61](#cite-61)。MLC-LLM 强调动态形状与可定制编译，适合探索新模型与新硬件的组合，但在手机 NPU 上通常仍需借助厂商后端或 GPU 路径。

ExecuTorch 是 Meta 主导的 PyTorch 原生端侧推理方案，2025 年发布 1.0 版本，覆盖移动、嵌入式、桌面与 AI PC，支持 iOS、Android、嵌入式设备与笔记本，目标是不转换格式、不重写模型即可把 PyTorch 模型量化并部署到边缘设备[cite:59](#cite-59)[cite:63](#cite-63)。ExecuTorch 通过 delegate 机制接入后端：Arm 侧与 XNNPACK、KleidiAI 结合运行低比特矩阵乘[cite:101](#cite-101)，高通侧提供 QNN 后端与 `QnnQuantizer`，支持 PTQ 与 QAT 两种 prepare 路径，并在导出时完成量化参数与高通图格式的映射[cite:64](#cite-64)。Llama 3.2 发布时即把 ExecuTorch 作为端侧分发路径之一，与高通、联发科硬件首日适配同时公布[cite:48](#cite-48)。

ONNX Runtime GenAI 是微软的生成式推理扩展，提供预处理、分词、KV cache 管理、logits 处理、采样与工具调用语法约束等完整生成循环，官方定位为驱动 Foundry Local、Windows ML 与 Visual Studio Code AI Toolkit 的推理层[cite:60](#cite-60)。在移动端，ONNX Runtime 文档给出把 Phi-3.5-mini 与 Llama 3.2 3B 量化后部署到骁龙 NPU 的路径，需要生成特定尺寸与格式的模型资产[cite:91](#cite-91)[cite:59](#cite-59)。

### 4.2 芯片厂商工具链

高通以 QNN（Qualcomm Neural Network）与 QAIRT 为核心，配套 AI Hub 模型库、AIMET 量化工具与 Genie 运行时。AI Hub 上的模型卡直接给出目标设备、量化格式与实测速度，例如 Llama 3.2 3B 在骁龙 8 Elite Gen 5 for Galaxy 上采用“w4 权重 + 少量 w8 层 + fp16 激活 / w4a16 + 少量 w8a16”的配置，配合 QAIRT 2.51.0 与 GenieX 运行时给出 prefill 1673 tokens/s、decode 24.8 tokens/s[cite:65](#cite-65)；Llama 3.1 8B 的对应数据为 prefill 1126 tokens/s、decode 19.4 tokens/s[cite:66](#cite-66)；同一模型另有自投机解码（SSD）变体，宣称在保证输出一致的前提下提升端上速度[cite:67](#cite-67)。AIMET 提供 QAT、范围学习与逐通道量化等能力，是高通平台把 8 位与更低比特模型落到 Hexagon 的官方入口[cite:74](#cite-74)。高通在 2026 年还推出面向移动 CPU 的 Matrix Extension（QMX）加速 Llama 系列，显示“NPU + CPU 矩阵扩展 + GPU”的异构组合正成为常态[cite:73](#cite-73)。

联发科以 NeuroPilot SDK 与 Dimensity Generative AI Toolkit 为核心。天玑 9400 搭载 NPU 890，宣称率先支持端侧 LoRA 训练、端侧 DiT 视频生成与智能体化引擎[cite:76](#cite-76)；天玑 9500 的 NPU 990 算力翻倍并支持 BitNet 1.58-bit 大模型处理[cite:75](#cite-75)；2026 年的天玑 9600 Pro 采用 NPU 1090 加超能效 NPU 的双 NPU 架构，宣称支持 30B 级 MoE 端侧运行并强化 Hybrid Attention 与大模型压缩技术[cite:77](#cite-77)。联发科博客说明 Phi-4-mini 系列已针对其 NPU 优化，可通过 Dimensity GenAI Toolkit 2.0 几步完成转换与量化[cite:78](#cite-78)。

Apple 以 Core ML 与 Apple Neural Engine（ANE）为核心，并通过 Metal、MLX 支持 GPU 路径。Core ML 负责把模型编译到 ANE、GPU 或 CPU，开发者也可以通过 Foundation Models framework 直接调用系统端侧模型与 LoRA 适配器[cite:83](#cite-83)。ANE 的封闭性长期被视为端侧部署的障碍：2026 年的 Orion 工作绕过 Core ML，通过私有接口直接编程 ANE，并整理了 20 条关于 MIL 程序、内存布局、编译限制与数值行为的硬件约束，指出权重量化在编译期被烘焙进程序导致权值更新需要重新编译[cite:42](#cite-42)。Apple 自身则利用编译期权重量化与 2-bit QAT 把约 3B 模型放入 ANE 执行，并通过 KV cache 共享降低内存[cite:56](#cite-56)[cite:80](#cite-80)。

Google 的工具链围绕 LiteRT（原 TensorFlow Lite）与 MediaPipe 展开。LiteRT 在 2024 年由 TensorFlow Lite 更名而来，2026 年 12 月的官方博客回顾了升级收益：更快的 GPU 推理、对专用 NPU 的访问，以及通过 LiteRT-LM 在 iOS、Android、Web、桌面与 IoT 上运行开放权重 LLM 与多模态模型，Android 上 Gemma 4 可通过系统服务 AICore 运行[cite:88](#cite-88)。LiteRT-LM 被定位为 LiteRT 之上用于运行 LLM 的生产级编排层，强调跨平台与硬件加速[cite:89](#cite-89)。MediaPipe LLM Inference API 提供设备端文本生成、信息检索与文档摘要接口，并已内置多种模型支持[cite:90](#cite-90)。在 Android 生态中，Gemini Nano 由 AICore 系统服务统一管理并加速端侧生成任务，2025 年 Pixel 10 与 Tensor G5 首次运行新版 Gemini Nano[cite:87](#cite-87)[cite:88](#cite-88)。

中国厂商方面，华为以昇腾硬件搭配 CANN 与 MindIE 推理套件，MindIE 包含 LLM、SD 与 Motor 组件，提供 Continuous Batching、PagedAttention、FlashDecoding、Multi-LoRA 与 Prefix Cache 等推理优化能力[cite:99](#cite-99)；其边缘与嵌入式 NPU、Atlas 加速模块常被用于机器人、工业网关等场景。瑞芯微以 RKNN-Toolkit2 与 RKLLM 为核心：RK3588 集成三核 NPU、INT4/INT8/INT16/FP16/BF16/TF32 多精度支持，算力 6 TOPS[cite:98](#cite-98)；RKLLM 支持 RK3588、RK3576、RK3562 等系列，已适配 Qwen2.5/Qwen3/Qwen3.5、Llama、Phi、Gemma 2/3/3n/4、MiniCPM、SmolLM3、LFM2.5 等模型族，示例中包含 Qwen3.5-0.8B、Gemma 4 E2B 的 W8A8 与 FP16 部署[cite:62](#cite-62)。Arm 则以 Ethos-U 系列低功耗 NPU 与 KleidiAI 微内核库支撑端侧：Ethos-U85 最高 4 TOPS、能效较前代提升 20%、原生支持 Transformer 网络[cite:100](#cite-100)；KleidiAI 提供面向 i8mm、DotProd、SME2 等指令的 4-bit/8-bit 打包矩阵乘微内核，被 ExecuTorch 与 XNNPACK 等在移动 CPU 上调用[cite:101](#cite-101)。

### 4.3 工具链工作流与关键技术环节

综合各家文档，端侧部署的典型工作流包含五个环节：一是模型获取与图导出，把 PyTorch、TensorFlow 或 ONNX 模型转换为目标框架的中间表示；二是压缩与量化，按引擎支持选择 PTQ 或 QAT，确定权重、激活与 KV 的位宽和粒度；三是图编译与算子映射，把算子拆分为 NPU 支持子图与回退到 CPU/GPU 的子图，并处理静态 shape、内存复用与图缓存；四是运行时编排，管理权重加载、KV cache、投机解码、采样与工具调用；五是设备侧调优，包括线程绑核、频率设定、功耗模式与剖面分析[cite:64](#cite-64)[cite:60](#cite-60)[cite:62](#cite-62)[cite:101](#cite-101)。

其中“算子映射与回退”是端侧独有的难点。llm.npu 的研究显示，手机 NPU 缺少动态 shape 支持与分组 MatMul 支持，且浮点算子无法完全消除，导致直接卸载整图并不能带来收益，必须把提示切块、把异常值通道留在 CPU/GPU、并按硬件亲和度乱序调度 Transformer 块[cite:32](#cite-32)。MixFold 在骁龙 8 Elite Gen 5 上的经验进一步说明，子 4-bit 权重只有映射到矩阵单元原生支持的整型数据类型并按输出通道分组，才能把比特减少转化为解码加速[cite:39](#cite-39)。TileFuse 在 AMD XDNA2 NPU 上则选择让硬件适配算法：它把 AWQ 风格的 W4A16 与 W8A16 直接落到 XDNA2，而不要求模型改写成 NPU 专有量化方案，通过权重布局、元数据放置与混合精度微内核协同设计实现[cite:40](#cite-40)。这两种方向——模型适配硬件与硬件/编译器适配模型——构成当前工具链演进的两条主线[cite:39](#cite-39)[cite:40](#cite-40)。

### 4.4 碎片化与生态格局

端侧工具链的碎片化体现在三个层面。其一是模型格式碎片化：GGUF、ExecuTorch 的 `.pte`、ONNX、LiteRT 的 `.tflite`、各厂商私有图格式并存，同一模型往往需要为不同平台分别导出与量化[cite:58](#cite-58)[cite:59](#cite-59)[cite:88](#cite-88)[cite:62](#cite-62)。其二是量化方案碎片化：学术方法以分组量化为默认，而手机 NPU 长期偏好逐张量与逐通道，导致“论文有效、端上无效”的落差[cite:32](#cite-32)[cite:39](#cite-39)。其三是工具链所有权碎片化：芯片厂商 SDK 掌握最深的设备优化，但跨平台可移植性弱；通用框架可移植性强，但往往只能使用 NPU 的部分能力或依赖 GPU/CPU 路径[cite:36](#cite-36)[cite:61](#cite-61)。

2025–2026 年出现收敛迹象：ExecuTorch 通过厂商 delegate 统一导出入口，LiteRT 通过 AICore 与 LiteRT-LM 统一 Android 侧运行时，ONNX Runtime GenAI 通过 Windows ML 统一 PC 侧执行提供程序，厂商则把自家 NPU 封装进这些通用框架的后端中[cite:63](#cite-63)[cite:88](#cite-88)[cite:60](#cite-60)[cite:64](#cite-64)。这种“通用前端 + 厂商后端”的分层，正在取代早期各自为政的封闭 SDK 模式。

| 框架与厂商 | 定位 | 支持精度与格式 | 主要后端 | 关键事实与来源 |
|---|---|---|---|---|
| llama.cpp | 社区 C/C++ 推理引擎 | GGUF/K-quants，2–8 bit 多种档位 | CPU、Metal、Vulkan、CUDA、Hexagon | 统一 CLI 与 GGUF 生态 [cite:58](#cite-58)[cite:43](#cite-43) |
| MLC-LLM | 基于 TVM 的编译式部署 | 多种量化，侧重 GPU 友好 | Vulkan、Metal、OpenCL、WebGPU | 覆盖 iOS/Android/Web/桌面 [cite:61](#cite-61) |
| ExecuTorch | PyTorch 原生端侧框架 | PTQ/QAT，依赖后端位宽 | XNNPACK、KleidiAI、QNN、Core ML 等 | 1.0 版发布于 2025 年 [cite:59](#cite-59)[cite:63](#cite-63)[cite:64](#cite-64) |
| ONNX Runtime GenAI | 生成式推理扩展 | ONNX QDQ、INT4/INT8 | CPU、DirectML、QNN、OpenVINO 等 | 驱动 Foundry Local 与 Windows ML [cite:60](#cite-60)[cite:91](#cite-91) |
| 高通 QNN/QAIRT/AI Hub/AIMET | 骁龙 NPU 全栈 | w4a16、w8a16、w4+w8 混合、FP16 | Hexagon NPU、Adreno GPU、Oryon CPU | Llama 3.2 3B 实测 24.8 tok/s 解码 [cite:65](#cite-65)[cite:66](#cite-66)[cite:74](#cite-74) |
| 联发科 NeuroPilot | 天玑 NPU 工具链 | 支持 BitNet 1.58-bit、INT4 等 | NPU 890/990/1090 等 | 支持 Phi-4-mini 转换量化 [cite:75](#cite-75)[cite:77](#cite-77)[cite:78](#cite-78) |
| Apple Core ML/ANE | 苹果设备端推理 | 2-bit QAT、FP16 等 | ANE、GPU、CPU | 编译期烘焙权重 [cite:56](#cite-56)[cite:42](#cite-42)[cite:83](#cite-83) |
| Google LiteRT/LiteRT-LM/MediaPipe | Android 与跨平台端侧 | 多种量化，后端相关 | CPU、GPU、NPU、AICore | 2026 年 LiteRT-LM 跨平台 [cite:88](#cite-88)[cite:89](#cite-89)[cite:90](#cite-90) |
| 华为 MindIE/CANN | 昇腾推理套件 | 取决于昇腾硬件 | 昇腾 NPU | Continuous Batching、PagedAttention [cite:99](#cite-99) |
| 瑞芯微 RKNN/RKLLM | 边缘 SoC 工具链 | W8A8、FP16、多精度 NPU | RK3588/RK3576 等 NPU | 6 TOPS 三核 NPU [cite:98](#cite-98)[cite:62](#cite-62) |
| Arm Ethos-U/KleidiAI | 低功耗 NPU 与 CPU 微内核 | INT8/INT4 打包矩阵乘 | Ethos-U85、Arm CPU | 4 TOPS 与 SME2/i8mm 支持 [cite:100](#cite-100)[cite:101](#cite-101) |

## 五、芯片平台与端侧模型

### 5.1 手机 SoC 与 NPU 的代际跃迁

智能手机是端侧大模型最早规模化落地的平台，其 NPU 能力在 2023–2026 年间完成了从“卷积加速器”到“生成式 AI 引擎”的转变。高通的公开材料显示，骁龙 8 Gen 3 专为端侧生成式 AI 设计，其平台可在 7B 参数 Llama 2 上达到最高 20 tokens/s[cite:68](#cite-68)[cite:70](#cite-70)。2024 年的骁龙 8 Elite 重构 Hexagon NPU，官方称 AI 性能较 8 Gen 3 提升 45%、能效提升 45%[cite:71](#cite-71)；高通 2025 年的移动 AI 页面进一步给出“最高 220 tokens/s”与“在掌心运行 gpt-oss 20B”等口径[cite:69](#cite-69)。到 2026 年，AI Hub 上骁龙 8 Elite Gen 5 for Galaxy 运行 Llama 3.2 3B 的实测为 prefill 1673 tokens/s、decode 24.8 tokens/s，运行 Llama 3.1 8B 为 prefill 1126 tokens/s、decode 19.4 tokens/s，格式为 w4a16 加少量 w8a16 层[cite:65](#cite-65)[cite:66](#cite-66)。这些数字与 220 tokens/s 的营销口径并不矛盾：后者通常对应更小模型、特定量化或峰值工况，前者是带上下文长度（4096）与固定运行时版本的模型卡实测，二者不能直接比较[cite:69](#cite-69)[cite:65](#cite-65)。

2026 年 9 月发布的第六代骁龙 8 超级至尊版把 NPU 重构方向指向智能体负载：CPU 峰值 5 GHz，引入面向 AI 负载的 Adreno Matrix Cores 与 Adreno Neural Fusion，Hexagon 新增 Element Accelerator，并将大容量共享内存扩容 50%，平台配备 LPDDR6 内存；同期高通与阶跃、无量火、江波龙合作，在端侧部署 StepEdge-Omni 30B-MoE 模型，打造具备全链路智能体能力的端侧助手[cite:72](#cite-72)。这表明手机厂商的竞争点已从“能否跑 7B”转向“能否在有限内存中跑 MoE 智能体”。

联发科的路线与高通类似但节奏不同。天玑 9400 集成第八代 NPU 890，主打端侧 LoRA 训练、端侧 DiT 与智能体化引擎[cite:76](#cite-76)；天玑 9500 的 NPU 990 宣称整数与浮点算力翻倍、率先支持 BitNet 1.58-bit 大模型处理、3B 参数 LLM 输出速度提升 100%、支持 128K 长文本，并把峰值性能下的功耗降低 56%[cite:75](#cite-75)；2026 年的天玑 9600 Pro 采用 NPU 1090 加超能效 NPU 的双 NPU 架构，INT4 算力翻倍，支持 Hybrid Attention 运算与新一代大模型压缩技术，并宣称支持最高 30B 的 MoE 模型端侧运行[cite:77](#cite-77)。联发科同时与微软合作把 Phi-4-mini 系列优化到其 NPU 平台，通过 Dimensity GenAI Toolkit 2.0 完成模型转换与量化[cite:78](#cite-78)。

Apple 的差异化在于自研芯片与操作系统级集成。M4 的神经网络引擎达到 38 TOPS，被 Apple 称为当时最快的 NPU[cite:79](#cite-79)；2025 年的 Apple 端侧基础模型约 3B 参数，针对 Apple silicon 做了 KV cache 共享与 2-bit 量化感知训练，并通过 Foundation Models framework 向开发者开放[cite:56](#cite-56)[cite:83](#cite-83)。Apple 在 MLX 与 M5 的实测表明，M5 的 GPU 神经加速器把 14B 稠密模型的 TTFT 压到 10 秒以内、30B MoE 压到 3 秒以内，但逐词生成仍受内存带宽约束[cite:80](#cite-80)。这提示端侧推理并非只有 NPU 一条路径：在统一内存架构上，GPU 往往承担带宽密集的解码阶段，而 ANE 承担能效敏感的常驻任务[cite:80](#cite-80)[cite:42](#cite-42)。

Google 的 Tensor G5 于 2025 年随 Pixel 10 发布，成为首个运行新版 Gemini Nano 的芯片，主打 Magic Cue、实时翻译与生成式图像编辑等端侧功能[cite:87](#cite-87)。与高通、联发科通过 TOPS 与模型卡展示能力不同，Google 更强调“模型—系统服务 AICore—应用接口”的垂直整合，Gemma 4 在 Android 上同样通过 AICore 作为系统服务运行[cite:88](#cite-88)[cite:87](#cite-87)。

### 5.2 PC、机器人与边缘平台

AI PC 侧的 NPU 规格在 2024–2025 年快速拉升。Intel Lunar Lake（Core Ultra 200V 系列）集成第六代神经计算引擎，NPU 算力为 48 TOPS[cite:92](#cite-92)；中国媒体指出，Intel 对外宣传的 120 TOPS 是 CPU、GPU、NPU 平台合并算力，单独 NPU 仅为 48 TOPS，这类口径差异容易造成误解[cite:109](#cite-109)。AMD 的 Ryzen AI 处理器 NPU 超过 50 TOPS，并强调混合执行路径：NPU 负责计算密集的 prefill，iGPU 凭借更高带宽负责解码；在 MLPerf Client v1.0 上，Ryzen AI Max+ 395 运行 Phi-3.5 达到 61 TPS，Ryzen AI 9 HX 375 超过 27 TPS，混合模式下 Phi-3.5 的首 token 延迟低于 0.7 秒[cite:94](#cite-94)。微软则通过 Windows AI Foundry 与 Windows ML 把 AMD、Intel、NVIDIA、高通的 CPU、GPU、NPU 统一到同一执行层，并在 Copilot+ PC 上把 Phi Silica 预装到 NPU[cite:95](#cite-95)[cite:96](#cite-96)。面向需要更完整模型访问的场景，Foundry Local 提供本地 SDK、模型目录与自动硬件加速，支持离线运行并强调数据不出设备[cite:97](#cite-97)。

机器人与车载边缘平台的代表是 NVIDIA Jetson。Jetson AGX Thor 开发者套件采用 Blackwell 架构 GPU、128 GB 内存，AI 算力最高 2070 FP4 TFLOPS，功耗范围 130 W，对比 AGX Orin 提升约 7.5 倍算力与 3.5 倍能效[cite:93](#cite-93)。其内存容量足以容纳 70B 级模型的多模态推理，但功耗与散热约束使量化与批处理策略仍不可省略。低成本边缘侧以瑞芯微 RK3588/RK3576 为代表，RK3588 的三核 NPU 提供 6 TOPS 算力并支持 INT4/INT8/INT16/FP16/BF16/TF32[cite:98](#cite-98)，RKLLM 工具链已在多款开发板上运行 Qwen3.5-0.8B、Gemma 4 E2B 等模型[cite:62](#cite-62)。超低功耗端由 Arm Ethos-U85 等 NPU 覆盖，最高 4 TOPS、原生支持 Transformer，适合可穿戴与常开感知[cite:100](#cite-100)。

面向大内存受限设备的体系结构探索也在进行。寒武纪的 Cambricon-LLM 提出 NPU 与 NAND 闪存芯粒混合架构，通过硬件分块与片内计算把 70B 模型搬到端侧，报告 70B 达到 3.44 tokens/s、7B 达到 36.34 tokens/s，比既有闪存卸载方案快 22–45 倍[cite:35](#cite-35)。这种“计算靠近存储”的思路与手机侧的 EdgeFlow 冷启动优化、MoE 专家卸载研究共同指向一个判断：端侧模型规模的上限不仅由算力决定，更由内存层级与带宽决定[cite:35](#cite-35)[cite:41](#cite-41)[cite:31](#cite-31)。

| 平台 | NPU/加速器规格 | 内存与定位 | 可运行模型规模与实测 | 来源 |
|---|---|---|---|---|
| 骁龙 8 Gen 3 | Hexagon NPU，面向生成式 AI 设计 | 手机旗舰，LPDDR5X 级 | Llama 2 7B 最高 20 tok/s | [cite:68](#cite-68)[cite:70](#cite-70) |
| 骁龙 8 Elite | AI 性能与能效较前代均 +45% | 手机旗舰 | 可运行 10B 级模型与多模态助手 | [cite:71](#cite-71) |
| 骁龙 8 Elite Gen 5 | Hexagon 架构升级，官方宣传最高 220 tok/s | 手机旗舰 | Llama 3.2 3B：prefill 1673、decode 24.8 tok/s；Llama 3.1 8B：1126 / 19.4 tok/s | [cite:69](#cite-69)[cite:65](#cite-65)[cite:66](#cite-66) |
| 第六代骁龙 8 超级至尊版 | Element Accelerator，共享内存 +50%，LPDDR6 | 2026 旗舰手机 | 端侧部署 StepEdge-Omni 30B-MoE | [cite:72](#cite-72) |
| 天玑 9400 | NPU 890 | 手机旗舰 | 端侧 LoRA 训练、DiT、智能体引擎 | [cite:76](#cite-76) |
| 天玑 9500 | NPU 990，算力翻倍，支持 BitNet 1.58-bit | 手机旗舰 | 3B LLM 输出快 100%，128K 长文本 | [cite:75](#cite-75) |
| 天玑 9600 Pro | NPU 1090 加超能效 NPU 2.0，INT4 翻倍 | 2026 旗舰手机 | 最高 30B MoE 端侧运行 | [cite:77](#cite-77) |
| Apple M4/M5 与 ANE | M4 ANE 38 TOPS；M5 GPU 神经加速器 | 统一内存，PC 与平板 | 端侧 ~3B 模型；M5 上 14B 稠密 TTFT <10 s、30B MoE <3 s | [cite:79](#cite-79)[cite:80](#cite-80)[cite:56](#cite-56) |
| Google Tensor G5 | 定制 TPU，首个运行新版 Gemini Nano | Pixel 10，手机 | Gemini Nano 端侧生成 | [cite:87](#cite-87) |
| Intel Lunar Lake | NPU 4，48 TOPS（平台合并标注 120 TOPS） | AI PC | 本地 LLM 推理，依赖 Windows ML | [cite:92](#cite-92)[cite:109](#cite-109) |
| AMD Ryzen AI | NPU >50 TOPS，可与 iGPU 混合 | AI PC | Phi-3.5 最高 61 TPS，TTFT <0.7 s | [cite:94](#cite-94) |
| NVIDIA Jetson AGX Thor | Blackwell GPU，2070 FP4 TFLOPS，130 W | 128 GB，机器人与车载 | 可运行大型生成式模型与多模态模型 | [cite:93](#cite-93) |
| 瑞芯微 RK3588 | 三核 NPU，6 TOPS，多精度 | 边缘开发板 | 0.8B–3B 级模型 W8A8/FP16 | [cite:98](#cite-98)[cite:62](#cite-62) |
| Arm Ethos-U85 | 最高 4 TOPS，原生 Transformer | MCU 与可穿戴 | 关键词、视觉与小型 Transformer | [cite:100](#cite-100) |

### 5.3 端侧模型谱系：从 2B 到 1GB

端侧模型的设计目标与云端旗舰明显不同：参数规模集中在 0.3B–4B，强调每参数质量、长上下文内存效率与可量化性。Google 的 Gemma 系列是最完整的一条线：Gemma 2 的 2B 与 9B 直接以知识蒸馏训练，2B 模型在同尺寸中表现突出[cite:44](#cite-44)；Gemma 3 提供 1B、4B、12B、27B，采用 5:1 的局部/全局注意力配比与 262k 词表，1B 模型经 int4 量化后权重约 0.5 GB，4B 约 2.6 GB[cite:45](#cite-45)。2025 年 6 月发布的 Gemma 3n 引入 MatFormer 嵌套结构与逐层嵌入（Per-Layer Embeddings），把大部分嵌入参数留在较低速的存储中、仅把核心 Transformer 权重放入加速内存，使 E2B 与 E4B 能在约 2 GB 内存的设备上运行[cite:84](#cite-84)。2026 年 Gemma 4 扩展为 E2B、E4B、12B、26B-A4B 与 31B，并通过 QAT 提供 Q4_0 与移动专用格式，E2B 文本模型内存降到 1 GB 以下[cite:46](#cite-46)[cite:86](#cite-86)。

Llama 3 系列以 405B 稠密模型与 128K 上下文窗口验证了规模化训练配方，也为后续端侧小模型的蒸馏与剪枝提供了教师基座[cite:47](#cite-47)。Meta 的 Llama 3.2 于 2024 年 9 月发布 1B 与 3B 文本模型，支持 128K 上下文，发布首日即在高通与联发科硬件上启用并针对 Arm 处理器优化，端侧分发通过 ExecuTorch 完成[cite:48](#cite-48)；其 3B 版本随后成为高通 AI Hub、ONNX Runtime 与 MLPerf Mobile 的常用测试模型[cite:65](#cite-65)[cite:91](#cite-91)[cite:103](#cite-103)。微软的 Phi 系列强调“小模型高质量数据”：Phi-3-mini 以 3.8B 参数、3.3 万亿 token 训练，报告 MMLU 69% 与 MT-bench 8.38，并明确把“可部署在手机上”作为设计目标[cite:49](#cite-49)；Phi-4-mini 则被联发科纳入 Dimensity GenAI Toolkit 的优化列表[cite:78](#cite-78)。阿里的 Qwen3 系列覆盖 0.6B 到 235B-A22B 的稠密与 MoE 型号，小尺寸版本成为手机与嵌入式平台的主力[cite:50](#cite-50)；Qwen3.5 的更小尺寸（含 0.8B）在 2026 年已进入 RKLLM 支持范围并在 RK3588 上给出部署示例[cite:62](#cite-62)。

开源社区的小模型在 2025–2026 年进一步细化。Hugging Face 的 SmolLM2 以数据为中心训练 135M–1.7B 模型族[cite:51](#cite-51)；2025 年 7 月的 SmolLM3 为 3B 参数、支持 think/no_think 双模推理、6 种语言与 128K 上下文的 NoPE 加 YaRN 方案[cite:52](#cite-52)。面壁智能与清华的 MiniCPM 以 1.2B 与 2.4B 非嵌入参数起步，强调训练策略的可扩展性[cite:53](#cite-53)；其多模态线 MiniCPM-V 4 为 4.1B 的 SigLIP2-400M 加 MiniCPM4-3B 组合，后续 4.5、4.6 与 4.7 版本支持 iOS、Android 与 HarmonyOS 离线运行，其中 4.7 为 35B-A3B 的 MoE 形态[cite:54](#cite-54)。面向亚十亿参数设备，MobileLLM 系统研究了“深而窄”的端侧结构设计[cite:57](#cite-57)；2026 年 Liquid AI 的 LFM2.5-1.2B-Thinking 宣称可在手机内不足 900 MB 内存下完成端侧推理，并与高通、Ollama 等伙伴合作部署[cite:108](#cite-108)。

厂商自研模型则与操作系统深度绑定。Apple 的端侧约 3B 模型承担写作工具、通知摘要、智能回复等任务，并以小型 LoRA 适配器扩展能力[cite:56](#cite-56)[cite:83](#cite-83)；微软的 Phi Silica 预装在 Copilot+ PC 的 NPU 上，通过 Windows AI API 提供文本理解、摘要、改写与短文本生成[cite:96](#cite-96)；Google 的 Gemini Nano 通过 AICore 为 Pixel 与 Android 应用提供端侧生成[cite:87](#cite-87)[cite:88](#cite-88)。这些模型的参数规模未必最小，但与系统服务、内存管理与隐私架构协同设计，是“端侧原生”模型的代表。

### 5.4 芯片能力与模型规模的匹配关系

把芯片表与模型表对照，可以看出一条粗略的匹配规律：6–10 GB 可用内存的手机可稳定运行 1B–4B 的 W4A16 模型（权重 0.5–2.5 GB，加上 KV cache 与工作内存），8B 模型在 12–16 GB 设备上才比较宽裕，而 30B 级 MoE 需要依赖更低的激活参数与专家卸载策略[cite:65](#cite-65)[cite:66](#cite-66)[cite:72](#cite-72)[cite:31](#cite-31)。苹果与高通在 2025–2026 年都把“共享内存扩容”与“按层/按块放置”作为关键改进，正是因为权重之外的内存开销已与权重本身可比[cite:56](#cite-56)[cite:72](#cite-72)[cite:45](#cite-45)。从这个意义上说，端侧模型的参数规模上限是由“量化位宽 × 内存带宽 × NPU 原生数据类型”三者共同决定的，而非单一 TOPS 数值[cite:38](#cite-38)[cite:39](#cite-39)[cite:109](#cite-109)。

## 六、系统级优化：异构调度、投机解码、KV 压缩与端云协同

### 6.1 稀疏激活与热冷神经元：PowerInfer 系列

在压缩格式确定之后，系统层的第一类优化利用大语言模型激活的稀疏性。PowerInfer 观察到 FFN 中神经元激活高度偏斜：少数“热”神经元在大多数输入下都被激活，大量“冷”神经元只在特定上下文出现；于是把热神经元与对应权重常驻 GPU 显存，把冷神经元放在 CPU 内存并按需预取，在消费级单卡上以较低显存运行大模型并获得数倍于纯 CPU 卸载的生成速度[cite:29](#cite-29)。PowerInfer-2 把这一思想扩展到手机：针对手机闪存与内存的带宽差异设计神经元簇级缓存、算子级流水与可变形矩阵计算，使大模型在手机上的解码速度接近可用交互水平[cite:30](#cite-30)。

这一系列工作的意义在于把“压缩”从静态的位宽与参数削减，推进到运行时的动态数据搬运：权重虽然以较低比特存储，但真正影响速度的是哪些权重被访问、放在哪一级存储、以多大概率命中缓存。2026 年的 EdgeFlow 从另一角度印证同一逻辑：移动 LLM 冷启动的瓶颈是闪存带宽被不重要的参数浪费，因此它按参数重要性自适应调整精度，把有限闪存带宽优先用于关键权重[cite:41](#cite-41)。这些方法与量化并不冲突，反而常常叠加使用，例如 PowerInfer 系列对热、冷神经元可采用不同的量化粒度[cite:29](#cite-29)[cite:30](#cite-30)。

### 6.2 NPU-CPU-GPU 异构调度

手机 SoC 同时具备 CPU、GPU 与 NPU，三者共享内存但计算特性不同：NPU 擅长整数矩阵乘与卷积、能效高但只支持静态 shape 与有限算子；GPU 擅长浮点并行与较高带宽；CPU 通用但算力有限。llm.npu 是首个系统化利用手机 NPU 加速 LLM prefill 的代表工作，它在三个层面重构执行：提示层面把变长提示切成固定大小的块并预构建“块共享图”，张量层面把稀疏的激活异常值抽出来交给 CPU/GPU 并行执行“影子计算”，块层面按硬件亲和性与精度敏感度乱序调度 Transformer 块，以尽量填满 NPU 的时间线[cite:32](#cite-32)。该工作报告在小米 14 与 Redmi K60 Pro 上，相比 llama.cpp、TFLite、MNN、MLC-LLM 与 PowerInfer-2 等基线，prefill 在 CPU 上快 7.3–18.4 倍、在 GPU 上快 1.3–43.6 倍，能耗降低 1.9–59.5 倍，并首次在商用手机上实现十亿级模型超过 1000 tokens/s 的 prefill 速度，精度损失小于 1%[cite:32](#cite-32)。

HeteroInfer 进一步研究 GPU 与 NPU 的协同：NPU 作为主计算单元、GPU 作为辅助以抬高性能下限，针对阶段性能、顺序敏感性与形状敏感性设计 tensor 级与 layer 级的并行切分，在 prefill 与 decode 阶段采用不同的张量划分策略[cite:33](#cite-33)。AMD 在 PC 平台的混合路径给出同构思路的产业版本：NPU 做 prefill、iGPU 做 decode，使 Phi-3.5 的首 token 延迟低于 0.7 秒、吞吐较单 iGPU 路径提升约 75%[cite:94](#cite-94)。这类“按阶段分工”的策略正在取代早期“整模型跑在某一单元”的做法，成为端侧引擎的默认设计[cite:33](#cite-33)[cite:34](#cite-34)[cite:94](#cite-94)。

### 6.3 投机解码在端侧

投机解码用小而快的草稿模型生成若干候选 token，再由大模型一次前向并行验证，从而在保持输出分布不变的前提下减少大模型的前向次数。设草稿长度为 \(\gamma\)、草稿模型与目标模型对每个候选 token 的接受概率为 \(p\)、草稿与验证的单步代价比为 \(c\)，则相对加速比可近似表示为：

\[
S(\gamma) \approx \frac{1}{c\gamma + 1}\cdot \frac{\gamma + 1}{1 + \gamma(1-p)}
\]

其中分子反映每次验证可产出多个被接受 token，分母中的 \(c\gamma\) 表示草稿代价。该式说明加速收益对草稿质量 \(p\) 与草稿成本 \(c\) 都高度敏感：草稿太弱则接受率低，草稿太强则代价接近目标模型[cite:26](#cite-26)[cite:27](#cite-27)。经典工作分别给出基于独立草案模型与基于 Jacobian 估计的投机采样方案[cite:26](#cite-26)[cite:27](#cite-27)，Medusa 则通过多头并行预测避免维护独立草稿模型[cite:28](#cite-28)。

端侧的投机解码面临额外约束：内存有限，难以同时容纳两个模型；手机 NPU 的静态图不适合动态长度的草稿验证。2025–2026 年出现三类适配方案。其一是高通 AI Hub 的“自投机解码”（SSD）变体，在同一模型内复用中间层或早退分支生成草稿，宣称在目标设备上获得加速且输出与基模型一致[cite:67](#cite-67)。其二是联发科在天玑 9400 及后续平台中内置智能体 AI 引擎，把多步推理与工具调用加速纳入 NPU 与 SDK 的统一能力[cite:76](#cite-76)。其三是学术系统 sd.npu，把投机解码与动态硬件调度结合：根据 prefill 与 decode 阶段的计算图特征在 CPU、GPU、NPU 之间重新分配，采用面向当前上下文的轻量在线校准提升接受率，并通过硬件友好的草稿扩展降低验证成本[cite:34](#cite-34)。这些工作共同表明，端侧投机解码的竞争点不在算法本身，而在“草稿从哪来、验证在哪跑、内存如何复用”[cite:34](#cite-34)[cite:67](#cite-67)。

### 6.4 KV cache 与内存系统

长上下文端侧推理的内存瓶颈从权重转向 KV cache，由此形成四条优化路线。第一是注意力结构压缩：Gemma 3 用 5:1 的局部/全局注意力配比和 1024 的滑动窗口把 32k 上下文的 KV 额外内存从约 60% 降到 15% 以下[cite:45](#cite-45)；Gemma 2 与 Apple 服务器模型也采用局部与全局注意力交错的设计[cite:44](#cite-44)[cite:56](#cite-56)。第二是跨层共享：Apple 2025 端侧模型把模型分成两块，第二块不含 KV 投影并直接复用第一块的 KV cache，使 KV 内存与首 token 延迟同时降低约 37.5%[cite:56](#cite-56)。第三是低比特与算法压缩：KIVI 对 KV 做逐通道非对称 2-bit 量化且无需训练[cite:14](#cite-14)，Gemma 3 报告给出 8-bit KV 下 32k 上下文的内存表[cite:45](#cite-45)。第四是存储层级扩展：寒武纪的芯粒方案把权重放在 NAND 闪存并在片内做轻量处理[cite:35](#cite-35)，EdgeFlow 通过自适应精度减少冷启动时的闪存读取量[cite:41](#cite-41)，MoE 方案则把冷专家放在外部存储、按预测预取[cite:31](#cite-31)。

这些路线在工程上常被组合使用。例如 Gemma 3 的 QAT 检查点同时压缩权重与 KV，Apple 在模型架构阶段就决定 KV 共享与 2-bit 权重，高通 AI Hub 的模型卡则把上下文长度（如 4096）与量化格式一起标注，因为二者共同决定内存占用与可支持的并发[cite:45](#cite-45)[cite:56](#cite-56)[cite:65](#cite-65)。一个可移植的结论是：在端侧，KV cache 的优化应在模型设计阶段开始，而不是留到部署阶段用运行时技巧补救[cite:45](#cite-45)[cite:56](#cite-56)[cite:34](#cite-34)。

### 6.5 MoE 的端侧可行性与端云协同

混合专家模型（MoE）以“总参数大、激活参数小”换取容量与效率，但其全部专家权重仍需存放，端侧可行性取决于内存容量与专家访问模式。EdgeMoE 是较早的系统性研究：它观察到非专家权重贡献大部分计算且可常驻内存，专家权重贡献大部分体积但只占少量计算，于是把专家放在外部存储并作为缓存管理，结合专家级位宽自适应与基于前序层激活的专家激活预测，实现 I/O 与计算流水重叠；在 Raspberry Pi 4B 与 Jetson TX2 上，相比把整个模型放入内存的基线减少内存占用 1.05–1.18 倍，相比动态加载专家等内存优化基线获得 1.11–2.78 倍加速，并首次在商用边缘设备上实现 10B 以上 MoE 模型的快速推理[cite:31](#cite-31)。2026 年手机厂商把 MoE 作为端侧卖点：第六代骁龙 8 超级至尊版与天玑 9600 Pro 都宣称支持 30B 级 MoE 端侧运行，高通与合作伙伴落地的 StepEdge-Omni 30B-MoE 更强调“全链路智能体”而非单轮问答[cite:72](#cite-72)[cite:77](#cite-77)。不过，30B MoE 在手机上的可用性高度依赖激活参数比例、专家放置与散热条件，目前公开的一级实测数据仍然有限，相关宣称需要结合 tokens/s、内存占用与功耗曲线审慎解读[cite:72](#cite-72)[cite:77](#cite-77)[cite:31](#cite-31)。

端云协同是另一条缓解端侧约束的路径。Apple 在 2024 年提出 Private Cloud Compute：简单请求在端侧处理，需要更强算力时仅把与任务相关的数据发往基于 Apple silicon 的安全服务器，服务器不持久化数据、不向 Apple 开放访问，并允许独立专家核验其安全承诺[cite:82](#cite-82)。2025 年 Apple 的服务器模型采用并行轨道 MoE 架构，与端侧约 3B 模型形成明确分工[cite:56](#cite-56)[cite:81](#cite-81)。Android 侧的 AICore 与 Gemini Nano 走的是系统服务化路线，由操作系统管理模型下载、更新与调用[cite:87](#cite-87)[cite:88](#cite-88)；Windows 侧则由 Windows ML 与 Foundry Local 让应用在本地模型与云端模型之间选择[cite:95](#cite-95)[cite:97](#cite-97)。这些实践的共同经验是：端云边界应由“任务复杂度、隐私等级与实时性要求”共同决定，而不是由单一模型能力决定[cite:82](#cite-82)[cite:56](#cite-56)[cite:97](#cite-97)。

## 七、2025–2026 年最新进展与产业格局

### 7.1 时间线：从“能跑”到“系统服务化”

2025 年是端侧大模型从“技术演示”转入“产品系统”的一年。2025 年 3 月，Google 发布 Gemma 3 的 1B、4B、12B 与 27B 四个尺寸，把视觉理解、128K 上下文与 KV cache 压缩纳入同一代模型，并在技术报告中给出完整的 QAT 内存表[cite:45](#cite-45)；同期发布 Gemma 3 QAT 检查点，使 27B 模型可在消费级显卡上运行[cite:85](#cite-85)。4 月，阿里发布 Qwen3 系列，覆盖 0.6B 到 235B-A22B 的稠密与 MoE 模型，小尺寸版本成为端侧部署的主要候选[cite:50](#cite-50)。5 月的 Build 大会上，微软推出 Windows AI Foundry 与 Windows ML，把 AMD、Intel、NVIDIA、高通四家的 CPU、GPU、NPU 纳入统一推理层，Copilot+ PC 上的 Phi Silica 预装于 NPU[cite:95](#cite-95)[cite:96](#cite-96)。6 月，Google 发布 Gemma 3n，以 MatFormer 嵌套结构与逐层嵌入把有效参数 2B/4B 的模型压到约 2 GB 内存可运行[cite:84](#cite-84)。同月，Apple 在 WWDC25 上开放 Foundation Models framework，让第三方应用直接调用约 3B 的端侧模型并支持 LoRA 适配器微调[cite:83](#cite-83)[cite:81](#cite-81)。7 月，Hugging Face 发布 3B 的 SmolLM3，引入 think/no_think 双模推理与 128K 上下文[cite:52](#cite-52)；PyTorch 发布 ExecuTorch 1.0，把端侧推理纳入 PyTorch 原生体系[cite:63](#cite-63)。8 月，Google 随 Pixel 10 发布 Tensor G5，成为首个运行新版 Gemini Nano 的芯片[cite:87](#cite-87)；OpenBMB 推进 MiniCPM-V 4 与后续 4.5 版本，使 4B 级多模态模型可在手机离线运行[cite:54](#cite-54)。9 月，联发科发布天玑 9500，NPU 990 算力翻倍并支持 BitNet 1.58-bit 大模型处理[cite:75](#cite-75)。10 月之后，学术侧集中出现针对手机 NPU 的系统工作，sd.npu 把投机解码与 NPU 协同调度结合[cite:34](#cite-34)。

2026 年的节奏进一步加快，且重心转向“极限内存、MoE 与智能体”。3 月左右，Qwen3.5 的小尺寸版本（含 0.8B）进入 RKLLM 支持范围，并在 RK3588 上给出部署示例[cite:62](#cite-62)。4 月，高通开发者博客介绍用面向移动 CPU 的矩阵扩展（QMX）加速 Llama 系列，补足 NPU 之外的 CPU 路径[cite:73](#cite-73)；MLCommons 发布 MLPerf Client v1.6，继续完善 PC 端 LLM 评测[cite:102](#cite-102)。5–6 月，联发科发布天玑 9600 Pro，采用 NPU 1090 加超能效 NPU 2.0 的双 NPU 架构，宣称支持 30B MoE 端侧运行[cite:77](#cite-77)；MLCommons 发布 MLPerf Mobile v6.0，首次把 Llama 3.2 1B/3B 与 Llama 3.1 8B 的端侧 LLM 测试纳入移动基准，并在骁龙 8 Elite Gen 5 上支持 NPU 加速的 8B 模型[cite:103](#cite-103)。7 月，Gemma 4 技术报告发布，尺寸覆盖 2B 级到 31B 并含 MoE 变体[cite:46](#cite-46)；随后 Gemma 4 的 QAT 版本把 Q4_0 与移动专用格式一起发布，E2B 文本模型内存降到 1 GB 以下[cite:86](#cite-86)。9 月，高通发布第六代骁龙 8 超级至尊版，并与阶跃、无量火、江波龙合作在端侧部署 StepEdge-Omni 30B-MoE[cite:72](#cite-72)。12 月，Google 官方博客回顾从 TensorFlow Lite 升级到 LiteRT 的收益，并说明 LiteRT-LM 已支持 iOS、Android、Web、桌面与 IoT，Gemma 4 在 Android 上由 AICore 作为系统服务运行[cite:88](#cite-88)。除旗舰手机外，Liquid AI 在 2026 年推出 LFM2.5-1.2B-Thinking，宣称可在手机内不足 900 MB 内存完成端侧推理，并把高通、Ollama、Cactus Compute 等列为发布伙伴[cite:108](#cite-108)。

这条时间线显示出三个转折：其一是“尺寸目标”从 3B 转向“1 GB 以内”，量化与嵌入拆分成为模型设计的组成部分[cite:86](#cite-86)[cite:108](#cite-108)[cite:84](#cite-84)；其二是“平台目标”从单模型推理转向智能体与 MoE，30B MoE 成为 2026 年旗舰芯片的共同宣传点[cite:72](#cite-72)[cite:77](#cite-77)；其三是“部署入口”从应用自带推理库转向操作系统服务，Apple 的 Foundation Models framework、Android 的 AICore、Windows 的 Windows ML 与 Foundry Local 都在把端侧推理变成系统能力[cite:83](#cite-83)[cite:88](#cite-88)[cite:95](#cite-95)[cite:97](#cite-97)。

### 7.2 端侧模型：蒸馏、弹性结构与 1 GB 目标

2025–2026 年新发布的端侧模型在三条技术路线上分化。第一条是“蒸馏 + QAT”的通用小模型路线。Gemma 3 的 1B 与 4B 以蒸馏预训练并以 QAT 导出低比特检查点，报告中 1B 的 int4 权重约 0.5 GB、加 32k KV 约 1.4 GB，4B 对应约 2.6 GB 与 7.3 GB[cite:45](#cite-45)；Gemma 4 进一步把 QAT 与移动专用格式绑定，使 E2B 文本模型在去除逐层嵌入后低于 1 GB[cite:86](#cite-86)[cite:46](#cite-46)。Apple 的约 3B 端侧模型用 2-bit QAT 与 KV 共享换取 ANE 上的低延迟与低内存[cite:56](#cite-56)。这条路线的共同点是：量化不再是发布后的可选优化，而是训练阶段就确定的交付格式[cite:85](#cite-85)[cite:86](#cite-86)[cite:56](#cite-56)。

第二条是“弹性结构与按需加载”路线。Gemma 3n 的 MatFormer 让一个 4B 有效参数模型内部嵌套一个 2B 有效参数子模型，训练时同时优化；逐层嵌入把大量嵌入参数移到较低速存储，只把核心 Transformer 权重放入加速内存，从而在约 2 GB 内存设备上运行[cite:84](#cite-84)。这种“参数总量不等于常驻内存”的设计思路在 2026 年被更多模型采纳，LFM2.5-1.2B-Thinking 以 900 MB 内存占用为目标，RKLLM 也专门列出 LFM2.5-VL-450M 等超小多模态模型的支持[cite:108](#cite-108)[cite:62](#cite-62)。

第三条是“小尺寸 MoE 与多模态下沉”路线。MiniCPM-V 4 以 4.1B 参数实现多模态理解，OpenCompass 均分 69.0，超过部分更大模型；其后的 4.6 与 4.7 版本支持在 iOS、Android 与 HarmonyOS 移动设备上完全离线运行，其中 4.7 采用 35B 总参数、约 3.5B 激活的 MoE 结构，被称为系列首个可在端侧流畅运行的 MoE 多模态模型[cite:54](#cite-54)。与此同时，Phi-4-mini 被联发科纳入 NPU 优化列表[cite:78](#cite-78)，SmolLM3 以 3B 规模提供双模推理[cite:52](#cite-52)，国产 Qwen3.5 0.8B 已能在 6 TOPS 级边缘 NPU 上运行[cite:62](#cite-62)。端侧模型的参数谱系因此被拉长为“0.1B–1B 的微型模型、1B–4B 的主力模型、30B 级激活稀疏的 MoE”，而不是单点集中在 3B 附近[cite:108](#cite-108)[cite:54](#cite-54)[cite:72](#cite-72)。

| 时间 | 模型或平台事件 | 关键规格与意义 | 来源 |
|---|---|---|---|
| 2024-09 | Llama 3.2 1B/3B | 128K 上下文，首日支持高通与联发科，经 ExecuTorch 分发 | [cite:48](#cite-48) |
| 2024-10 | 骁龙 8 Elite | AI 性能与能效较前代均提升 45% | [cite:71](#cite-71) |
| 2025-03 | Gemma 3 与 QAT 检查点 | 1B–27B，5:1 局部/全局注意力，int4 内存约 0.5–14 GB | [cite:45](#cite-45)[cite:85](#cite-85) |
| 2025-04 | Qwen3 | 0.6B–235B-A22B，小尺寸面向端侧 | [cite:50](#cite-50) |
| 2025-05 | Windows AI Foundry | Windows ML 统一 AMD/Intel/NVIDIA/高通 NPU 与 GPU | [cite:95](#cite-95)[cite:96](#cite-96) |
| 2025-06 | Gemma 3n | MatFormer 与逐层嵌入，E2B/E4B 约 2 GB 内存可运行 | [cite:84](#cite-84) |
| 2025-06 | Apple Foundation Models framework | 开放约 3B 端侧模型，支持 LoRA 适配器 | [cite:83](#cite-83)[cite:56](#cite-56) |
| 2025-07 | SmolLM3、ExecuTorch 1.0 | 3B 双模推理；PyTorch 原生端侧框架正式版 | [cite:52](#cite-52)[cite:63](#cite-63) |
| 2025-08 | Tensor G5 与 Pixel 10 | 首个运行新版 Gemini Nano 的芯片 | [cite:87](#cite-87) |
| 2025-09 | 天玑 9500 | NPU 990 算力翻倍，支持 BitNet 1.58-bit | [cite:75](#cite-75) |
| 2026-04 | 骁龙移动 CPU 矩阵扩展 QMX | 在 CPU 上加速 Llama 系列，补足 NPU 路径 | [cite:73](#cite-73) |
| 2026-04 | MLPerf Client v1.6 | 继续完善 PC 端 LLM 响应与吞吐评测 | [cite:102](#cite-102) |
| 2026-06 | 天玑 9600 Pro、MLPerf Mobile v6.0 | 30B MoE 端侧宣称；移动基准纳入 LLM 与 NPU 加速 | [cite:77](#cite-77)[cite:103](#cite-103) |
| 2026-07 | Gemma 4 技术报告与 QAT | E2B/E4B/12B/26B-A4B/31B，移动格式下 E2B 文本模型小于 1 GB | [cite:46](#cite-46)[cite:86](#cite-86) |
| 2026-09 | 第六代骁龙 8 超级至尊版 | Element Accelerator、共享内存扩容、LPDDR6，30B MoE 端侧落地 | [cite:72](#cite-72) |
| 2026-12 | LiteRT 升级与 LiteRT-LM | 跨 iOS/Android/Web/桌面/IoT，Gemma 4 经 AICore 运行 | [cite:88](#cite-88)[cite:89](#cite-89) |

### 7.3 芯片平台：INT4/INT2、MoE 与智能体

2025–2026 年新一代端侧芯片的共性是把“低比特原生支持”和“大模型工作负载”写进架构。高通在骁龙 8 Elite 上以 45% 的 AI 性能与能效提升完成第一次重构[cite:71](#cite-71)，到 2025 年的移动 AI 页面已经把宣传口径推进到“最高 220 tokens/s”与“掌上运行 gpt-oss 20B”[cite:69](#cite-69)；2026 年的第六代骁龙 8 超级至尊版则新增面向 Transformer 的 Element Accelerator、把共享内存扩容 50%、引入 LPDDR6 与面向 AI 的 Adreno Matrix Cores，并以端侧 30B MoE 作为落地案例[cite:72](#cite-72)。这些变化说明，手机 NPU 的设计重心正从“提高 INT8 峰值”转向“降低大模型在内存层级间的搬运成本、支持更低位宽与更稀疏的激活”[cite:72](#cite-72)[cite:38](#cite-38)。

联发科的代际演进同样围绕低比特与 MoE：天玑 9400 的 NPU 890 主打智能体 AI 引擎与端侧 LoRA 训练[cite:76](#cite-76)，天玑 9500 的 NPU 990 把整数与浮点算力翻倍并引入对 BitNet 1.58-bit 模型的支持，使 1.58 位三元权重从论文概念进入手机平台规格[cite:75](#cite-75)[cite:11](#cite-11)；天玑 9600 Pro 的双 NPU 设计把“超能效 NPU + 超性能 NPU”分工，INT4 算力翻倍，并支持 Hybrid Attention 与“新一代大模型压缩技术”，目标是 30B MoE 端侧运行[cite:77](#cite-77)。可以观察到，联发科与高通在 2026 年的旗舰规格表述高度趋同：都强调 MoE、共享内存、低比特整型与智能体负载，差别更多体现在软件栈成熟度与模型合作生态[cite:72](#cite-72)[cite:77](#cite-77)。

Apple 的路径是把芯片、模型与操作系统一起设计。M4 的 ANE 达到 38 TOPS[cite:79](#cite-79)，M5 则通过 GPU 神经加速器与统一内存带宽提升大模型首 token 速度，Apple 的实测显示 M5 可在 10 秒内产出 14B 稠密模型的第一个 token、在 3 秒内产出 30B MoE 的第一个 token，同时指出后续 token 生成受内存带宽限制[cite:80](#cite-80)。2025 年的 Apple 端侧约 3B 模型与 Foundation Models framework 让第三方应用可以直接使用系统模型[cite:83](#cite-83)[cite:81](#cite-81)，2024 年的 Private Cloud Compute 则承担超出端侧能力的请求[cite:82](#cite-82)。2026 年的 Orion 研究从反面揭示苹果生态的门槛：ANE 的权重量化在编译期完成、Core ML 不暴露底层编程接口，开发者若想直接优化 ANE 上的 LLM 训练与推理，需要绕过公开框架并遵守 20 条硬件约束[cite:42](#cite-42)。这既保证了 Apple 自家模型的效率，也限制了第三方在 ANE 上做深度定制的空间[cite:42](#cite-42)[cite:56](#cite-56)。

PC 侧的 2025–2026 年进展体现在“平台化”而非单一芯片。Intel Lunar Lake 把 NPU 算力提升到 48 TOPS[cite:92](#cite-92)，AMD Ryzen AI 以超过 50 TOPS 的 NPU 加高带宽 iGPU 组成混合路径，并公开了 MLPerf Client 上的实测[cite:94](#cite-94)，微软用 Windows ML 把不同厂商的 NPU 抽象为统一执行提供程序[cite:95](#cite-95)。不过中国媒体与开发者社区对“TOPS 军备竞赛”的质疑也在增加：一方面平台合并算力容易被误读为 NPU 算力[cite:109](#cite-109)，另一方面端到端 LLM 体验更依赖内存带宽、模型格式与软件栈适配，而非 NPU 峰值[cite:94](#cite-94)[cite:80](#cite-80)。2026 年一项覆盖手机 NPU 的表征研究直接指出：NPU 在计算受限的 prefill 阶段可达到 1400 tokens/s 以上的峰值吞吐，但在解码阶段 CPU 往往最快（约 70 tokens/s），NPU 反而落后，根源是架构不匹配[cite:38](#cite-38)。

嵌入式与机器人平台在同期走向“大内存 + 高能效”。Jetson AGX Thor 以 128 GB 内存、2070 FP4 TFLOPS 与 130 W 功耗覆盖机器人基础模型与多模态模型[cite:93](#cite-93)；Arm Ethos-U85 把 Transformer 原生支持带到 4 TOPS 级低功耗 NPU[cite:100](#cite-100)，KleidiAI 则在 Arm CPU 上用 4-bit/8-bit 微内核提升端侧 LLM 解码效率[cite:101](#cite-101)。端侧芯片因此呈现明显的分层：手机与 PC 追求低比特与 MoE 支持，机器人与车机追求统一大内存与高带宽，可穿戴与 MCU 追求每毫瓦算力与 Transformer 原生算子[cite:72](#cite-72)[cite:93](#cite-93)[cite:100](#cite-100)。

### 7.4 工具链与系统软件：LLM 进入操作系统

2025–2026 年工具链最大的变化是“推理层操作系统化”。Apple 在 2025 年的 WWDC 上开放 Foundation Models framework，面向 macOS、iOS、iPadOS 与 visionOS 提供引导式生成、受限工具调用与 LoRA 适配器微调接口，让应用以少量代码调用端侧模型[cite:83](#cite-83)[cite:81](#cite-81)。Android 侧由 AICore 管理 Gemini Nano 等端侧基础模型的下载、更新与加速，2026 年 LiteRT 官方博客明确建议在受支持设备上通过 AICore 以系统服务方式运行 Gemma 4，而 LiteRT-LM 负责跨平台运行开放权重 LLM 与多模态模型[cite:88](#cite-88)[cite:89](#cite-89)。Windows 侧由 Windows ML 提供内置推理运行时，Foundry Local 提供端到端本地模型目录与 SDK，ONNX Runtime GenAI 则作为生成循环的公共实现被这些产品复用[cite:95](#cite-95)[cite:97](#cite-97)[cite:60](#cite-60)。

开源与社区工具链在同期完成了几次关键升级。llama.cpp 在 2026 年已经形成统一的 `llama` CLI 与 GGUF 生态，支持从 Hugging Face 直接拉取模型，并通过 Hexagon 后端接入高通 NPU[cite:58](#cite-58)[cite:43](#cite-43)。ExecuTorch 1.0 把 PyTorch 原生导出、量化与多后端 delegate 整合，Arm 合作让 KleidiAI 低比特微内核直接服务 Llama 3.2 等模型[cite:63](#cite-63)[cite:101](#cite-101)，高通后端文档则给出 QAT 与 PTQ 的统一入口[cite:64](#cite-64)。MLC-LLM 继续以 TVM 编译覆盖移动 GPU 与浏览器[cite:61](#cite-61)。端侧芯片厂商的工具链也在向“通用格式 + 自有后端”靠拢：瑞芯微 RKLLM 已适配 Gemma 4、Qwen3.5、MiniCPM、SmolLM3、LFM2.5 等 2025–2026 年新模型[cite:62](#cite-62)，华为 MindIE 把 Continuous Batching、PagedAttention 与 Prefix Cache 等服务器级优化带入昇腾推理套件[cite:99](#cite-99)。

评测工具也在同步更新。MLPerf Client 从早期版本迭代到 2026 年 4 月的 1.6，持续优化性能并改进个人电脑上 LLM 本地推理的响应与吞吐测量[cite:102](#cite-102)；MLPerf Mobile v6.0 在 2026 年 6 月加入 Llama 3.2 1B/3B 与 Llama 3.1 8B 的端侧 LLM 测试，并支持在骁龙 8 Elite Gen 5 上进行 NPU 加速的 8B 模型推理，新增对天玑 9500 系列设备的支持[cite:103](#cite-103)。Geekbench AI 把工作负载分为单精度、半精度与量化三类，并支持 Android 的 TensorFlow Lite、iOS 的 CoreML、Windows 的 ONNX 与 OpenVINO 等框架[cite:105](#cite-105)[cite:106](#cite-106)；AI Benchmark 则给出分精度、分 Transformer 与 CNN 的跑分表，2026 年榜单中已出现天玑 9500 系列与 NPU 890 的组合[cite:107](#cite-107)。这些基准的共同趋势是从“测卷积与图像模型”转向“测 LLM 的 TTFT 与 tokens/s”，但各家的提示长度、输出长度与量化设置仍不统一[cite:102](#cite-102)[cite:103](#cite-103)[cite:105](#cite-105)[cite:107](#cite-107)。

### 7.5 学术前沿：NPU 瓶颈表征与格式协同设计

2025–2026 年学术研究的共同发现是：端侧性能的主要障碍不在算法精度，而在模型格式与 NPU 微架构的错配。llm.npu 早在 2024 年就指出移动 NPU 只支持静态 shape、无法直接执行分组 MatMul、浮点算子无法消除三大问题，并给出分块图、影子异常值与乱序调度三项对策[cite:32](#cite-32)；HeteroInfer 把它扩展为 GPU-NPU 的细粒度并行[cite:33](#cite-33)；sd.npu 把投机解码纳入异构调度[cite:34](#cite-34)。这一条“系统侧重新组织计算”的路线在 2025–2026 年继续深化[cite:34](#cite-34)[cite:38](#cite-38)。

2026 年的新工作把矛头对准量化格式本身。MixFold 在骁龙 8 Elite Gen 5 的 Hexagon NPU 上指出，子 4-bit 量化虽能减少内存，但矩阵单元只支持少数原生整型类型，在不支持的位宽上必须借助向量单元转换而抵消收益；混合精度还要求每个矩阵单元 tile 使用同一种数据类型。MixFold 用原生整型运算执行 3-bit 与完全对称的 2-bit 权重，并按输出通道分组分配数据类型以对齐矩阵单元 tile，在 Qwen3 系列上相比 llama.cpp 的 Hexagon 后端取得 1.16–1.41 倍解码加速与 1.5–4.3 倍每焦耳 token 数[cite:39](#cite-39)。TileFuse 在 AMD XDNA2 NPU 上采取相反策略：不要求模型改写成 NPU 专有量化，而是把 AWQ 风格的 W4A16 与 W8A16 直接落到硬件，通过权重布局、元数据放置、混合精度微内核与阵列级数据流协同设计实现[cite:40](#cite-40)。两项工作共同说明，低比特量化的下一步竞争在“格式—微内核—编译器”的垂直整合，而非单纯的比特数[cite:39](#cite-39)[cite:40](#cite-40)。

另一类研究关注表征方法与硬件约束的显式化。“Is Your NPU Ready for LLMs?” 对移动端 CPU、GPU、NPU 三种后端做系统表征，发现 NPU 后端主导计算受限的 prefill 阶段（峰值吞吐超过 1400 tokens/s），但解码阶段排名反转，CPU 通常最快（约 70 tokens/s），GPU 次之，NPU 持续落后，并将原因归结为架构不匹配[cite:38](#cite-38)。Orion 通过直接调用 ANE 私有接口，给出 20 条关于 MIL 程序、内存布局、编译限制与数值行为的限制，并展示绕过重新编译的权值补丁方法可把每步重编译从 4200 ms 降到 494 ms，在 M4 Max 上以 170+ tokens/s 运行 GPT-2 124M 推理[cite:42](#cite-42)。EdgeFlow 则把移动 LLM 冷启动问题定位为闪存带宽浪费，通过按参数重要性自适应调整精度加速首次响应[cite:41](#cite-41)。此外，面向 llama.cpp 量化档位的统一评估工作为“Q3/Q4/Q5/Q6/Q8 如何选”提供了可复现数据[cite:43](#cite-43)，针对移动设备的端到端 QAT 工作流把 TorchAO、TorchTune 与 ExecuTorch 串成可落地的训练—部署链路[cite:37](#cite-37)，一项硬件视角的 LLM 推理加速综述则系统梳理了 GPU、ASIC、FPGA 与端侧 SoC 的加速路线[cite:36](#cite-36)。

这些研究对产业的直接含义是：端侧部署不能再把量化当作离线的一次性步骤，而需要在模型架构、量化格式、微内核与调度器之间做联合设计；Apple 把 KV 共享与 2-bit QAT 写进模型架构、Google 把 QAT 与移动专用格式打包发布、高通与联发科把原生低比特类型写进 NPU 规格，都是这一判断的产业体现[cite:56](#cite-56)[cite:86](#cite-86)[cite:72](#cite-72)[cite:77](#cite-77)。

### 7.6 端侧智能体：2026 年的新叙事

2026 年端侧叙事的关键词从“端侧推理”变为“端侧智能体”（on-device agent）。智能体负载与单轮问答有三点不同：需要多次模型调用完成规划、工具调用与结果整合；需要在系统层级访问联系人、日历、通知、屏幕内容等私有上下文；需要低延迟与离线可用，否则交互体验与隐私优势都会消失[cite:83](#cite-83)[cite:82](#cite-82)。这些需求推动三条技术变化。

第一是模型侧的多模态与函数调用能力下沉。Gemma 3 已把视觉理解与 128K 上下文带入 1B–27B 全系[cite:45](#cite-45)，Gemma 4 进一步把图像、音频输入与函数调用作为 E2B/E4B 等小尺寸的原生能力[cite:46](#cite-46)[cite:86](#cite-86)，Apple 的端侧约 3B 模型在 2025 年更新中强化了工具使用、推理与图像理解，并通过 Foundation Models framework 暴露引导式生成与受限工具调用[cite:56](#cite-56)[cite:83](#cite-83)。多模态与小尺寸的结合使端侧模型可以直接处理屏幕、相机与语音输入，减少对云端预处理的依赖[cite:54](#cite-54)[cite:46](#cite-46)。

第二是硬件侧对“持续感知 + 大模型推理”的双层架构。高通传感器中枢可在不唤醒主处理器的低功耗状态下持续感知语音、行为与环境信号，再由 Hexagon NPU 承担大模型推理，形成从感知到决策的闭环[cite:72](#cite-72)。联发科的智能体 AI 引擎与天玑 9600 Pro 的超能效 NPU 走的是同一方向：把常开感知与高负载推理分给不同单元，以兼顾续航与性能[cite:76](#cite-76)[cite:77](#cite-77)。这类架构要求模型支持按需唤醒与分层精度，因而与“弹性结构、按层嵌入、混合精度”等压缩技术形成呼应[cite:84](#cite-84)[cite:39](#cite-39)。

第三是平台侧的智能体运行时。Apple 把端侧模型、LoRA 适配器、结构化输出与工具调用封装进 Foundation Models framework[cite:83](#cite-83)[cite:81](#cite-81)；微软把 Foundry Local 与 Windows AI API 组合，让应用在本地模型上执行多步任务[cite:96](#cite-96)[cite:97](#cite-97)；Android 通过 AICore 统一管理 Gemini Nano，并为应用提供端侧生成能力[cite:87](#cite-87)[cite:88](#cite-88)；高通与阶跃等模型厂商合作把 30B MoE 智能体助手直接落在端侧[cite:72](#cite-72)。这些动作表明，2026 年端侧竞争已从“谁的模型跑得快”升级为“谁能在端侧稳定完成多步任务”，而后者对内存占用、功耗、工具调用可靠性提出了更高要求[cite:72](#cite-72)[cite:83](#cite-83)[cite:38](#cite-38)。

需要指出的是，端侧智能体目前仍缺少统一的评测标准。MLPerf Mobile v6.0 已把 Llama 3.2 1B/3B 与 Llama 3.1 8B 的单轮生成纳入测试[cite:103](#cite-103)，但多步工具调用、长会话状态保持与并发任务下的功耗曲线尚未成为标准测试项；学术侧的 HoliBench 一类跨平台基准尝试把信息物理系统与 IoT 场景的基础模型评测标准化，但覆盖面仍有限[cite:110](#cite-110)。因此，2026 年厂商公布的“端侧智能体”能力更多是产品演示与早期指标，距离可复现的横向对比还有距离[cite:103](#cite-103)[cite:102](#cite-102)。

### 7.7 产业格局：路线对比与竞争焦点

从 2025–2026 年的公开信息看，端侧大模型产业形成四条路线。第一条是“垂直整合”路线，以 Apple 为代表：自研芯片、自研模型、自研操作系统框架，端侧约 3B 模型配合 2-bit QAT、KV 共享与 ANE 执行，云端由 Private Cloud Compute 兜底，开发者通过 Foundation Models framework 接入[cite:56](#cite-56)[cite:83](#cite-83)[cite:82](#cite-82)。其优势是体验一致、能效与隐私可控；局限是第三方难以深入定制底层，2026 年的 Orion 研究即展示了绕过 Core ML 直接编程 ANE 的高门槛[cite:42](#cite-42)。

第二条是“芯片 + 工具链 + 模型库”路线，以高通与联发科为代表：通过 NPU 代际升级、量化工具（AIMET、NeuroPilot）与模型库（AI Hub、Dimensity GenAI Toolkit）把主流开源模型在首日或短期内适配到自家平台，并通过与模型厂商合作把 30B MoE 这类大模型落到端侧[cite:65](#cite-65)[cite:74](#cite-74)[cite:78](#cite-78)[cite:72](#cite-72)[cite:77](#cite-77)。其优势是覆盖面广、机型多；挑战是不同价位芯片能力差异大，同一模型需要多档量化与多套回退方案[cite:69](#cite-69)[cite:66](#cite-66)。

第三条是“操作系统 + 通用运行时”路线，以 Google 与微软为代表。Google 以 Android AICore、Gemini Nano、LiteRT/LiteRT-LM 与 MediaPipe 构成从系统服务到应用接口的完整栈[cite:87](#cite-87)[cite:88](#cite-88)[cite:89](#cite-89)[cite:90](#cite-90)；微软以 Windows ML、Windows AI API、Phi Silica 与 Foundry Local 覆盖 PC 侧不同硬件[cite:95](#cite-95)[cite:96](#cite-96)[cite:97](#cite-97)。其优势是抽象层次高、开发者门槛低；挑战是性能上限受制于通用抽象，需要与芯片厂商后端持续协同[cite:38](#cite-38)[cite:42](#cite-42)。

第四条是“开源模型 + 开源工具链”路线，以 Meta、阿里、Google 开源模型与 llama.cpp、ExecuTorch、MLC-LLM、RKLLM 等社区和厂商工具为代表：Llama 3.2 首日支持高通与联发科并通过 ExecuTorch 分发[cite:48](#cite-48)，Qwen3 与 Gemma 4 在 RKLLM 等边缘工具链中得到支持[cite:62](#cite-62)，llama.cpp 与 GGUF 成为最广泛的本地推理入口[cite:58](#cite-58)。其优势是生态开放、迭代快；挑战是量化档位繁多、性能依赖硬件后端成熟度，用户需要自行做大量取舍[cite:43](#cite-43)[cite:32](#cite-32)。

竞争焦点因此集中在三处：其一是“低比特原生能力”，谁能以更低比特、更高效率执行矩阵乘并保持精度，谁就能在相同内存下运行更大模型[cite:39](#cite-39)[cite:75](#cite-75)[cite:86](#cite-86)；其二是“内存层级与共享”，包括共享内存容量、KV 共享、逐层嵌入与专家卸载[cite:56](#cite-56)[cite:72](#cite-72)[cite:84](#cite-84)[cite:31](#cite-31)；其三是“软件栈与开发者生态”，包括是否支持主流框架导出、是否提供 QAT 工具、是否有稳定的模型库与评测口径[cite:63](#cite-63)[cite:74](#cite-74)[cite:102](#cite-102)[cite:103](#cite-103)。

### 7.8 2026 年的争议与未解问题

第一项争议围绕“TOPS 的有效性”。平台宣传的 TOPS 多为 INT8 峰值，且常把 CPU、GPU、NPU 算力合并标注，与真实 LLM 体验脱节[cite:109](#cite-109)[cite:69](#cite-69)。2026 年的表征研究表明，手机 NPU 在解码阶段可能慢于 CPU，只有 prefill 阶段能体现其整数算力优势[cite:38](#cite-38)。这意味着以 TOPS 为核心的选型逻辑需要让位于“特定模型、特定量化、特定上下文长度下的 TTFT 与 tokens/s、内存占用与功耗”[cite:65](#cite-65)[cite:94](#cite-94)[cite:102](#cite-102)。

第二项争议围绕“端侧 MoE 的真实收益”。30B MoE 在端侧运行依赖激活参数比例、专家放置与散热条件，厂商公布的“支持 30B MoE”并不等于在普通手机壳体内可长期稳定运行[cite:72](#cite-72)[cite:77](#cite-77)。EdgeMoE 的研究显示专家加载与缓存策略对延迟影响巨大，且需要外部存储与内存之间的流水线配合[cite:31](#cite-31)。在缺乏第三方功耗与稳定性数据的情况下，这类宣称应被视为方向性信号而非可直接复现的性能承诺[cite:72](#cite-72)[cite:31](#cite-31)。

第三项争议围绕“端侧与云端的边界”。端侧推理在隐私、离线与延迟上具有优势，但小模型在复杂推理、长上下文与多模态生成上仍显著弱于云端大模型[cite:56](#cite-56)[cite:82](#cite-82)。Apple 的做法是端侧约 3B 模型处理高频任务、复杂请求转给 Private Cloud Compute[cite:82](#cite-82)[cite:81](#cite-81)；Android 与 Windows 则把选择权交给系统服务或开发者[cite:88](#cite-88)[cite:95](#cite-95)。如何在端侧与云端之间合理分配任务、如何保证跨边界的数据最小化与可审计，仍是产品与合规共同面对的开放问题[cite:82](#cite-82)[cite:97](#cite-97)。

第四项争议围绕“碎片化与可持续性”。模型格式、量化格式、芯片后端与系统 API 的四重碎片化，使得同一模型在手机、PC、边缘设备上的表现差异远大于算法本身的差异[cite:32](#cite-32)[cite:36](#cite-36)[cite:39](#cite-39)。2025–2026 年出现的通用前端与厂商后端分层是缓解方向，但标准制定仍滞后于硬件迭代：MLPerf Mobile v6.0 到 2026 年才纳入 LLM 测试，且 NPU 加速仅覆盖少数芯片与单一模型[cite:103](#cite-103)。学术界与产业界在评测方法、算子语义与量化格式上的协同，将决定端侧生态能否从“各自优化”走向“可移植的工程体系”[cite:103](#cite-103)[cite:36](#cite-36)[cite:42](#cite-42)。

## 八、评测、口径与局限

### 8.1 主要基准：MLPerf、Geekbench AI、AI Benchmark 与端侧专用基准

端侧大模型的评测体系由三类基准构成。第一类是以真实应用场景定义的端到端基准。MLPerf Client 面向个人电脑，用摘要、内容创作、代码分析等任务测量本地 LLM 的响应性与吞吐，2026 年 4 月的 v1.6 继续围绕性能优化与用户体验改进[cite:102](#cite-102)。MLPerf Mobile 面向 Android 设备，v6.0 在 2026 年 6 月首次加入 LLM 测试，采用 Llama 3.2 1B Instruct、Llama 3.2 3B Instruct 与 Llama 3.1 8B Instruct，以 TinyMMLU 与 IFEval 中的请求量化性能与准确率；测试可在 CPU 上运行，并支持在骁龙 8 Elite Gen 5 上进行 NPU 加速的 Llama 3.1 8B 推理，同时新增对天玑 9500 系列与三星 Exynos 2600 的支持[cite:103](#cite-103)。MLPerf Tiny 面向微控制器与低功耗设备，任务包括关键词识别、视觉唤醒词、图像分类与异常检测，2026 年已迭代到 v1.4，参与方从 MCU 厂商扩展到 Andes、Asygn 等专用低功耗 NPU 厂商[cite:104](#cite-104)。

第二类是分精度、分框架的硬件能力基准。Geekbench AI 把工作负载分为单精度、半精度与量化三类，并支持 Android 的 TensorFlow Lite、iOS 的 CoreML、Linux 的 TensorFlow Lite、ONNX 与 OpenVINO、Windows 的 ONNX 与 OpenVINO 等框架[cite:105](#cite-105)；其 1.6 版本在 2025 年 12 月更新到高通 AI Runtime（QNN）2.40 与 Intel OpenVINO 2025.4.0[cite:106](#cite-106)。从公开的浏览器结果看，同一代移动平台在 TensorFlow Lite 加 QNN 路径下半精度与量化分数可达数万量级，而在 NNAPI 路径下仅千分级别，框架与后端选择对分数的影响远大于硬件本身[cite:106](#cite-106)。AI Benchmark 则给出逐处理器、逐精度、分 CNN 与 Transformer 的跑分表，包含 INT8 与 FP16 下的 CNN、Transformer、精度与并行分项，2026 年榜单中出现天玑 9500 系列搭配 NPU 890 的条目[cite:107](#cite-107)。

第三类是场景化与学术基准。HoliBench 面向信息物理系统与 IoT 应用，提供跨平台的基础模型基准与部署工具包，其首轮表征覆盖 20 个模型、7 类设备、3 个量化等级、8 个推理后端与 30 多个任务，并同时测量精度、延迟与能耗[cite:110](#cite-110)；HoliBench 这类工作弥补了 MLPerf 在非手机、非 PC 的嵌入式场景上的空白[cite:110](#cite-110)[cite:104](#cite-104)。此外，研究社区常在特定问题上自建评测，例如 llama.cpp 量化档位对 Llama-3.1-8B-Instruct 的统一评测[cite:43](#cite-43)、EdgeMoE 在树莓派与 Jetson 上的 MoE 推理评测[cite:31](#cite-31)、以及 Apple 在 MLX 与 M5 上以 TTFT 与内存带宽为指标的测试[cite:80](#cite-80)。

### 8.2 指标口径差异：TTFT、prefill、decode 与内存

同一模型、同一芯片在不同来源中的“速度”数字常常相差数倍，根源在于口径不同。首先是阶段划分：prefill 处理整段提示，衡量单位可为 tokens/s（吞吐）或秒（延迟）；decode 逐 token 生成，衡量单位为 tokens/s；端到端体验则用首 token 延迟（TTFT）与生成速率共同描述[cite:102](#cite-102)[cite:65](#cite-65)。高通 AI Hub 模型卡同时列出 prefilling speed 与 decoding speed，例如 Llama 3.2 3B 为 1673 与 24.8 tokens/s，二者相差近 67 倍[cite:65](#cite-65)；AMD 在 MLPerf Client 实验中以 NPU 承担 prefill、iGPU 承担 decode，并分别报告 TTFT 与 TPS，指出 Phi-3.5 的 TTFT 低于 0.7 秒而 TPS 达到 61[cite:94](#cite-94)。忽略阶段划分而只引用“tokens/s”，会系统性高估或低估实际体验[cite:65](#cite-65)[cite:38](#cite-38)。

其次是量化与上下文设置：同一模型在 W4A16 与 W8A8 下的内存与速度差异显著，提示长度与输出长度也会改变 KV cache 占用与前缀复用收益[cite:45](#cite-45)[cite:65](#cite-65)[cite:102](#cite-102)。例如 Gemma 3 报告中 32k 上下文下 4B 模型的 bf16 权重为 8.0 GB、加 KV 为 12.7 GB，int4 则为 2.6 GB 与 7.3 GB，同一“4B 模型”的内存口径相差近一倍[cite:45](#cite-45)。再次是内存统计范围：是否计入词嵌入、KV cache、运行时工作区与操作系统开销，会导致“3B 模型占 1.5 GB”与“占 4 GB”两种说法同时存在[cite:86](#cite-86)[cite:56](#cite-56)。

第三是算力利用率的换算。以稠密模型为例，若峰值算力为 \(F_{peak}\)、生成速率为 \(R_{tok}\)、参数量为 \(P\)，则解码阶段的算力利用率可近似定义为：

\[
\mathrm{MFU}_{dec} = \frac{2 P \cdot R_{tok}}{F_{peak}}
\]

对 3B 模型以 24.8 tokens/s 运行在百TOPS级 NPU 上，该比值仅为几个百分点，说明解码阶段远未吃满矩阵单元，瓶颈在权重搬运[cite:65](#cite-65)[cite:38](#cite-38)。对 prefill 阶段，利用率则更接近峰值，因此 NPU 在 prefill 上可达到 1400 tokens/s 以上，而在 decode 上可能落后于 CPU 的约 70 tokens/s[cite:38](#cite-38)。这个换算解释了为何“TOPS 很高但聊天很慢”的现象普遍存在，也说明端侧评测必须把阶段、位宽、上下文与内存一起报告[cite:38](#cite-38)[cite:102](#cite-102)[cite:105](#cite-105)。

### 8.3 TOPS 与平台合并算力

NPU 规格中最常被引用的指标是 TOPS（每秒万亿次运算）。它的问题有三：其一是精度口径，TOPS 通常以 INT8 峰值计，而端侧 LLM 常用 W4A16 或 W8A8，实际可用的有效算力取决于整数矩阵单元与激活格式[cite:39](#cite-39)[cite:92](#cite-92)；其二是合并口径，Intel Lunar Lake 的 NPU 为 48 TOPS，而对外宣传的 120 TOPS 是 CPU、GPU、NPU 的平台合并算力[cite:109](#cite-109)[cite:92](#cite-92)；其三是理论与实际差异，llm.npu 与后续表征研究均指出手机 NPU 的静态 shape、算子覆盖与内存层级会让实际吞吐远低于峰值[cite:32](#cite-32)[cite:38](#cite-38)。Apple 在 M4 的发布材料中以 38 TOPS 强调 ANE 的领先[cite:79](#cite-79)，AMD 以“超过 50 TOPS”与实测 TPS 并行的方式说明 NPU 适合 prefill、iGPU 适合 decode[cite:94](#cite-94)，高通则以“最高 220 tokens/s”这样的体验型指标补充 TOPS 叙事[cite:69](#cite-69)。可以认为，TOPS 仍是硬件能力的粗略量纲，但已不足以单独解释或预测端侧 LLM 体验[cite:109](#cite-109)[cite:100](#cite-100)。

### 8.4 隐私、合规与安全

端侧部署的重要动机是隐私：数据不出设备、离线可用、减少云端暴露面[cite:82](#cite-82)[cite:97](#cite-97)。Apple 的 Private Cloud Compute 把端侧隐私原则延伸到云端：只发送与任务相关的数据、不在服务器持久化、不让 Apple 访问、并允许独立专家核验安全承诺[cite:82](#cite-82)。但端侧并不自动等于安全：模型权重在本地可被提取与逆向，端侧智能体需要访问用户私有上下文，适配器与个人化数据也可能泄露信息[cite:83](#cite-83)[cite:42](#cite-42)。Microsoft 的 Foundry Local 强调“数据不离开设备”与离线运行[cite:97](#cite-97)，Android 的 AICore 与 Windows AI API 则把模型分发与更新纳入系统更新通道，以便统一管理模型来源与完整性[cite:88](#cite-88)[cite:96](#cite-96)。合规层面，端侧模型仍需遵循数据最小化、可解释性与内容安全等通用要求；对于跨端云的智能体，任务在端侧与云端之间的切分本身就是一个需要审计的数据流问题[cite:82](#cite-82)[cite:83](#cite-83)。

### 8.5 碎片化、复现与开放问题

端侧评测与部署的可复现性面临多重障碍。硬件侧，同一 SoC 在不同散热、内存带宽配置与功耗模式下表现不同，厂商模型卡往往标注特定设备型号与运行时版本，例如“骁龙 8 Elite Gen 5 for Galaxy”搭配特定 QAIRT 与 GenieX 版本[cite:65](#cite-65)[cite:66](#cite-66)。软件侧，框架版本与后端选择对分数影响巨大，Geekbench AI 结果中同一设备在不同后端下分数相差数十倍即是例证[cite:106](#cite-106)。模型侧，量化档位、KV 精度与上下文长度不统一，使跨论文、跨厂商的数字难以直接比较[cite:43](#cite-43)[cite:45](#cite-45)。基准侧，MLPerf Mobile 到 2026 年才加入 LLM 测试且 NPU 加速仅覆盖少数芯片与单一模型，MLPerf Client 侧重 PC 场景，嵌入式场景则由 HoliBench 等学术基准补位[cite:103](#cite-103)[cite:102](#cite-102)[cite:110](#cite-110)。这些缺口意味着，2026 年关于端侧大模型的公开比较仍需要读者自行核对口径，产业界也需要更细粒度、可复现的分阶段与分精度报告规范[cite:103](#cite-103)[cite:38](#cite-38)[cite:105](#cite-105)。

## 九、趋势判断与演进路线

### 9.1 阶段划分与时间节点

综合 2015–2026 年的公开进展，端侧大模型部署与 NPU 压缩可以划分为五个阶段，并对 2027 年前后给出可检验的判断。

第一阶段（2015–2020）是“卷积压缩与整数推理”阶段：Deep Compression 确立剪枝加量化的基本组合，整数算术量化把 8 位整数推理标准化，MnasNet 与 Once-for-All 把硬件延迟纳入模型设计，MCUNet 把这一套方法推到微控制器[cite:1](#cite-1)[cite:2](#cite-2)[cite:22](#cite-22)[cite:23](#cite-23)[cite:24](#cite-24)。这一阶段的遗产是“伪量化训练 + 整数推理”范式与“模型—系统协同设计”方法论。

第二阶段（2021–2023）是“Transformer 压缩方法爆发”阶段：LLM.int8() 发现激活离群值，GPTQ、SmoothQuant、AWQ 把 4-bit 权重量化与 8-bit 激活量化做成可用工具，SparseGPT、Wanda、LLM-Pruner、Sheared LLaMA、MiniLLM 把剪枝与蒸馏扩展到十亿级模型，KIVI 等工作开始压缩 KV cache[cite:4](#cite-4)[cite:5](#cite-5)[cite:6](#cite-6)[cite:7](#cite-7)[cite:16](#cite-16)[cite:17](#cite-17)[cite:18](#cite-18)[cite:19](#cite-19)[cite:21](#cite-21)[cite:14](#cite-14)。这一阶段的特点是“学术方法领先于端侧硬件”，分组量化与 NPU 原生格式的矛盾开始显现。

第三阶段（2024–2025 上半年）是“端侧模型与工具链成型”阶段：Llama 3.2、Gemma 2/3、Phi-3、Qwen3、SmolLM2、MiniCPM 形成 0.5B–4B 的端侧模型谱系[cite:48](#cite-48)[cite:44](#cite-44)[cite:45](#cite-45)[cite:49](#cite-49)[cite:50](#cite-50)[cite:51](#cite-51)[cite:53](#cite-53)；llama.cpp、ExecuTorch、MLC-LLM、ONNX Runtime GenAI 与各厂商 SDK 形成完整工具链[cite:58](#cite-58)[cite:63](#cite-63)[cite:61](#cite-61)[cite:60](#cite-60)[cite:64](#cite-64)；Apple 端侧约 3B 模型与 Private Cloud Compute 确立端云两级架构[cite:56](#cite-56)[cite:82](#cite-82)；llm.npu、PowerInfer-2、EdgeMoE 等系统工作证明手机与边缘设备可以运行十亿级模型[cite:32](#cite-32)[cite:30](#cite-30)[cite:31](#cite-31)。

第四阶段（2025 下半年–2026）是“QAT 常态化、极限内存与端侧智能体”阶段：Gemma 3/4 与 Apple 模型把 QAT 作为正式发布格式[cite:85](#cite-85)[cite:86](#cite-86)[cite:56](#cite-56)；Gemma 3n 与 LFM2.5 把可用内存压到 1–2 GB 级[cite:84](#cite-84)[cite:108](#cite-108)；平台侧把 30B MoE 与智能体作为旗舰卖点[cite:72](#cite-72)[cite:77](#cite-77)；Google、Apple、微软把 LLM 推理纳入操作系统服务[cite:88](#cite-88)[cite:83](#cite-83)[cite:95](#cite-95)。这一阶段的核心矛盾从“能否跑”转为“能否在功耗、内存与可复现性约束下稳定提供体验”[cite:38](#cite-38)[cite:102](#cite-102)。

第五阶段（2027 年及以后）的形态尚不明朗，但可以从 2026 年的技术信号作三点判断。其一是“超低比特常态化”：随着高通、联发科把 INT4/INT2 与 BitNet 1.58-bit 纳入平台能力，以及 MixFold、TileFuse 一类格式与微内核协同工作出现，2-bit 与混合 2/3/4-bit 可能从研究走向部分量产模型[cite:75](#cite-75)[cite:39](#cite-39)[cite:40](#cite-40)[cite:11](#cite-11)。其二是“模型架构为端侧重写”：MatFormer 式弹性结构、逐层嵌入、KV 共享与局部/全局注意力配比将成为小模型标配，压缩从后处理变成架构设计的一部分[cite:84](#cite-84)[cite:56](#cite-56)[cite:45](#cite-45)。其三是“智能体与端云协同成为主负载”：单轮问答的优化空间逐渐收窄，多步工具调用、长会话与隐私敏感任务将决定端侧模型与云服务的分工边界[cite:72](#cite-72)[cite:82](#cite-82)[cite:83](#cite-83)。

### 9.2 技术路线判断：量化、稀疏、蒸馏与架构协同

量化仍将是端侧压缩的主轴，但重点从“算法精度”转向“硬件对齐”。W4A16 在 2024–2026 年是手机 NPU 运行 3B–8B 模型的主流格式，其优势是精度损失小且直接减半权重带宽[cite:65](#cite-65)[cite:66](#cite-66)；随着 NPU 原生支持 INT4 与更低比特，W4A8、W4A4 与子 4-bit 将逐步进入量产，但其收益取决于矩阵单元是否原生支持对应位宽、是否需要向量单元转换以及分组粒度是否对齐硬件 tile[cite:39](#cite-39)[cite:40](#cite-40)[cite:13](#cite-13)。QAT 的普及会加速这一进程：当模型厂商在训练阶段就按目标引擎位宽做量化感知训练时，PTQ 的敏感度分析与混合精度回退可以被大幅简化[cite:74](#cite-74)[cite:64](#cite-64)[cite:37](#cite-37)。Gemma 4 的移动专用 QAT 格式与 Apple 的 2-bit QAT 是这一趋势的先行样本[cite:86](#cite-86)[cite:56](#cite-56)。

剪枝与稀疏在端侧的落地将更多以“结构化”形式出现。非结构化稀疏在通用 NPU 上难以转化为延迟收益，SparseGPT 与 Wanda 更多作为重要性分析与结构化剪枝的依据[cite:16](#cite-16)[cite:17](#cite-17)[cite:32](#cite-32)。深度剪枝与宽度剪枝结合蒸馏的 Minitron 式流水线，仍将是大厂从大模型派生小模型的高效方式[cite:20](#cite-20)；与之互补的是从零训练的高质量小模型路线（Phi、Qwen 小尺寸、SmolLM、MiniCPM），两条路线会在“蒸馏 + 高质量数据 + QAT”处汇合[cite:49](#cite-49)[cite:50](#cite-50)[cite:51](#cite-51)[cite:53](#cite-53)。MoE 在端侧的可行性取决于专家放置与稀疏激活比例，EdgeMoE 式的外部存储缓存与预测预取仍是关键技术[cite:31](#cite-31)，而 30B MoE 在手机上的普及速度将取决于内存容量增长与专家路由效率[cite:72](#cite-72)[cite:77](#cite-77)。

低秩方法将从“训练加速工具”扩展为“端侧个性化基础设施”。LoRA 与 QLoRA 让端侧模型能够以小型适配器扩展任务能力[cite:15](#cite-15)[cite:8](#cite-8)，Apple 的 Foundation Models framework 已把 LoRA 适配器微调作为公开接口[cite:83](#cite-83)，Orion 展示的“适配器作为输入”机制则让 ANE 上的适配器热切换无需重新编译[cite:42](#cite-42)。在隐私与个性化需求推动下，未来端侧可能出现“共享基座 + 用户私有适配器 + 本地数据”的组合形态[cite:83](#cite-83)[cite:97](#cite-97)。

### 9.3 工具链与产业格局判断

工具链将沿着“通用前端 + 厂商后端”的方向继续收敛。llama.cpp 与 GGUF 在社区侧的优势短期难以被替代，ExecuTorch、LiteRT-LM、ONNX Runtime GenAI 则在“可移植性 + 厂商 delegate”上形成互补[cite:58](#cite-58)[cite:63](#cite-63)[cite:88](#cite-88)[cite:60](#cite-60)。竞争焦点将从“支持多少模型”转向“能否自动完成量化、图切分、异构调度与性能回归”，即从手工适配走向可复现的部署流水线[cite:64](#cite-64)[cite:62](#cite-62)[cite:102](#cite-102)。对芯片厂商而言，提供成熟的开源框架后端与 QAT 工具，比单独维护封闭 SDK 更能扩大生态[cite:74](#cite-74)[cite:63](#cite-63)[cite:101](#cite-101)。

产业格局上，垂直整合（Apple）、芯片加模型库（高通、联发科）、操作系统加通用运行时（Google、微软）与开源生态（Meta、阿里、Hugging Face 与社区工具）四条路线将长期并存[cite:56](#cite-56)[cite:65](#cite-65)[cite:88](#cite-88)[cite:48](#cite-48)[cite:52](#cite-52)。中国厂商在边缘 SoC 与端侧工具链（瑞芯微 RKNN/RKLLM）、昇腾推理套件（MindIE）、以及小尺寸模型（Qwen、MiniCPM）上形成了较完整的组合，并通过开源模型与工具链向海外开发者渗透[cite:62](#cite-62)[cite:99](#cite-99)[cite:50](#cite-50)[cite:54](#cite-54)。与此同时，智能体负载使端侧与云端的边界更加动态，端云协同、隐私计算与可审计的数据流将成为产品差异化的新来源[cite:82](#cite-82)[cite:83](#cite-83)[cite:97](#cite-97)。

### 9.4 风险、指标与建议观察点

对端侧部署的评估，应重点关注四类风险。其一是指标风险：以 TOPS 或平台合并算力代替端到端体验，容易高估 NPU 在解码阶段的作用[cite:109](#cite-109)[cite:38](#cite-38)。其二是精度风险：极低比特与极限内存压缩可能在小众语言、长尾知识与多步推理上造成难以从平均值看出的退化，Gemma 3 与 Gemma 4 的 QAT 检查点仍需要逐任务评估[cite:45](#cite-45)[cite:86](#cite-86)。其三是安全与隐私风险：端侧权重可被提取、智能体访问私有上下文、端云跨边界传输都需要额外的威胁建模[cite:82](#cite-82)[cite:42](#cite-42)。其四是生态风险：格式与后端碎片化导致重复适配成本高企，基准体系滞后使选型缺乏公信力[cite:32](#cite-32)[cite:103](#cite-103)[cite:110](#cite-110)。

建议后续观察三类信号：一看 2027 年新一代移动平台是否把 INT2/子 4-bit、共享内存扩容与 MoE 支持从“宣称”变为大规模第三方模型库的默认格式[cite:72](#cite-72)[cite:77](#cite-77)[cite:39](#cite-39)；二看 MLPerf Mobile 与 MLPerf Client 是否把多步智能体、长会话与功耗纳入标准测试，并扩大 NPU 加速的模型与芯片覆盖[cite:103](#cite-103)[cite:102](#cite-102)；三看操作系统级模型服务（Foundation Models framework、AICore、Windows AI API）是否形成开发者规模效应，从而推动端侧模型从系统功能走向第三方应用生态[cite:83](#cite-83)[cite:88](#cite-88)[cite:96](#cite-96)[cite:97](#cite-97)。若这三类信号同时出现，端侧大模型将从“补充性推理路径”转变为计算体系中的常驻层级，模型压缩与 NPU 设计也将进入更紧密的协同演化阶段[cite:72](#cite-72)[cite:56](#cite-56)[cite:38](#cite-38)。

## 十、来源

<a id="cite-1"></a>[cite:1] Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding — https://arxiv.org/abs/1510.00149

<a id="cite-2"></a>[cite:2] Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference — https://arxiv.org/abs/1712.05877

<a id="cite-3"></a>[cite:3] A Survey of Quantization Methods for Efficient Neural Network Inference — https://arxiv.org/abs/2103.13630

<a id="cite-4"></a>[cite:4] LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale — https://arxiv.org/abs/2208.07339

<a id="cite-5"></a>[cite:5] GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers — https://arxiv.org/abs/2210.17323

<a id="cite-6"></a>[cite:6] SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models — https://arxiv.org/abs/2211.10438

<a id="cite-7"></a>[cite:7] AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration — https://arxiv.org/abs/2306.00978

<a id="cite-8"></a>[cite:8] QLoRA: Efficient Finetuning of Quantized LLMs — https://arxiv.org/abs/2305.14314

<a id="cite-9"></a>[cite:9] LLM-QAT: Data-Free Quantization Aware Training for Large Language Models — https://arxiv.org/abs/2305.17888

<a id="cite-10"></a>[cite:10] EfficientQAT: Efficient Quantization-Aware Training for Large Language Models — https://arxiv.org/abs/2407.11062

<a id="cite-11"></a>[cite:11] The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits — https://arxiv.org/abs/2402.17764

<a id="cite-12"></a>[cite:12] QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving — https://arxiv.org/abs/2405.04532

<a id="cite-13"></a>[cite:13] Atom: Low-bit Quantization for Efficient and Accurate LLM Serving — https://arxiv.org/abs/2310.19102

<a id="cite-14"></a>[cite:14] KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache — https://arxiv.org/abs/2402.02750

<a id="cite-15"></a>[cite:15] LoRA: Low-Rank Adaptation of Large Language Models — https://arxiv.org/abs/2106.09685

<a id="cite-16"></a>[cite:16] SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot — https://arxiv.org/abs/2301.00774

<a id="cite-17"></a>[cite:17] A Simple and Effective Pruning Approach for Large Language Models — https://arxiv.org/abs/2306.11695

<a id="cite-18"></a>[cite:18] LLM-Pruner: On the Structural Pruning of Large Language Models — https://arxiv.org/abs/2305.11627

<a id="cite-19"></a>[cite:19] Sheared LLaMA: Accelerating Language Model Pre-training via Structured Pruning — https://arxiv.org/abs/2310.06694

<a id="cite-20"></a>[cite:20] LLM Pruning and Distillation in Practice: The Minitron Approach — https://arxiv.org/abs/2408.11796

<a id="cite-21"></a>[cite:21] MiniLLM: On-Policy Distillation of Large Language Models — https://arxiv.org/abs/2306.08543

<a id="cite-22"></a>[cite:22] MnasNet: Platform-Aware Neural Architecture Search for Mobile — https://arxiv.org/abs/1807.11626

<a id="cite-23"></a>[cite:23] Once-for-All: Train One Network and Specialize it for Efficient Deployment — https://arxiv.org/abs/1908.09791

<a id="cite-24"></a>[cite:24] MCUNet: Tiny Deep Learning on IoT Devices — https://arxiv.org/abs/2007.10319

<a id="cite-25"></a>[cite:25] DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter — https://arxiv.org/abs/1910.01108

<a id="cite-26"></a>[cite:26] Fast Inference from Transformers via Speculative Decoding — https://arxiv.org/abs/2211.17192

<a id="cite-27"></a>[cite:27] Accelerating Large Language Model Decoding with Speculative Sampling — https://arxiv.org/abs/2302.01318

<a id="cite-28"></a>[cite:28] Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads — https://arxiv.org/abs/2401.10774

<a id="cite-29"></a>[cite:29] PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU — https://arxiv.org/abs/2312.12456

<a id="cite-30"></a>[cite:30] PowerInfer-2: Fast Large Language Model Inference on a Smartphone — https://arxiv.org/abs/2406.06282

<a id="cite-31"></a>[cite:31] EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices — https://arxiv.org/abs/2308.14352

<a id="cite-32"></a>[cite:32] Fast On-device LLM Inference with NPUs — https://arxiv.org/abs/2407.05858

<a id="cite-33"></a>[cite:33] Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference — https://arxiv.org/abs/2501.14794

<a id="cite-34"></a>[cite:34] Accelerating Mobile Language Model via Speculative Decoding and NPU-Coordinated Execution — https://arxiv.org/abs/2510.15312

<a id="cite-35"></a>[cite:35] Cambricon-LLM: A Chiplet-Based Hybrid Architecture for On-Device Inference of 70B LLM — https://arxiv.org/abs/2409.15654

<a id="cite-36"></a>[cite:36] Large Language Model Inference Acceleration: A Comprehensive Hardware Perspective — https://arxiv.org/abs/2410.04466

<a id="cite-37"></a>[cite:37] TorchAO: PyTorch-Native Training-to-Serving Model Optimization — https://arxiv.org/abs/2507.16099

<a id="cite-38"></a>[cite:38] Is Your NPU Ready for LLMs? Dissecting the Hidden Efficiency Bottlenecks in Mobile LLM Inference — https://arxiv.org/abs/2607.05475

<a id="cite-39"></a>[cite:39] MixFold: Sub-4-Bit Mixed-Precision LLM Inference via Output-Channel Grouping on Mobile NPUs — https://arxiv.org/abs/2611.26976

<a id="cite-40"></a>[cite:40] TileFuse: A Fused Mixed-Precision Kernel Library for Efficient Quantized LLM Inference on AMD NPUs — https://arxiv.org/abs/2606.11357

<a id="cite-41"></a>[cite:41] EdgeFlow: Fast Cold Starts for LLMs on Mobile Devices — https://arxiv.org/abs/2604.09083

<a id="cite-42"></a>[cite:42] Orion: Characterizing and Programming Apple's Neural Engine for LLM Training and Inference — https://arxiv.org/abs/2603.06728

<a id="cite-43"></a>[cite:43] Which Quantization Should I Use? A Unified Evaluation of llama.cpp Quantization on Llama-3.1-8B-Instruct — https://arxiv.org/abs/2601.14277

<a id="cite-44"></a>[cite:44] Gemma 2: Improving Open Language Models at a Practical Size — https://arxiv.org/abs/2408.00118

<a id="cite-45"></a>[cite:45] Gemma 3 Technical Report — https://arxiv.org/abs/2503.19786

<a id="cite-46"></a>[cite:46] Gemma 4 Technical Report — https://arxiv.org/abs/2607.02770

<a id="cite-47"></a>[cite:47] The Llama 3 Herd of Models — https://arxiv.org/abs/2407.21783

<a id="cite-48"></a>[cite:48] Llama 3.2: Revolutionizing edge AI and vision with open, customizable models — https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/

<a id="cite-49"></a>[cite:49] Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone — https://arxiv.org/abs/2404.14219

<a id="cite-50"></a>[cite:50] Qwen3 Technical Report — https://arxiv.org/abs/2505.09388

<a id="cite-51"></a>[cite:51] SmolLM2: When Smol Goes Big - Data-Centric Training of a Small Language Model — https://arxiv.org/abs/2502.02737

<a id="cite-52"></a>[cite:52] SmolLM3: smol, multilingual, long-context reasoner — https://huggingface.co/blog/smollm3

<a id="cite-53"></a>[cite:53] MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies — https://arxiv.org/abs/2404.06395

<a id="cite-54"></a>[cite:54] MiniCPM-V 多模态系列文档 — https://openbmb.cn/docs/guides/minicpm-v

<a id="cite-55"></a>[cite:55] Apple Intelligence Foundation Language Models — https://arxiv.org/abs/2407.21075

<a id="cite-56"></a>[cite:56] Apple Intelligence Foundation Language Models Tech Report 2025 — https://arxiv.org/abs/2507.13575

<a id="cite-57"></a>[cite:57] MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases — https://arxiv.org/abs/2402.14905

<a id="cite-58"></a>[cite:58] llama.cpp: LLM inference in C/C++ — https://github.com/ggml-org/llama.cpp

<a id="cite-59"></a>[cite:59] ExecuTorch: PyTorch-native AI inference from phones and laptops to microcontrollers — https://github.com/pytorch/executorch

<a id="cite-60"></a>[cite:60] ONNX Runtime GenAI: Run generative AI models with ONNX Runtime — https://github.com/microsoft/onnxruntime-genai

<a id="cite-61"></a>[cite:61] MLC-LLM: Universal deployment engine for LLMs with ML compilation — https://github.com/mlc-ai/mlc-llm

<a id="cite-62"></a>[cite:62] RKLLM: Deploy LLM models to Rockchip NPU platforms — https://github.com/airockchip/rknn-llm

<a id="cite-63"></a>[cite:63] Introducing ExecuTorch 1.0: Powering the next generation of edge AI — https://pytorch.org/blog/introducing-executorch-1-0/

<a id="cite-64"></a>[cite:64] Qualcomm AI Engine Backend: ExecuTorch documentation — https://docs.pytorch.org/executorch/1.0/android-qualcomm.html

<a id="cite-65"></a>[cite:65] Llama-v3.2-3B-Instruct: Qualcomm AI Hub — https://aihub.qualcomm.com/mobile/models/llama_v3_2_3b_instruct

<a id="cite-66"></a>[cite:66] Llama-v3.1-8B-Instruct: Qualcomm AI Hub — https://aihub.qualcomm.com/compute/models/llama_v3_1_8b_instruct

<a id="cite-67"></a>[cite:67] Llama-v3.2-3B-Instruct-SSD: Qualcomm AI Hub — https://aihub.qualcomm.com/models/llama_v3_2_3b_instruct_ssd

<a id="cite-68"></a>[cite:68] Unlocking on-device generative AI with an NPU and heterogeneous computing — https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Unlocking-on-device-generative-AI-with-an-NPU-and-heterogeneous-computing.pdf

<a id="cite-69"></a>[cite:69] Mobile AI Solutions: On-Device AI Benefits — https://www.qualcomm.com/smartphones/features/mobile-ai

<a id="cite-70"></a>[cite:70] Snapdragon 8 Gen 3 Mobile Platform Product Brief — https://docs.qualcomm.com/bundle/publicresource/87-71408-1_REV_G_Snapdragon_8_gen_3_Mobile_Platform_Product_Brief.pdf

<a id="cite-71"></a>[cite:71] Snapdragon Summit AI Highlights: A look at the future of on-device AI — https://www.qualcomm.com/news/onq/2024/10/snapdragon-summit-ai-highlights-a-look-at-the-future-of-on-device-ai

<a id="cite-72"></a>[cite:72] 高通携手合作伙伴基于第六代骁龙8超级至尊版移动平台端侧落地MoE模型 — https://www.qualcomm.cn/news/releases/2026/09/releases-2026-09-22-2

<a id="cite-73"></a>[cite:73] Boosting Llama models performance on mobile CPUs with Qualcomm Matrix Extension — https://www.qualcomm.com/developer/blog/2026/04/llama-models-acceleration-on-cpu-qmx

<a id="cite-74"></a>[cite:74] Exploring AIMET's Quantization-aware Training Functionality — https://www.qualcomm.com/developer/blog/2022/02/exploring-aimet-s-quantization-aware-training-functionality

<a id="cite-75"></a>[cite:75] MediaTek Dimensity 9500 Unleashes Best-in-Class Performance, AI Experiences, and Power Efficiency — https://www.mediatek.com/press-room/mediatek-dimensity-9500-unleashes-best-in-class-performance-ai-experiences-and-power-efficiency-for-the-next-generation-of-mobile-devices

<a id="cite-76"></a>[cite:76] MediaTek Dimensity 9400: Flagship 5G Chipset for AI Agents — https://www.mediatek.com/products/smartphones/mediatek-dimensity-9400

<a id="cite-77"></a>[cite:77] MediaTek Dimensity 9600 Pro Sets New Standard for Flagship Smartphone Chips — https://www.mediatek.com/press-room/mediatek-dimensity-9600-pro-sets-new-standard-for-flagship-smartphone-chips

<a id="cite-78"></a>[cite:78] Unleash Next-Gen AI on MediaTek NPUs with Microsoft's Phi-4-mini Models — https://www.mediatek.com/tek-talk-blogs/unleash-next-gen-ai-on-mediatek-npus-with-microsofts-phi-4-mini-models

<a id="cite-79"></a>[cite:79] Apple 发布 M4 芯片 — https://www.apple.com.cn/newsroom/2024/05/apple-introduces-m4-chip/

<a id="cite-80"></a>[cite:80] Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU — https://machinelearning.apple.com/research/exploring-llms-mlx-m5

<a id="cite-81"></a>[cite:81] Updates to Apple's On-Device and Server Foundation Language Models — https://machinelearning.apple.com/research/apple-foundation-models-2025-updates

<a id="cite-82"></a>[cite:82] Apple 凭借全平台更新，巩固隐私保护领先地位 — https://www.apple.com.cn/newsroom/2024/06/apple-extends-its-privacy-leadership-with-new-updates-across-its-platforms/

<a id="cite-83"></a>[cite:83] Meet the Foundation Models framework: WWDC25 — https://developer.apple.com/videos/play/wwdc2025/286/

<a id="cite-84"></a>[cite:84] Gemma 3n Introduces Novel Techniques for Enhanced Mobile AI Inference — https://www.infoq.com/news/2025/07/gemma-3n-architecture/

<a id="cite-85"></a>[cite:85] Gemma 3 QAT Models: Bringing state-of-the-Art AI to consumer GPUs — https://googledevelopers.blogspot.com.au/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/

<a id="cite-86"></a>[cite:86] Gemma 4 with quantization-aware training: Optimizing model compression for mobile and laptop efficiency — https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/

<a id="cite-87"></a>[cite:87] New Gemini feature and model updates for Pixels, smartphones — https://blog.google/products-and-platforms/products/gemini/gemini-nano-pixel-10-updates/

<a id="cite-88"></a>[cite:88] Upgrading from TensorFlow Lite to LiteRT for faster, smaller, more capable apps — https://blog.tensorflow.org/2026/12/upgrading-from-tensorflow-lite-to.html

<a id="cite-89"></a>[cite:89] Run LLMs on-device with LiteRT-LM: Google AI Edge — https://ai.google.dev/edge/litert-lm

<a id="cite-90"></a>[cite:90] LLM Inference guide: Google AI Edge MediaPipe — https://developers.google.cn/mediapipe/solutions/genai/llm_inference

<a id="cite-91"></a>[cite:91] Run SLMs on Snapdragon devices with NPUs: ONNX Runtime — https://onnxruntime.ai/docs/genai/tutorials/snapdragon.html

<a id="cite-92"></a>[cite:92] Lunar Lake（英特尔 Core Ultra 处理器系列 2）笔记本电脑处理器概述 — https://www.intel.cn/content/www/cn/zh/support/articles/000099574/processors/intel-core-ultra-processors.html

<a id="cite-93"></a>[cite:93] Introducing NVIDIA Jetson Thor, the Ultimate Platform for Physical AI — https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai

<a id="cite-94"></a>[cite:94] Unlocking Peak AI Performance with MLPerf Client on AMD Ryzen AI Processors — https://www.amd.com/en/developer/resources/technical-articles/2025/unlocking-peak-ai-performance-with-mlperf-client-on-ryzen-ai-.html

<a id="cite-95"></a>[cite:95] Advancing Windows for AI development: New platform capabilities and tools introduced at Build 2025 — https://blogs.windows.com/windowsdeveloper/2025/05/19/advancing-windows-for-ai-development-new-platform-capabilities-and-tools-introduced-at-build-2025/

<a id="cite-96"></a>[cite:96] What are Windows AI APIs? — https://learn.microsoft.com/en-us/windows/ai/apis/

<a id="cite-97"></a>[cite:97] What is Foundry Local? — https://learn.microsoft.com/en-us/azure/foundry-local/what-is-foundry-local

<a id="cite-98"></a>[cite:98] Rockchip RK3588 产品规格 — https://www.rock-chips.com/a/cn/product/RK35xilie/2022/0926/1656.html

<a id="cite-99"></a>[cite:99] MindIE: 昇腾推理加速套件 — https://www.hiascend.com/zh/developer/ascendhub/detail/mindie

<a id="cite-100"></a>[cite:100] Arm Ethos NPUs: Ethos-U85 — https://www.arm.com/products/silicon-ip-cpu?families=ethos+npus

<a id="cite-101"></a>[cite:101] Arm KleidiAI matmul micro-kernel overview — https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/kai_sme2_matmul_ukernel_explained/kai_matmul_kernel_overview/

<a id="cite-102"></a>[cite:102] MLCommons Releases MLPerf Client v1.6 with Performance Optimizations and Enhanced User Experience — https://mlcommons.org/2026/04/mlperf-client-v1-6/

<a id="cite-103"></a>[cite:103] MLCommons Releases MLPerf Mobile v6.0 with New Generative AI Benchmarks for On-Device LLMs — https://mlcommons.org/2026/06/mlperf-mobile-v6/

<a id="cite-104"></a>[cite:104] Benchmark MLPerf Inference: Tiny — https://mlcommons.org/benchmarks/inference-tiny/

<a id="cite-105"></a>[cite:105] Geekbench AI Workloads — https://www.geekbench.com/doc/geekbench-ai-workloads.pdf

<a id="cite-106"></a>[cite:106] AI Benchmarks: Geekbench AI results — https://browser.geekbench.com/ai-benchmarks

<a id="cite-107"></a>[cite:107] AI-Benchmark: Ranking of processors — https://ai-benchmark.com/ranking_processors

<a id="cite-108"></a>[cite:108] LFM2.5-1.2B-Thinking: On-Device Reasoning Under 1GB — https://www.liquid.ai/blog/lfm2-5-1-2b-thinking-on-device-reasoning-under-1gb

<a id="cite-109"></a>[cite:109] NPU装机潮下，一般用户真的有用吗 — https://www.eet-china.com/mp/a540285.html

<a id="cite-110"></a>[cite:110] HoliBench: A Cross-Platform Benchmarking and Deployment Toolkit for Foundation Models in CPS-IoT Applications — https://arxiv.org/abs/2609.12412
