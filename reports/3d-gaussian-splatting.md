# 3D 高斯泼溅（3DGS）领域发展脉络调研报告

## 摘要

- 3D Gaussian Splatting（3DGS，三维高斯泼溅）由 Inria 与马普 Informatik 研究所的 Kerbl、Kopanas、Leimkühler 与 Drettakis 提出，2023 年 8 月公开论文与代码，获 SIGGRAPH 2023 最佳论文奖。其核心是用百万级各向异性 3D 高斯显式表示场景，并以可见性感知的可微分分块光栅化实现 1080p 实时渲染；论文报告渲染速度不低于 30fps，项目页报告可达 100fps 以上。[cite:1](#cite-1)[cite:2](#cite-2)[cite:3](#cite-3)[cite:5](#cite-5)
- 技术前提包括体渲染中的泼溅方法（Westover 1990、EWA splatting 2001）、NeRF（2020）与 Instant-NGP（2022）。3DGS 把显式椭球原语、自适应密度控制与 GPU 光栅化合并为端到端可优化系统，绕开了 NeRF 沿光线逐点采样与 MLP 推理的高成本，同时保留可编辑性与实时性。[cite:1](#cite-1)[cite:5](#cite-5)[cite:13](#cite-13)[cite:14](#cite-14)[cite:15](#cite-15)
- 原始实现虽公开代码，但采用 Inria 与 MPII 的非商业研究许可，并非常规 OSI 认证的开源许可，商业使用需另行授权；这一限制刺激了社区替代实现与更宽松许可生态的发展。[cite:6](#cite-6)[cite:7](#cite-7)[cite:8](#cite-8)
- 2023 年下半年至 2024 年是方向的爆发与分化期：表面重建（SuGaR、2DGS、GOF、Mip-Splatting）、压缩加速（LightGaussian、EAGLES、3DGS.zip）、动态与 4D（Dynamic 3D Gaussians、4DGS、Deformable 3DGS、Street Gaussians）、大场景（Scaffold-GS、Octree-GS、Hierarchical 3DGS）、前馈泛化（pixelSplat、MVSplat、GS-LRM、LGM）与 SLAM（SplaTAM、monoGS）几乎同时展开。[cite:10](#cite-10)[cite:12](#cite-12)[cite:13](#cite-13)[cite:17](#cite-17)[cite:19](#cite-19)[cite:20](#cite-20)[cite:23](#cite-23)[cite:25](#cite-25)[cite:27](#cite-27)[cite:29](#cite-29)[cite:31](#cite-31)[cite:32](#cite-32)[cite:33](#cite-33)[cite:34](#cite-34)
- 2025 年，3DGS 从“新表示”转向“基础设施”与“世界模型组件”。Kerbl 在 2025 年 10 月的回顾中把资源受限训练、动态 4D、数学基础、VR 部署与即时前馈重建列为五条主线；代表性进展包括 VRSplat 的 72+fps 立体 VR、VR-Splatting 的 90Hz 注视点渲染、GS-LRM 约 0.23 秒的前馈重建、NVIDIA Omniverse NuRec 的工业仿真集成、Gaussian World Model 的机器人操作建模与 SceneSplat++ 语言高斯基准。[cite:13](#cite-13)[cite:36](#cite-36)[cite:46](#cite-46)[cite:59](#cite-59)[cite:60](#cite-60)
- 2026 年的标志性事件是标准化与平台化：Khronos 的 glTF 扩展 KHR_gaussian_splatting 于 2026 年 2 月推出候选版本，9 月 3 日在 glTF 注册表中达到“Complete, Ratified”状态；Cesium 把高斯泼溅接入 3D Tiles 层次细节与 SPZ 压缩，Apple RealityKit 在 iOS、macOS、visionOS 27 中加入原生 GaussianSplatComponent，Three.js 提供基于 WebGPU 的 glTF 高斯加载器，X3D 4.1 草案也纳入高斯泼溅组件。[cite:49](#cite-49)[cite:50](#cite-50)[cite:51](#cite-51)[cite:54](#cite-54)[cite:57](#cite-57)[cite:58](#cite-58)
- 2026 年的研究焦点转向 token 化与基础模型、物理与反射建模以及评测反思：ZipSplat、TokenGS 用场景 token 预测高斯，PhysGM 做前馈 4D 物理合成，RT-Splatting 联合建模反射与透射，Neural Gabor Splatting 处理高频表面，X-GS 把 3DGS 接入视觉语言模型的空间推理；与此同时，“Mind the Gap”指出标准 3DGS 评测主要测量近轨迹插值，“From Splats to Silicon”指出压缩模型未必更快、瓶颈已转向更新与内存传输。[cite:21](#cite-21)[cite:22](#cite-22)[cite:37](#cite-37)[cite:38](#cite-38)[cite:41](#cite-41)[cite:42](#cite-42)[cite:43](#cite-43)[cite:45](#cite-45)
- 核心判断：3DGS 已从“更快的 NeRF 替代品”演化为连接三维重建、生成式 3D、机器人仿真、自动驾驶与空间智能的显式三维基础设施；但非商业许可遗产、存储与带宽开销、几何精度、稀疏视角泛化与评测可信度仍是其主要约束。[cite:7](#cite-7)[cite:37](#cite-37)[cite:38](#cite-38)[cite:52](#cite-52)

---

## 技术演进图谱（Mermaid）

3DGS 的演进按五个阶段展开：泼溅与神经辐射场前史（1990–2022）、诞生与开源（2023）、爆发与分化（2024）、基础设施与世界模型（2025）、标准化与平台化（2026）。图中节点以“年份 · 名称 + 一句定位”标注，按关键论文、关键模型或系统、关键技术报告或评测、里程碑事件四类着色，箭头表示继承、修正、融合与回流关系。演进的主动力是实时渲染质量、存储开销与几何正确性之间的持续权衡，以及从逐场景优化走向前馈基础模型、世界模型与互操作标准的生态扩展。

> 图例：蓝色 = 关键论文｜绿色 = 关键模型或系统｜橙色 = 关键技术报告、规范或评测｜粉色 = 里程碑事件。

```mermaid
flowchart LR
  subgraph SG1["1990–2022 · 泼溅与神经辐射场前史"]
    direction TB
    A["1990 · Westover 泼溅渲染<br/>体渲染引入泼溅 · 泼溅谱系起点"]:::paper
    B["2001 · EWA Splatting<br/>椭球高斯各向异性投影与滤波框架"]:::paper
    C["2020 · NeRF<br/>隐式辐射场新视角合成 · ECCV 2020 最佳论文荣誉提名"]:::paper
    D["2022 · Instant-NGP<br/>多分辨率哈希编码 · 训练压缩至数分钟"]:::paper
  end
  subgraph SG2["2023 · 诞生与开源"]
    direction TB
    E["2023 · 3D Gaussian Splatting<br/>各向异性 3D 高斯 + 可微光栅化 · SIGGRAPH 2023 最佳论文"]:::paper
    F["2023 · graphdeco-inria 官方代码仓库<br/>PyTorch 与 CUDA 实现 · 非商业研究许可"]:::model
    G["2023 · Mip-Splatting<br/>三维平滑与二维 Mip 滤波 · CVPR 2024 抗锯齿"]:::paper
    M1(["2023 · 里程碑：SIGGRAPH 2023 最佳论文与代码公开<br/>显式辐射场进入实时时代"]):::milestone
  end
  subgraph SG3["2024 · 爆发与分化"]
    direction TB
    H["2024 · 2DGS<br/>有向 2D 高斯圆盘 · SIGGRAPH 2024 表面重建基线"]:::paper
    I["2024 · Scaffold-GS<br/>稀疏体素锚点生成神经高斯 · 大场景"]:::paper
    J["2024 · LightGaussian<br/>剪枝、蒸馏与量化 · 15 倍压缩 · NeurIPS 2024"]:::paper
    K["2024 · 4DGS 与 Deformable 3D Gaussians<br/>动态新视角合成推向实时 · CVPR 2024"]:::paper
    L["2024 · GS-LRM<br/>多视角 Transformer 前馈 · 单卡约 0.23 秒重建"]:::paper
  end
  subgraph SG4["2025 · 基础设施与世界模型"]
    direction TB
    M["2025 · VRSplat<br/>立体 VR 光栅化 · 72+fps"]:::model
    N["2025 · SceneSplat++<br/>语言高斯 1,060 场景基准与数据集"]:::report
    O["2025 · NVIDIA Omniverse NuRec<br/>光线追踪 3DGS 重建 · 接入 Isaac Sim 与 CARLA"]:::model
    P["2025 · VGGT<br/>前馈三维几何基础模型 · CVPR 2025 最佳论文"]:::paper
    M2(["2025 · 里程碑：3DGS 进入工业仿真闭环<br/>高斯场景成为机器人训练与评估环境"]):::milestone
  end
  subgraph SG5["2026 · 标准化与平台化"]
    direction TB
    Q["2026 · KHR_gaussian_splatting<br/>Khronos glTF 2.0 高斯扩展规范"]:::report
    R["2026 · Apple RealityKit GaussianSplatComponent<br/>iOS、macOS、visionOS 27 原生渲染"]:::model
    S["2026 · ZipSplat<br/>多视角骨干 + 场景 token · 用更少高斯"]:::paper
    T["2026 · Mind the Gap<br/>标准评测主要测量近轨迹插值 · 评测反思"]:::report
    M3(["2026 · 里程碑：glTF 高斯扩展达到 Ratified 状态<br/>3DGS 从演示走向互操作资产格式"]):::milestone
  end
  A -->|"泼溅谱系"| B
  B -->|"投影近似"| E
  C -->|"加速路线"| D
  C -->|"辐射场范式"| E
  D -->|"实时化激励"| E
  E -->|"官方实现"| F
  E -->|"最佳论文与开源"| M1
  E -->|"抗锯齿修正"| G
  G -->|"回流官方管线"| F
  E -->|"表面重建"| H
  E -->|"锚点层次"| I
  E -->|"压缩加速"| J
  E -->|"动态 4D"| K
  E -->|"前馈泛化"| L
  E -->|"头显部署"| M
  E -->|"语义与语言"| N
  E -->|"工业仿真"| O
  O -->|"工业仿真闭环"| M2
  L -->|"前馈 token 化"| S
  I -->|"减少冗余原语"| S
  P -->|"多视角骨干"| S
  E -->|"格式标准化"| Q
  Q -->|"原生加载"| R
  Q -->|"批准生效"| M3
  E -->|"评测协议反思"| T
  S -->|"外推泛化待评"| T
  classDef paper fill:#e0e7ff,stroke:#1a56db,color:#1e293b
  classDef model fill:#d1fae5,stroke:#059669,color:#1e293b
  classDef report fill:#fef3c7,stroke:#d97706,color:#1e293b
  classDef milestone fill:#fce7f3,stroke:#db2777,color:#1e293b
```

```mermaid
timeline
  title 关键里程碑时间线
  1990 : Westover 泼溅渲染 : 体渲染泼溅成为领域谱系起点
  2001 : EWA Splatting : 确立椭球高斯投影与滤波框架
  2020 : NeRF : 开启隐式辐射场新视角合成范式
  2022 : Instant-NGP : 哈希编码把训练压缩到分钟级
  2023 : 3D Gaussian Splatting : 获 SIGGRAPH 最佳论文并开启实时时代
  2023 : graphdeco-inria 官方仓库 : 研究许可下迅速形成扩展生态
  2024 : 2DGS : 把高斯基元压成有向圆盘重建表面
  2024 : Scaffold-GS : 锚点与神经高斯支撑大场景渲染
  2024 : 4DGS 与 Deformable 3DGS : 动态新视角合成走向实时
  2025 : VRSplat : 立体 VR 光栅化达到 72+fps
  2025 : NVIDIA Omniverse NuRec : 3DGS 进入工业仿真与自动驾驶闭环
  2025 : VGGT : 前馈三维几何基础模型获 CVPR 最佳论文
  2026 : KHR_gaussian_splatting : glTF 正式接纳高斯泼溅格式
  2026 : ZipSplat 与 TokenGS : 场景 token 化压缩高斯数量
```

## 一、概念界定与研究范围

### 1.1 3DGS 的定义与组成

3DGS 是一种显式辐射场表示与可微分渲染方法。场景被表示为一组三维高斯原语，每个原语由中心位置（均值）、三维协方差矩阵、不透明度与视角相关的颜色（球谐系数）定义；协方差通过旋转四元数与缩放向量参数化以保证半正定。给定相机参数，每个 3D 高斯被投影为图像平面上的 2D 高斯“泼溅”，按深度排序后以 α 混合合成像素颜色。[cite:1](#cite-1)[cite:4](#cite-4)[cite:5](#cite-5)

训练从运动恢复结构（SfM，通常为 COLMAP）得到的稀疏点云初始化，优化过程在梯度下降与自适应密度控制之间交替：梯度较大的区域克隆或分裂高斯，不透明度接近零或尺寸异常的高斯被裁剪；训练完成后得到通常为 100 万至 500 万高斯的场景表示，可在 GPU 上实时渲染并可逐原语编辑。[cite:1](#cite-1)[cite:4](#cite-4)[cite:5](#cite-5)

### 1.2 与相邻技术路线的边界

与 NeRF 系隐式表示相比，3DGS 的关键差异在于“显式原语 + 光栅化”替代“隐式 MLP + 光线步进”。NeRF 把场景编码进多层感知机权重，渲染需沿每条光线采样大量点并查询网络，训练常以小时计、单帧渲染可达数十秒；3DGS 把场景存为可排序、可投影、可局部修改的显式图元，因此获得实时渲染、直接编辑与更短训练时间，代价是显式存储随场景复杂度与分辨率增长，且原论文的几何一致性弱于其光度一致性。[cite:1](#cite-1)[cite:5](#cite-5)[cite:14](#cite-14)

与传统网格、点云和面元渲染相比，3DGS 继承了泼溅渲染的投影与混合框架，同时把原语参数、外观与密度都交给梯度优化，因而在保持 GPU 光栅化效率的同时具备神经渲染的重建质量。[cite:1](#cite-1)[cite:13](#cite-13)

### 1.3 分析框架与阶段划分

为梳理发展脉络，以下从五条主线观察 3DGS 的演化：**表示**（原语形态与层次结构）、**渲染与优化**（光栅化、致密化、抗锯齿与可微性）、**时间**（静态到动态 4D 与流式）、**泛化**（逐场景优化到前馈基础模型）、**生态**（标准、引擎、硬件与许可）。阶段上划分为：

1. **前史阶段（1990s–2022）**：泼溅渲染、NeRF 与快速神经渲染，确立了“高质量新视角合成”的问题与技术组件。
2. **诞生与开源阶段（2023）**：3DGS 论文、SIGGRAPH 最佳论文、代码开放与首批扩展。
3. **爆发与分化阶段（2024）**：表面、动态、压缩、大场景、前馈、SLAM 等子方向形成，综述开始体系化。
4. **基础设施与世界模型阶段（2025）**：效率与部署、VR/移动、实时前馈、机器人与仿真、标准化前夜。
5. **标准化与平台化阶段（2026）**：glTF 扩展获批、引擎原生支持、评测反思与基础模型融合。

---

## 二、前史：从泼溅渲染到 NeRF（1990s–2022）

### 2.1 泼溅渲染的早期谱系

“Splatting”并非 3DGS 的发明。1990 年 Westover 把泼溅用于体渲染；2001 年 Zwicker 等提出 EWA（Elliptical Weighted Average）splatting，为椭球高斯的各向异性投影与滤波建立了数学框架，其核心结论是一个 3D 高斯投影到图像平面仍是 2D 高斯，可用闭式近似计算协方差变换。这一性质后来成为 3DGS 投影与可微光栅化的理论基石。[cite:5](#cite-5)[cite:13](#cite-13)

在 3DGS 之前，基于点的神经渲染已经出现。3DGS 论文明确把自身与 Kopanas 等 2021 年、Yifan 等 2019 年的 2D 点原语工作相联系，并采用 Zwicker 等 2001 年的投影近似；区别在于这些早期方法往往需要多视角立体（MVS）稠密点云或准确法线，而 3DGS 仅依赖 SfM 稀疏点云即可优化各向异性 3D 高斯，无需估计法线。[cite:1](#cite-1)

### 2.2 NeRF 时代（2020–2022）

2020 年，Mildenhall 等提出 NeRF，以多层感知机把五维输入（三维坐标加二维视角方向）映射为颜色与体密度，结合体渲染方程与位置编码实现照片级新视角合成，并获得 ECCV 2020 最佳论文荣誉提名。[cite:14](#cite-14) NeRF 确立了“从多视角照片优化连续辐射场”的范式，但其计算代价高昂：每个像素需要沿光线采样大量点并查询 MLP，1080p 单帧渲染在高配 GPU 上可能需要 30 秒或更久，单场景训练常需 12 至 48 小时。[cite:5](#cite-5)[cite:14](#cite-14)

2021–2022 年出现两条加速路线。第一条是更高效的场景编码与数据结构：Instant-NGP 用多分辨率哈希编码与小型 MLP、全融合 CUDA 内核，把训练压缩到数秒到数分钟，并在 1080p 上达到数十毫秒级渲染；Plenoxels 则用稀疏体素网格直接存储辐射场；Mip-NeRF 360 针对无界场景提出非线性参数化、在线蒸馏与畸变正则，把无界场景的均方误差相对 mip-NeRF 降低 57%，但训练时间仍可长达 48 小时。[cite:1](#cite-1)[cite:5](#cite-5)[cite:15](#cite-15)[cite:16](#cite-16)

第二条是显式点/面元与可微光栅化路线，即 3DGS 作者所在的 Inria GRAPHDECO 团队此前推进的方向。到 2023 年，NeRF 系方法在无界完整场景与 1080p 分辨率下仍无法达到实时显示帧率；Mip-NeRF 360 代表最高质量但训练极慢，快速方法则往往在质量或分辨率上妥协。这一“质量—速度—场景范围”三角矛盾，正是 3DGS 直接切入的空白。[cite:1](#cite-1)[cite:5](#cite-5)

---

## 三、2023：3DGS 的诞生与开源

### 3.1 论文、奖项与代码发布

2023 年 7 月 6 日，SIGGRAPH 公布 2023 年技术论文奖项，Kerbl、Kopanas、Leimkühler 与 Drettakis 的论文《3D Gaussian Splatting for Real-Time Radiance Field Rendering》位列最佳论文（Best Papers）之一；论文随后发表于 ACM Transactions on Graphics（SIGGRAPH 2023 特刊），arXiv 预印本 v1 于 2023 年 8 月 8 日上线。该论文是当年五项 SIGGRAPH 最佳论文之一，也是图形学与计算机视觉交叉领域引用增长最快的论文之一。[cite:3](#cite-3)[cite:4](#cite-4)[cite:5](#cite-5)

作者团队来自 Inria（Université Côte d'Azur）与马普 Informatik 研究所，官方代码仓库 graphdeco-inria/gaussian-splatting 随论文公开，仓库 README 中的 Colab 模板注明其源码状态为 2023 年 8 月，说明代码在论文公开同期即已释出；仓库包含基于 PyTorch 与 CUDA 的优化器、网络监控查看器、基于 SIBR 的 OpenGL 实时查看器以及把照片转换为可由 COLMAP 读取的数据准备脚本。[cite:6](#cite-6)

### 3.2 三项核心设计

论文把贡献归纳为相互配合的三项设计：[cite:1](#cite-1)[cite:4](#cite-4)

**第一，各向异性 3D 高斯作为辐射场表示。** 场景由一组 3D 高斯构成，每个高斯包含世界坐标均值、全三维协方差、不透明度与球谐颜色系数。协方差通过旋转矩阵与缩放矩阵分解为四元数与三维缩放向量，从而在梯度更新中保持半正定；各向异性椭球能够以少量原语贴合平面、薄结构与细长边缘，论文中所有测试场景最终使用约 100 万至 500 万个高斯。[cite:1](#cite-1)[cite:5](#cite-5)

**第二，交错优化与自适应密度控制。** 高斯位置、形状、不透明度与颜色在随机梯度下降中联合优化，期间周期性执行密度控制：在重建不足的区域克隆小高斯或把大高斯分裂为两个，在过重建或近乎透明、过大区域裁剪高斯；同时按固定周期把不透明度重置到接近零，以抑制靠近相机的漂浮伪影。这一机制让高斯的空间分布与场景复杂度自适应匹配，避免了对稠密先验点云或法线的依赖。[cite:1](#cite-1)[cite:5](#cite-5)

**第三，可见性感知的可微光栅化器。** 3D 高斯经投影近似变为图像平面上的 2D 高斯，按深度排序后分块并按 α 混合累积颜色。与 NeRF 逐光线采样不同，该光栅化把计算集中在真正覆盖的图块上，在空区域不做无谓采样；反向传播通过跟踪累计不透明度直接计算所有高斯的梯度，训练与渲染都能充分利用 GPU 并行性。[cite:1](#cite-1)[cite:4](#cite-4)

损失函数采用 L1 光度损失与 SSIM 结构相似度损失的组合，并以 Adam 优化器更新参数；训练从 SfM 稀疏点初始化，每个点初始化为一个高斯，因此完整管线只需要多视角图像与相机标定结果。[cite:1](#cite-1)[cite:5](#cite-5)

### 3.3 性能画像与代价

项目页与论文摘要给出的核心指标是：在 1080p 分辨率下实现高保真新视角合成，论文口径为实时（不低于 30fps），项目页口径为可达 100fps 以上；相较需要数十小时训练的 Mip-NeRF 360，3DGS 在质量相当甚至更优的同时把训练压缩到分钟级。[cite:1](#cite-1)[cite:2](#cite-2)[cite:3](#cite-3)

第三方对原论文结果的整理显示，原始 3DGS 在 Mip-NeRF 360 的九个无界真实场景上达到 PSNR 27.21dB、SSIM 0.815、LPIPS 0.214，在单张 NVIDIA RTX A6000 上以 1080p 约 134fps 渲染，训练用时约 30–60 分钟；这一组“质量接近 Mip-NeRF 360、速度提升两个数量级”的对比是其在 2023 年迅速出圈的直接原因。[cite:9](#cite-9)

代价同样明确。其一，显存与存储开销大：官方仓库 FAQ 说明参考质量训练需要 24GB 显存，作者估计经过优化可能降到约 8GB，但当时未实现；高斯数量随场景复杂度和细节增加，模型体积可达数百 MB 至数 GB。[cite:6](#cite-6) 其二，原始表示优先优化光度而非几何，难以直接提取干净网格，且存在漂浮物与薄表面重建不佳的问题，这直接催生了 2024 年的几何重建分支。[cite:12](#cite-12)[cite:17](#cite-17)[cite:19](#cite-19) 其三，相机标定与 SfM 仍是前置依赖，稀疏视角或弱纹理场景容易退化。[cite:12](#cite-12)

### 3.4 2023 年下半年的首批扩展

3DGS 公开后数月内，围绕其明确短板出现了首批扩展，奠定了此后子方向的雏形：

- **表面与网格提取**：SuGaR 于 2023 年 11 月提出，通过把高斯约束到场景表面并利用泊松重建从对齐后的高斯中提取网格，首次系统回应“3DGS 难以直接得到网格”的问题。[cite:17](#cite-17)
- **抗锯齿**：Mip-Splatting 于 2023 年 11 月指出，改变焦距或相机距离时 3DGS 会出现膨胀与高频伪影，根源是缺少三维频率约束且使用了二维膨胀滤波；作者引入三维平滑滤波与二维 Mip 滤波，显著缓解多尺度下的混叠。[cite:18](#cite-18)
- **动态场景**：Dynamic 3D Gaussians 把每个高斯的中心与旋转设为随时间变化的变量而保持外观属性不变，在重建动态场景的同时实现六自由度跟踪；4DGS 与 Deformable 3D Gaussians 等随后把时间作为显式维度或通过变形场建模。[cite:13](#cite-13)[cite:63](#cite-63)
- **生成式 3D**：DreamGaussian 等把 3DGS 与分数蒸馏采样结合，从文本或单图生成 3D 高斯内容，开启了“生成模型 + 3DGS”的路线；其后的单图生成工作在综述中被归为 3DGS 下游应用的重要类别。[cite:12](#cite-12)[cite:34](#cite-34)
- **SLAM**：SplaTAM 于 2023 年 12 月公开，首次把显式 3D 高斯用于单目 RGB-D 稠密 SLAM，通过在线跟踪、轮廓引导致密化与建图实现相机位姿估计与地图构建，可在 876×584 分辨率下以 400fps 渲染，并报告相对此前方法最高约 2 倍的性能提升。[cite:29](#cite-29)[cite:30](#cite-30)
- **压缩与加速**：LightGaussian 通过全局显著性剪枝、球谐降阶、知识蒸馏与高斯向量量化，在 Mip-NeRF 360 与 Tanks & Temples 上实现平均 15 倍压缩并把 FPS 从 144 提升到 237；EAGLES 则用量化与渐进训练压缩逐点属性。[cite:23](#cite-23)[cite:24](#cite-24)

### 3.5 许可问题与开源生态

3DGS 官方代码的许可并非 Apache、MIT 等 OSI 认证许可，而是 Inria 与 MPII 制定的 Gaussian-Splatting License：机构保留全部所有权，授予研究用户非独占、免费、不可再许可的使用权，软件仅可用于非商业目的；商业使用需要另行获取授权。[cite:7](#cite-7) 第三方盘点明确指出，Inria 与 MPI 未以 OSI 认证许可发布代码，这促使社区开发了多个许可更宽松或独立实现的替代工具，也影响了企业在生产管线中的直接采用。[cite:8](#cite-8)

这一许可格局在后来的发展中反复出现：研究代码被广泛使用与二次开发，但商业产品更多依赖自研实现、社区重写或新发布的宽松许可模型，这一矛盾成为 3DGS 生态区别于多数深度学习开源项目的重要特征。[cite:8](#cite-8)[cite:52](#cite-52)

---

## 四、2024：爆发、分化与体系化

### 4.1 研究产出与早期综述

3DGS 在 2024 年迅速成为计算机视觉与图形学的中心话题之一。2024 年 1 月，Chen 与 Wang 发表《A Survey on 3D Gaussian Splatting》，称其为显式辐射场与计算机图形学的“变革性技术”，并系统整理了效率、编辑、下游应用等方向；同年 3 月，《Recent Advances in 3D Gaussian Splatting》按三维重建、三维编辑与其他下游应用分类梳理文献；随后《3D Gaussian Splatting: Survey, Technologies, Challenges, and Opportunities》进一步覆盖表面重建、可编辑性、生成、SLAM 与压缩等主题。[cite:10](#cite-10)[cite:11](#cite-11)[cite:12](#cite-12)

第三方学术地图统计显示，3DGS 相关论文数量从 2024 年的约 221 篇增至 2025 年的约 479 篇、2026 年的约 652 篇；另一数据库 RadianceFields.com 索引的辐射场论文总量约 3,333 篇，其中仅 2026 年前七个月就至少有 749 篇。两套统计口径、收录范围与截止时间不同，数值不能直接相加或对比，但共同指向“论文产出持续指数级扩张”的趋势。[cite:62](#cite-62)[cite:63](#cite-63)

### 4.2 几何与表面重建

原始 3DGS 的光度优化会生成形状扁长、朝向杂乱的三维椭球，导致从渲染结果难以得到准确的表面与网格。2024 年的几何分支主要沿三条路线展开：[cite:12](#cite-12)[cite:19](#cite-19)

- **把 3D 体积压成 2D 面元**：2DGS 于 2024 年 3 月提出，把 3D 高斯替换为嵌入三维空间的有向 2D 高斯圆盘，并设计基于光线—面元求交的透视正确泼溅，配合深度畸变与法线一致性损失，直接建模表面；该工作发表于 SIGGRAPH 2024，后续大量表面重建与网格提取方法以其为基线。[cite:19](#cite-19)
- **把高斯作为不透明度场**：Gaussian Opacity Fields（GOF）在 SIGGRAPH Asia 2024 提出，将 3DGS 沿光线归一化为不透明度场，结合深度畸变与法线一致性约束，在无界场景中实现自适应表面重建与四面体网格提取。[cite:20](#cite-20)
- **表面对齐与混合表示**：SuGaR、Gaussian Surfels、GSDF 等把高斯约束到表面或与神经隐式符号距离函数耦合；综述指出这类方法通过尺度正则、法线正则、Eikonal 正则或可微 SDF—不透明度变换，使高斯分布贴合目标表面，再以泊松重建或 Marching Cubes 提取网格。[cite:12](#cite-12)[cite:17](#cite-17)

2026 年，几何与外观的分工进一步细化。RT-Splatting 把每个高斯的几何占据与光学不透明度解耦，用单一原语集合同时解释高频反射与透射；Neural Gabor Splatting 为每个高斯附加轻量 MLP 以建模原语内部颜色变化，并用频率能量驱动的致密化控制原语数量，缓解高频表面导致原语爆炸的问题。[cite:21](#cite-21)[cite:22](#cite-22)

### 4.3 抗锯齿、理论分析与外观建模

Mip-Splatting 在 CVPR 2024 系统分析了 3DGS 的尺度混叠与膨胀偏差，提出三维平滑滤波与二维 Mip 滤波；到 2024 年 10 月，官方仓库已把 Mip-Splatting 的 EWA 滤波作为可选抗锯齿开关整合进原实现。[cite:6](#cite-6)[cite:18](#cite-18) 同期，研究者开始从数学层面剖析 3DGS：Kerbl 在 2025 年的回顾中把“外观模型、泼溅公式、可微渲染性质、投影畸变、体渲染与光栅化取舍”列为独立研究方向，并指出大视场角与边缘区域的高斯投影畸变、致密化导致的形状退化，都需要显式的投影校正与滤波设计。[cite:13](#cite-13)

### 4.4 压缩与效率

存储与显存是 3DGS 落地的主要障碍，2024 年因此形成密集的压缩研究。按 3DGS.zip 综述与 2026 年效率综述的归纳，主要技术包括：[cite:25](#cite-25)[cite:26](#cite-26)

- **剪枝与致密化重设计**：以全局显著性、分辨率感知或梯度显著性剔除冗余高斯，代表性的 LightGaussian 实现平均 15 倍压缩与 144 到 237fps 的提升。[cite:23](#cite-23)
- **量化与熵编码**：EAGLES 对逐点属性量化并结合渐进训练与剪枝；Compressed3D、Compact3DGS 等使用向量量化、码本与量化感知微调；HAC++ 等引入上下文模型与算术熵编码。[cite:24](#cite-24)[cite:25](#cite-25)[cite:31](#cite-31)
- **结构化重设计**：不以压低单个高斯属性为唯一手段，而是用锚点、层次结构或神经预测生成高斯，从表示层面减少冗余，代表工作包括 Scaffold-GS、Octree-GS 与各类 anchor-based 方法。[cite:25](#cite-25)[cite:39](#cite-39)

压缩并非没有代价。2026 年的工作负载中心综述通过在一块 GPU 上对多种后端做受控剖析发现：更少的关联或更小的压缩模型，在存在临时属性复制或逐帧解码开销时，仍可能增加延迟或显存带宽流量；分块粒度会平衡相互冲突的阶段开销；更快的栅格化会把瓶颈推向更新、内存传输与跨帧恢复，而未对齐的渲染默认设置会悄然污染比较结论。[cite:38](#cite-38)

### 4.5 动态、4D 与人体

动态场景是 2024 年最活跃的分支之一。按 2026 年 4D 高斯综述的划分，时间维度的引入方式主要有三类：基于变形场的方法（在规范空间表示高斯，用 MLP 或控制点预测随时间变化的位移与旋转，如 Deformable 3D Gaussians、SC-GS）、原生 4D 原语方法（把时间作为协方差或密度的显式维度，如 4DGS）、以及混合/分解方法；此外还有锚点/层次与流式技术、前馈/可泛化方法两条正交的效率与推理路线。[cite:40](#cite-40)[cite:63](#cite-63)

具体进展包括：4DGS 与 Deformable 3D Gaussians 发表于 CVPR 2024，把动态新视角合成推向实时；Dynamic 3D Gaussians 强调高斯的身份持久性与局部刚性约束，实现六自由度跟踪；Street Gaussians 把动态城市场景拆分为背景与前景车辆点云，每辆车绑定可优化轨迹与 4D 球谐外观，可在约半小时训练后以 135fps 渲染 1066×1600 画面；人体方向则出现可驱动的 3D 高斯头像，例如 D3GA 以笼状变形驱动高斯人体，在实时帧率下渲染逼真人物。[cite:13](#cite-13)[cite:27](#cite-27)[cite:40](#cite-40)[cite:65](#cite-65)

动态高斯也遇到效率与长时程瓶颈。Speedy Deformable 3D Gaussian Splatting 指出，逐高斯、逐帧的神经网络变形推理是渲染与显存的主要瓶颈；Temporal Gaussian Hierarchy 等工作则用多级时间层次表示“大部分静态、局部剧烈变化”的长视频。2025 年 SIGGRAPH Asia 的 TrackerSplat 引入现成点跟踪模型提取像素轨迹，在训练前引导高斯的位移、旋转与尺度，以缓解大位移场景中的淡出与重着色伪影。[cite:13](#cite-13)[cite:28](#cite-28)

### 4.6 大场景与层次化表示

对于城市级场景，高斯数量可达数千万至数亿，单卡优化与显存难以承受。2024 年的代表方案包括：

- **锚点与神经高斯**：Scaffold-GS 用稀疏体素锚点编码局部场景信息，由锚点通过 MLP 生成神经高斯，并按视角与距离预测其属性，显著减少冗余高斯并保持渲染速度。[cite:39](#cite-39)
- **层次细节与多分辨率**：Octree-GS 在 Scaffold-GS 基础上建立八叉树层次，为不同距离选择不同细节层，使大场景渲染性能更稳定；Hierarchical 3DGS 则以多分辨率高斯金字塔实现超大规模数据的实时渲染，并在官方仓库中被用于深度正则化实践。[cite:6](#cite-6)[cite:39](#cite-39)
- **分块、分布式与外存**：VastGaussian、CityGaussian、CityGS-X 等把大场景切分为重叠块分别训练并在渲染时合并；Grendel-GS 跨多 GPU 分区渲染，CLM 在 CPU 与 GPU 间搬运高斯状态，TideGS 以完全外存优化把原语规模推向十亿级。相关综述同时整理了 LCC 等面向交付的层次化格式与压缩编码。[cite:31](#cite-31)

### 4.7 前馈与泛化：从逐场景优化到单次前向

逐场景优化虽只需分钟级，但仍需对每个新场景重新优化并依赖 SfM。2024 年出现“前馈 3DGS”分支：模型在大规模多视角数据上训练，推理时给定少量图像即可一次前向预测高斯参数。[cite:13](#cite-13)[cite:32](#cite-32)[cite:33](#cite-33)

- **pixelSplat** 从一对已标定图像出发，预测三维空间上的高斯均值概率分布并用可微重参数化采样，推理时完全跳过逐场景优化，把小场景重建压缩到毫秒级。[cite:13](#cite-13)
- **MVSplat** 于 2024 年 3 月提出，用代价体利用多视角对应关系，并设计面向高斯原语预测的编码器；论文报告相对 pixelSplat 使用少 10 倍参数、推理快 2 倍以上，同时在两个大规模场景级基准上取得更高外观与几何质量及更好的跨数据集泛化。[cite:32](#cite-32)
- **GS-LRM** 于 2024 年 4 月提出，用多视角 Transformer 直接回归逐像素对齐的 3D 高斯，处理 2 至 4 张高稀疏输入图像，在单张 A100 上约 0.23 秒完成重建，并可扩展到场景级输入。[cite:13](#cite-13)[cite:33](#cite-33)
- **LGM** 把多视角高斯特征与不对称 U-Net 结合，从文本提示或单张图像生成高分辨率 3D 内容，代表“生成式 3D 基础模型 + 高斯表示”的路线。[cite:34](#cite-34)

此后 DepthSplat 把预训练单目深度特征与多视角代价体结合，2024 年 10 月报告可在 0.6 秒内从 12 张输入视图完成重建；2025 年的前馈方法进一步扩展到动态、无位姿与更大规模场景。[cite:35](#cite-35)

### 4.8 SLAM 与在线建图

SplaTAM 在 2023 年 12 月公开后，2024 年形成 3DGS SLAM 子方向。其核心优势来自显式高斯地图：渲染快、可直接增加高斯扩展地图容量、可通过轮廓判断未建图区域，并且从高斯参数到渲染像素的梯度路径短，便于同时优化相机位姿与地图。[cite:29](#cite-29)[cite:30](#cite-30)

后续工作沿两条路线推进：以 MonoGS 为代表的单目 3DGS SLAM，把基于关键帧的高斯地图与相机跟踪前端紧耦合；以 GS-SLAM、Splat-SLAM、RTGS 等为代表的稠密系统，分别在高纹理区域分配高斯、引入全局束调整与回环检测、或通过多级冗余削减实现实时性能。2026 年的光栅化综述把 SLAM 与无位姿、稀疏视角重建并列为“栅格化进入在线优化回路”的代表场景。[cite:31](#cite-31)

### 4.9 官方仓库的演进

官方实现并未停在 2023 年版本。仓库 README 显示：2024 年春季 Orange Labs 加入 OpenXR 支持；2024 年 10 月更新整合了 Taming 3DGS 的加速替换与 fused SSIM，默认优化器训练加速 1.6 倍、稀疏 Adam 优化器加速 2.7 倍；同时把深度正则化、Mip-Splatting 的 EWA 抗锯齿与曝光补偿作为可选功能并入。[cite:6](#cite-6) 这一过程说明 3DGS 的演进并非单篇论文的线性迭代，而是官方实现持续吸收社区改进、再把改进反馈给用户的“基线—扩展—回流”循环。[cite:6](#cite-6)

### 4.10 2024 年方向成熟度概览

| 方向 | 代表工作 | 主要解决的问题 | 2024 年的成熟度判断 |
|---|---|---|---|
| 表面重建 | SuGaR、2DGS、GOF、GSDF | 高斯不贴合表面、难以提取网格 | 快速成熟，2DGS/GOF 成为后续基线 [cite:12](#cite-12)[cite:19](#cite-19)[cite:20](#cite-20) |
| 抗锯齿与理论 | Mip-Splatting、投影畸变与外观分析 | 多尺度膨胀、混叠、投影误差 | 原理清晰，部分进入官方实现 [cite:6](#cite-6)[cite:13](#cite-13)[cite:18](#cite-18) |
| 压缩与加速 | LightGaussian、EAGLES、Compressed3D、3DGS.zip | 模型体积、显存、带宽 | 路线多样，尚未统一标准格式 [cite:23](#cite-23)[cite:24](#cite-24)[cite:25](#cite-25) |
| 动态与 4D | Dynamic 3DGS、4DGS、Deformable 3DGS、Street Gaussians | 时间一致性与动态新视角 | 研究活跃，真实长时程与拓扑变化仍难 [cite:13](#cite-13)[cite:27](#cite-27)[cite:40](#cite-40) |
| 大场景 | Scaffold-GS、Octree-GS、Hierarchical 3DGS、CityGaussian | 原语规模与显存瓶颈 | 初步可用，依赖分块与层次结构 [cite:31](#cite-31)[cite:39](#cite-39) |
| 前馈泛化 | pixelSplat、MVSplat、GS-LRM、LGM | 逐场景优化与 SfM 依赖 | 概念验证成功，稀疏视角质量仍受限 [cite:13](#cite-13)[cite:32](#cite-32)[cite:33](#cite-33)[cite:34](#cite-34) |
| SLAM | SplaTAM、MonoGS、Splat-SLAM | 在线定位与高保真地图 | 热点形成，实时性与鲁棒性待提升 [cite:29](#cite-29)[cite:30](#cite-30)[cite:31](#cite-31) |

资料来源：综合整理自各方向原始论文与综述。[cite:10](#cite-10)[cite:11](#cite-11)[cite:12](#cite-12)[cite:13](#cite-13)

---

## 五、2025：从新表示到基础设施与世界模型

### 5.1 Kerbl 的阶段性回顾：五条主线

2025 年 10 月，第一作者 Bernhard Kerbl 发表回顾文章《The Impact and Outlook of 3D Gaussian Splatting》。文章指出，3DGS 的影响“立竿见影且深远”，发布数月内便出现大量扩展与再解释，研究版图已大到无法用单篇综述完整覆盖；因此选取五条主线进行梳理：有限资源下的 3DGS（商品硬件训练、边缘部署、原语压缩）、动态 3D 高斯（4DGS）、外观与渲染的数学基础、面向移动与 VR 的部署、以及以秒级为目标的即时重建（前馈网络或分布式优化）。这一回顾可视为 2025 年该领域研究议程的权威缩影。[cite:13](#cite-13)

### 5.2 资源受限训练与压缩的体系化

压缩与效率从 2024 年的“单点论文”发展为 2025 年的“方法族与综述体系”。2025 年《Computer Graphics Forum》发表的 3DGS.zip 综述系统梳理了剪枝、量化、熵编码、锚点重构等压缩路线；2026 年《Toward Efficient Static and Dynamic Gaussian Splatting》进一步把方法归为参数压缩与结构重构两大类，并覆盖静态与动态场景。[cite:25](#cite-25)[cite:26](#cite-26)

在训练侧，Taming 3DGS 提出在有限资源下保持高质量辐射场的系统方法，其加速替换与 fused SSIM 已被官方仓库接纳，默认优化器取得 1.6 倍、稀疏 Adam 取得 2.7 倍训练加速；在渲染侧，2025 年的研究开始把量化、排序、分块、缓存与硬件特性联合设计，而非孤立优化单一阶段。[cite:6](#cite-6)[cite:13](#cite-13)

### 5.3 VR、移动与头显部署

VR 对 3DGS 提出了比桌面渲染更苛刻的要求：双目立体使渲染负载翻倍、广视角放大投影畸变与边缘伪影、头部高频运动容易暴露深度排序抖动造成的“弹出”现象。[cite:13](#cite-13) 2025 年出现两类代表性方案：

- **注视点混合渲染**：VR-Splatting 把高分辨率神经点渲染用于注视中心区域、低开销 3DGS 用于周边视野，实现 90Hz 级别的第一人称 VR 渲染，并通过用户研究验证感知效果。[cite:60](#cite-60)
- **系统级 VR 光栅化**：VRSplat 集成 StopThePop 深度评估与最优投影，修正周边视野投影畸变，消除立体不一致的漂浮物与深度弹出，并实现单通道注视点光栅化；论文报告在 25 人受控用户研究中显著优于 Mini-Splatting 配置，达到 72+fps 的现代 VR 可用水平。[cite:59](#cite-59)

官方仓库自 2024 年春季加入 OpenXR 支持，标志着 3DGS 开始进入标准 VR 运行时；2025 年之后，移动端与头显端的重点从“能渲染”转向“稳定高帧率、低眩晕、可流式加载”。[cite:6](#cite-6)[cite:13](#cite-13)

### 5.4 即时重建：从分钟级到亚秒级

2024 年的 pixelSplat、MVSplat、GS-LRM 已证明前馈重建可行，2025 年的目标是把“即时”推进到生产可用：Kerbl 把 GS-LRM 概括为从 2–4 张已标定图像在单张 A100 上约 0.23 秒预测稠密逐像素高斯；pixelSplat 从一对已标定图像直接生成完整 3DGS 场景，推理仅需毫秒级；DepthSplat 等把单目深度先验与多视角代价体结合，进一步缓解无纹理区域对应失效的问题。[cite:13](#cite-13)[cite:33](#cite-33)[cite:35](#cite-35)

前馈路线在 2025 年继续扩展输入形态：从已标定双图到稀疏多图、无位姿视频、动态场景与更大范围场景；2026 年的 ZipSplat 则把预测锚点从像素网格解放出来，改用场景 token 在三维空间中自由放置高斯。[cite:35](#cite-35)[cite:43](#cite-43)

### 5.5 语义、语言与大规模评测

3DGS 不再只是“渲染表示”，也被当作三维语义与语言的载体。语言高斯（Language Gaussian Splatting）把 CLIP 等视觉语言特征蒸馏到高斯上，从而支持开放词汇的三维查询、分割与定位。2025 年 6 月的 SceneSplat++ 提出首个在三维空间中系统评估三类语言高斯方法的大规模基准，覆盖三个室内数据集与一个室外数据集共 1,060 个场景，并发布约 4.9 万个室内外场景的 GaussianWorld-49K 数据集；结果显示可泛化的前馈范式在摆脱逐场景限制、跨场景推理速度与分割性能上具有明显优势。[cite:36](#cite-36)

### 5.6 世界模型、机器人与工业仿真

2025 年，3DGS 开始作为“世界模型”的空间表征进入机器人与仿真：

- **Gaussian World Model（GWM）**：ICCV 2025 提出用于机器人操作的世界模型，通过潜在扩散 Transformer 与三维变分自编码器推断高斯原语在机器人动作作用下的未来状态传播，既能作为模仿学习的自监督未来预测辅助，也可作为基于模型的强化学习神经模拟器。[cite:46](#cite-46)
- **NVIDIA Omniverse NuRec**：2025 年 8 月 SIGGRAPH 上，NVIDIA 把神经重建库与 AI 模型引入 Omniverse，提供基于光线追踪的 3D 高斯泼溅重建真实传感器场景，并集成到 Isaac Sim 机器人仿真与开源自动驾驶模拟器 CARLA 中。[cite:5](#cite-5)
- **Real-to-Sim 策略评估**：2025 年 11 月的工作用 iPhone 扫描与 SuperSplat 构建高斯场景，结合物理引擎与线性混合蒙皮模拟软体交互，在单 GPU 上以 5–30fps 运行，用于机器人策略的仿真评测；2026 年 Berkeley 的 GaussGym 进一步把 3DGS 作为矢量物理模拟器的即插即用渲染器，使从 iPhone 扫描、室外数据集或生成视频重建的光照真实环境能够以每秒十万级模拟步训练。[cite:47](#cite-47)[cite:48](#cite-48)

这些工作把 3DGS 从“给人看的渲染结果”推向“给智能体训练与评估的环境表示”，是 2025 年最具方向性的变化之一。[cite:46](#cite-46)[cite:47](#cite-47)

### 5.7 相邻进展：前馈三维基础模型

2025 年 CVPR 最佳论文 VGGT（Visual Geometry Grounded Transformer）以纯前馈 Transformer 从单张、多张乃至上百张图像直接推理相机参数、深度图、点云与三维点轨迹，成为通用三维视觉的基础模型。[cite:64](#cite-64) VGGT 本身并不输出高斯，但它与 3DGS 的关系是互补的：前者替代或增强 SfM 与多视角几何前端，后者作为可实时渲染、可编辑的显式后端；2026 年 ZipSplat 等工作已直接使用多视角三维基础模型作为前馈高斯的骨干网络，体现了“几何基础模型 + 高斯渲染”的合流趋势。[cite:43](#cite-43)[cite:64](#cite-64)

### 5.8 2025 年小结

2025 年的 3DGS 从“单一突破”变为“方法族与工具链”：压缩、动态、VR、前馈、SLAM、大场景各有综述或统一分类框架；工业界开始把 3DGS 放进仿真与评估闭环；学术侧则把注意力转向数学正确性、系统瓶颈与评测可信度。[cite:13](#cite-13)[cite:25](#cite-25)[cite:31](#cite-31)[cite:38](#cite-38)

---

## 六、2026：标准化、平台化与反思

### 6.1 glTF 标准化与交付格式

3DGS 长期依赖 PLY 等临时格式交换数据，不同工具在坐标系、球谐阶数、压缩方式与渲染语义上各自为政。2026 年这一局面发生制度性变化：

- **Khronos KHR_gaussian_splatting**：该扩展把 3D 高斯泼溅作为 glTF 2.0 的点图元存储，定义位置、旋转、缩放、不透明度与球谐系数，并给出把高斯渲染为 splat 而非三角形的解释规则；由于以点图元存储，不支持该扩展的渲染器可优雅降级为稀疏点云。Khronos 仓库的扩展文档状态为“Complete, Ratified by the Khronos Group”，贡献者来自 Cesium、Niantic Spatial、Esri 与 Khronos 等。[cite:49](#cite-49)
- **时间线**：第三方追踪称 Khronos 在 2026 年 2 月推出该扩展的发布候选/基线，2026 年 9 月 3 日 glTF 扩展注册表更新为正式批准状态；Khronos 未发布单独新闻稿，批准信息主要见于仓库提交与注册表。[cite:51](#cite-51)[cite:52](#cite-52) Cesium 在 2026 年 4 月的技术博客中说明，标准化依托两个扩展：基础存储扩展 KHR_gaussian_splatting 与压缩扩展 KHR_gaussian_splatting_compression_spz。[cite:50](#cite-50)
- **层次细节与流式传输**：Cesium 把 3D Tiles 作为空间索引、glTF 作为载荷，实现大规模高斯数据集的层次细节流式加载；其平台盘点提到 Cesium 演示了约 1.1 亿个 splat 的校园场景。[cite:50](#cite-50)[cite:53](#cite-53)
- **其他标准与格式**：Niantic 的 SPZ 压缩格式宣称相对等价 PLY 约小 10 倍且几乎无可感知质量损失，SuperSplat 已支持导出 SPZ；Web3D 联盟的 X3D 4.1 草案在 2026 年 6 月把 GaussianSplats 组件提交评审。[cite:56](#cite-56)[cite:58](#cite-58)

### 6.2 引擎、平台与终端采用

2026 年，3DGS 从独立查看器走入主流图形与空间计算栈：

- **Apple RealityKit**：Apple 开发者文档列出 GaussianSplatComponent，可在 iOS 27、iPadOS 27、Mac Catalyst 27、macOS 27 与 visionOS 27 中渲染 3D 高斯数据；官方示例说明可从 USD 或 PLY 文件加载扫描数据，并通过 GaussianSplatResource 控制缩放、不透明度激活函数、投影模式、排序模式与色彩空间。WWDC26 的 visionOS 27 课程也演示了用 RealityKit 扫描真实物体并直接作为高斯泼溅呈现。[cite:54](#cite-54)[cite:55](#cite-55)
- **Web 端**：Three.js 提供 GLTFGaussianSplatLoaderExtension 加载 KHR_gaussian_splatting 扩展，并注明必须注册该插件且依赖 WebGPURenderer；PlayCanvas 的 SuperSplat 提供编辑、SPZ 导出与基于浏览器的工具链。[cite:56](#cite-56)[cite:57](#cite-57)
- **地理空间与引擎**：第三方盘点显示，Cesium 在浏览器与 Unreal 中以 3D Tiles 流式加载高斯，Esri 在 ArcGIS Pro 3.6 与 JavaScript SDK 中显示高斯数据，Unity、Unreal 通过插件或原生管线接入，Bentley iTwin Capture 支持高斯生产；同一盘点也指出 Google 的写实 3D Tiles 仍以网格为主，尚未全面转向高斯。[cite:53](#cite-53)
- **能力边界与批评**：行业复盘《Gaussian Splatting, Three Years In》指出，2026 年 glTF 标准化解决了“PLY 从来不是一个真正格式”的互操作问题，但真实产品仍需处理超大场景流式加载、移动端功耗、透明与反射材质、动态物体与编辑工作流等工程难题。[cite:52](#cite-52)

### 6.3 2026 年的研究前沿

2026 年的论文呈现出四个明显方向：

**第一，token 化与更少、更聪明的高斯。** ZipSplat 认为逐像素对齐的原语分布浪费严重，改用多视角骨干提取视觉 token，经 k-means 压缩为场景 token，再由轻量 MLP 把每个 token 解码为若干可自由放置于三维空间的高斯；其示例场景中 ZipSplat 使用约 11.4 万高斯，而对比方法 YoNoSplat 使用约 55.2 万高斯；同时支持在推理时连续调节压缩比。NVIDIA 的 TokenGS 则用可学习 token 把高斯预测与像素解耦，以自监督渲染目标训练，提升对位姿噪声与多视角不一致的鲁棒性，获 CVPR 2026 Highlight。[cite:42](#cite-42)[cite:43](#cite-43)

**第二，物理、反射与高频细节。** PhysGM 面向前馈 4D 物理合成，把物理属性纳入生成式高斯模型；RT-Splatting 通过分离几何占据与光学不透明度，在单一高斯集合上统一处理反射与透射；Neural Gabor Splatting 用神经 Gabor 函数增强每个高斯的颜色表达，并以频率能量驱动剪枝与克隆，从而在不堆砌原语的前提下重建高频表面。这些工作表明 3DGS 的外观模型正从“每个高斯一个球谐颜色”走向更丰富的局部函数表达。[cite:21](#cite-21)[cite:22](#cite-22)[cite:41](#cite-41)

**第三，空间智能与世界模型。** X-GS 把原本分散的 3DGS 方法整合为视觉语言模型的空间感知模块：Perceiver 对未标定视频流做带语义蒸馏的在线 3DGS SLAM 并输出语义高斯，Thinker 让多种视觉语言模型与语义高斯交互，实现三维视觉定位与场景描述；GaussianDWM++ 则用基础特征 4D 高斯构建语言驱动的自动驾驶世界模型，把视觉—语言语义嵌入显式三维原语，统一场景理解、可编辑 4D 生成与多模态生成。[cite:44](#cite-44)[cite:45](#cite-45)

**第四，系统与评测反思。** 《From Splats to Silicon》以工作负载为中心，对多种高效 3DGS 后端在匹配输入、质量约束、不同场景、分辨率与轨迹下做 GPU 剖析，发现压缩或减少关联未必降低延迟，栅格化变快后瓶颈转移到更新、内存传输与跨帧恢复，呼吁统一评测原则。[cite:38](#cite-38) 《Mind the Gap》则针对评测协议本身：标准 3DGS 基准把测试图像均匀穿插在训练轨迹附近，主要测量“近轨迹插值”；当保持相同测试图像数量但改为连续角度扇区的“外推”设置时，模型表现与排序会出现明显变化，提示社区不能把标准协议的高 PSNR 直接等同于新视角泛化能力。[cite:37](#cite-37)

### 6.4 2025–2026 关键进展一览

| 时间 | 进展 | 类型 | 意义 |
|---|---|---|---|
| 2025-06 | SceneSplat++ | 基准与数据集 | 首个直接在 3D 空间评估语言高斯的 1,060 场景基准 [cite:36](#cite-36) |
| 2025-08 | NVIDIA Omniverse NuRec | 工业平台 | 光线追踪 3DGS 重建进入 Isaac Sim 与 CARLA [cite:5](#cite-5) |
| 2025-10 | Kerbl 回顾文章 | 综述 | 系统总结效率、4D、数学、VR、即时重建五条主线 [cite:13](#cite-13) |
| 2025 | VRSplat / VR-Splatting | VR 系统 | 72+fps 立体 VR 与 90Hz 注视点渲染 [cite:59](#cite-59)[cite:60](#cite-60) |
| 2026-02 至 09 | KHR_gaussian_splatting | 标准 | 从候选到 Khronos 批准，glTF 成为高斯交付格式 [cite:49](#cite-49)[cite:51](#cite-51) |
| 2026-04 | Cesium 3D Tiles 高斯 LOD | 平台 | 亿级 splat 场景可层次流式加载 [cite:50](#cite-50)[cite:53](#cite-53) |
| 2026 | Apple RealityKit GaussianSplatComponent | 终端 | iOS/macOS/visionOS 27 原生支持高斯渲染 [cite:54](#cite-54) |
| 2026 | ZipSplat / TokenGS / PhysGM / RT-Splatting / Neural Gabor Splatting | 论文 | token 化、物理、反射与高频表面建模 [cite:21](#cite-21)[cite:22](#cite-22)[cite:41](#cite-41)[cite:42](#cite-42)[cite:43](#cite-43) |
| 2026 | X-GS / GaussianDWM++ | 论文 | 3DGS 进入视觉语言模型与驾驶世界模型 [cite:44](#cite-44)[cite:45](#cite-45) |
| 2026 | Mind the Gap / From Splats to Silicon | 评测与系统 | 质疑标准评测的插值偏差，揭示压缩与延迟的非直觉关系 [cite:37](#cite-37)[cite:38](#cite-38) |

资料来源：综合整理自 2025–2026 年原始论文、标准文档与平台公告。[cite:5](#cite-5)[cite:37](#cite-37)[cite:38](#cite-38)[cite:49](#cite-49)[cite:50](#cite-50)[cite:54](#cite-54)

---

## 七、技术演进的主线

### 7.1 表示：从各向异性椭球到分层、token 与原语解耦

原始 3DGS 的表示是“单一类型、扁平存储”的各向异性 3D 高斯集合。此后表示层经历了四次改造：其一，形态改造，如 2DGS 把三维椭球压成有向二维圆盘以贴合表面；其二，结构改造，如 Scaffold-GS 以稀疏锚点生成神经高斯、Octree-GS 与 Hierarchical 3DGS 引入多分辨率层次；其三，语义与物理属性扩展，如语言高斯写入视觉语言特征、GWM 与 PhysGM 把动作或物理属性附加到原语；其四，预测方式改造，如 ZipSplat 与 TokenGS 不再逐像素锚定高斯，而由场景 token 解码出数量更少、位置自由的高斯。[cite:19](#cite-19)[cite:39](#cite-39)[cite:42](#cite-42)[cite:43](#cite-43)[cite:46](#cite-46)[cite:36](#cite-36)[cite:41](#cite-41)

表示层的共同方向是“在保持显式可渲染性的同时降低冗余、增加可控性”。显式原语带来的可编辑性是 3DGS 相较 NeRF 的长期优势，但若原语数量随场景线性爆炸，可编辑性与存储成本就会相互冲突；因此 2025–2026 年的表示创新多围绕“用更少原语承载更多信息”展开。[cite:10](#cite-10)[cite:13](#cite-13)[cite:38](#cite-38)

### 7.2 渲染与优化：光栅化效率与正确性的再平衡

3DGS 的实时性来自分块光栅化与 GPU 排序，但这也带来一系列正确性问题：高斯的投影近似在图像边缘失效、缺乏三维频率约束导致多尺度混叠、深度排序近似在薄结构与半透明场景出错、不同滤波器与排序默认值让结果难以复现。Mip-Splatting 用三维平滑与二维 Mip 滤波修正混叠；VRSplat 用 StopThePop 深度评估与最优投影修正 VR 周边畸变；2026 年的工作负载剖析则指出，更快的光栅化会把系统瓶颈转移到高斯更新、内存传输与跨帧恢复。[cite:13](#cite-13)[cite:18](#cite-18)[cite:38](#cite-38)[cite:59](#cite-59)

因此，渲染层的竞争已从“单帧光栅化速度”转向“端到端系统效率与视觉稳定性”：训练时的致密化与排序开销、推理时的量化与解码、移动端的功耗与缓存、立体 VR 的深度一致性，都与单纯的光栅化 FPS 同等重要。[cite:13](#cite-13)[cite:38](#cite-38)[cite:59](#cite-59)

### 7.3 几何：光度优先与表面精确的持续张力

3DGS 原始目标函数只约束多视角图像光度，未显式约束原语中心落在真实表面，因此同一表面可以由大量形状扁长、相互遮挡的高斯“拼出”正确颜色，却无法给出准确网格。表面重建分支通过三种方式缓解这一矛盾：把原语改成贴面的 2D 圆盘并加入法线一致性（2DGS）、把高斯沿光线归一化为不透明度场并从四面体网格提取表面（GOF）、以及把高斯与符号距离函数或泊松重建耦合（SuGaR、GSDF）。[cite:12](#cite-12)[cite:17](#cite-17)[cite:19](#cite-19)[cite:20](#cite-20)

到 2026 年，几何问题细分到反射/透射分离与高频表面：RT-Splatting 把几何占据与光学不透明度解耦，Neural Gabor Splatting 则以局部神经函数提升单个原语的表达力。总体而言，表面重建已从“能否提取网格”进入“在无界、稀疏、反射与高频场景下是否稳定”的阶段，但尚未形成统一、可测量且跨数据集稳健的标准。[cite:21](#cite-21)[cite:22](#cite-22)[cite:37](#cite-37)

### 7.4 时间：4D 原语、变形场与流式表示

动态 3DGS 的核心问题是如何让高斯“随时间变化”而不破坏外观一致性与实时性。当前三类主流方案各有取舍：变形场方法参数量小、兼容静态管线，但在大位移与非刚性拓扑变化下易出现模糊与鬼影；原生 4D 原语方法把时间写入高斯基函数，渲染高效但对长时程与复杂运动建模能力有限；混合与分解方法则把场景拆为静态背景、动态前景与可复用基元，在城市场景与人体 avatar 中更常见。[cite:13](#cite-13)[cite:40](#cite-40)[cite:27](#cite-27)

2025–2026 年的新方向包括点跟踪引导的初始化（TrackerSplat）、时间层次表示（Temporal Gaussian Hierarchy）、以及前馈 4D 合成（PhysGM）。这些工作把动态 3DGS 从“短视频重建”推向“更长时程、更复杂交互、更少输入”的场景，但真实世界长视频的存储、流式传输与实时编辑仍是开放问题。[cite:13](#cite-13)[cite:28](#cite-28)[cite:41](#cite-41)

### 7.5 泛化：从前馈重建到基础模型融合

逐场景优化是 3DGS 的第一代工作方式；前馈 3DGS 是第二代：在大量场景上训练一个模型，推理时一次前向预测高斯参数。2024 年的 pixelSplat、MVSplat、GS-LRM 与 LGM 分别覆盖双图、稀疏多图、对象级生成与文本/单图生成；2025–2026 年，随着多视角几何基础模型（如 VGGT）与更强骨干网络的出现，前馈方法开始在无位姿、跨域与场景级数据上扩展，ZipSplat 等进一步用场景 token 替代逐像素预测，把“预测多少高斯”变成可调推理参数。[cite:13](#cite-13)[cite:32](#cite-32)[cite:33](#cite-33)[cite:34](#cite-34)[cite:43](#cite-43)[cite:64](#cite-64)

第三代则可能是“基础模型互为前后端”：几何基础模型负责从图像/视频恢复相机、深度与点轨迹，生成或重建模型负责预测高斯原语，渲染器负责实时合成与交互，语言/视觉语言模型负责语义查询与空间推理（如 X-GS）。这一分工使 3DGS 从独立算法变为空间智能系统中的“显式渲染接口”。[cite:43](#cite-43)[cite:45](#cite-45)[cite:64](#cite-64)

### 7.6 效率：压缩、层次与硬件协同

3DGS 的效率问题贯穿训练、存储、传输与渲染四个环节。训练侧的优化包括稀疏 Adam、fused SSIM、致密化策略重设计与分布式优化；存储侧的优化包括剪枝、球谐降阶、向量量化、码本与熵编码；传输侧的优化包括 SPZ、LCC 等压缩格式以及 3D Tiles 的层次细节流式加载；渲染侧的优化包括分块大小、排序策略、注视点渲染与 WebGPU 加速。[cite:6](#cite-6)[cite:25](#cite-25)[cite:31](#cite-31)[cite:38](#cite-38)[cite:50](#cite-50)[cite:56](#cite-56)[cite:59](#cite-59)

这一领域的关键认知是“压缩不等于加速”：压缩降低模型体积与显存占用，但解码、属性复制与缓存失效可能反而增加延迟；真正有效的方案需要把表示、压缩、排序、渲染与硬件后端联合设计，并在统一协议下测量端到端延迟与能耗。[cite:38](#cite-38)

### 7.7 生态：从 PLY 到 glTF、SPZ 与 3D Tiles

在 2026 年标准化之前，3DGS 的数据交换主要依赖 PLY 与各框架自有格式，导致“能在研究代码里渲染”不等于“能在引擎、浏览器或头显中可靠加载”。Khronos KHR_gaussian_splatting 的批准把高斯原语正式纳入 glTF 2.0，SPZ 与 KHR_gaussian_splatting_compression_spz 提供压缩层，Cesium 3D Tiles 提供空间索引与 LOD，Apple RealityKit、Three.js、PlayCanvas/SuperSplat 等提供消费端与 Web 端渲染入口。标准化使 3DGS 的竞争从“谁能训练出好结果”扩展到“谁的资产管线、流式协议与运行时更可靠”。[cite:49](#cite-49)[cite:50](#cite-50)[cite:54](#cite-54)[cite:56](#cite-56)[cite:57](#cite-57)[cite:58](#cite-58)

### 7.8 许可与开源治理

3DGS 的许可问题具有代表性：原论文与官方代码免费公开，但许可限于非商业研究用途，商业使用需向 Inria/MPII 申请授权；这既促进了学术传播，也催生了社区重写与更宽松许可的替代实现。[cite:7](#cite-7)[cite:8](#cite-8) 2025–2026 年，工业界对 3DGS 的采用更多以平台内置能力、压缩格式与自研管线呈现，标准组织（Khronos、Web3D）与平台厂商（Apple、Cesium、Esri、PlayCanvas）成为新的治理节点；开源代码、开放标准与商业授权之间的边界，仍是 3DGS 生态需要长期处理的问题。[cite:49](#cite-49)[cite:53](#cite-53)[cite:54](#cite-54)

---

## 八、研究产出、产业生态与主要局限

### 8.1 论文产出的量化观察

| 统计来源 | 口径 | 关键数字 | 备注 |
|---|---|---|---|
| scime atlas（研究地图） | 3DGS 相关论文按年份统计 | 2024 年约 221 篇、2025 年约 479 篇、2026 年约 652 篇 | 第三方数据库，收录范围与截止时间未完全披露 [cite:63](#cite-63) |
| RadianceFields.com | 索引的辐射场论文总量 | 总量约 3,333 篇；2026 年至 7 月 9 日至少 749 篇，约合每天 4 篇 | 旧条目仍在回填，2026 年数字为下限 [cite:62](#cite-62) |
| 综述文献 | 定性分类 | 2024 年起出现多篇系统综述，覆盖重建、编辑、动态、压缩、SLAM 与生成 | 表明方向已完成初步体系化 [cite:10](#cite-10)[cite:11](#cite-11)[cite:12](#cite-12)[cite:25](#cite-25) |

两套统计的绝对数字不一致，但均显示 2024 至 2026 年 3DGS 相关研究持续高速增长；引用这些数字时应说明其来自第三方索引、存在收录偏差，不能当作严格的全量普查。[cite:62](#cite-62)[cite:63](#cite-63)

### 8.2 产业与平台采用时间线

| 时间 | 事件 | 类别 | 来源 |
|---|---|---|---|
| 2023-07/08 | SIGGRAPH 2023 最佳论文；arXiv 与官方代码公开 | 学术与开源起点 | [cite:3](#cite-3)[cite:4](#cite-4)[cite:6](#cite-6) |
| 2024 春 | 官方仓库加入 Orange Labs 提供的 OpenXR 支持 | VR 运行时 | [cite:6](#cite-6) |
| 2024-10 | 官方仓库整合训练加速、深度正则、EWA 抗锯齿与曝光补偿 | 官方管线演进 | [cite:6](#cite-6) |
| 2025-08 | NVIDIA Omniverse NuRec 提供基于光线追踪的 3DGS 重建，并接入 Isaac Sim 与 CARLA | 工业仿真 | [cite:5](#cite-5) |
| 2026-02 至 09 | Khronos KHR_gaussian_splatting 从候选到正式批准 | 标准 | [cite:49](#cite-49)[cite:51](#cite-51) |
| 2026-04 | Cesium 发布基于 3D Tiles 与 glTF 的高斯层次 LOD 与 SPZ 压缩方案 | 地理空间平台 | [cite:50](#cite-50) |
| 2026 | Apple RealityKit 在 iOS/macOS/visionOS 27 提供 GaussianSplatComponent | 终端与操作系统 | [cite:54](#cite-54) |
| 2026 | Three.js、PlayCanvas/SuperSplat、Esri、Unity、Unreal 等提供加载、编辑或流式方案 | 引擎与工具链 | [cite:53](#cite-53)[cite:56](#cite-56)[cite:57](#cite-57) |

此外，第三方指南称 Google Maps 的 Immersive View 使用高斯泼溅与相关辐射场技术呈现部分城市与地标，但该说法来自第三方科普内容，未在本次检索的 Google 官方材料中得到确认，宜作为待核实线索而非定论。[cite:61](#cite-61) [unverified]

### 8.3 主要局限、风险与争议

**其一，存储、带宽与显存仍是落地瓶颈。** 原始 3DGS 的模型体积与显存随原语数量增长，虽然剪枝、量化与层次结构可显著压缩，但压缩模型可能引入解码延迟与缓存开销，端到端收益依场景与硬件而异。[cite:6](#cite-6)[cite:25](#cite-25)[cite:38](#cite-38)

**其二，几何与物理正确性尚未普遍解决。** 原始表示以光度为目标，表面、薄结构、透明、反射、折射与毛发光泽等场景需要专门扩展；2DGS、GOF、RT-Splatting 与 Neural Gabor Splatting 分别处理其中一部分，但尚无单一方法在所有场景下同时保证实时、几何精确与外观真实。[cite:12](#cite-12)[cite:19](#cite-19)[cite:20](#cite-20)[cite:21](#cite-21)[cite:22](#cite-22)

**其三，稀疏视角、无位姿与动态长时程仍依赖先验。** 前馈方法减少了对逐场景优化的依赖，但在稀疏输入、弱纹理、大视角变化与拓扑变化下泛化有限；动态 4D 方法在长时程、复杂交互与流式部署上仍未成熟。[cite:12](#cite-12)[cite:13](#cite-13)[cite:40](#cite-40)

**其四，评测协议存在系统性偏差。** 标准 3DGS 基准主要测量近训练轨迹的新视角插值，外推场景下质量与排序可能改变；“Mind the Gap”据此呼吁区分插值与外推评测，否则容易高估模型的真实新视角泛化能力。[cite:37](#cite-37)

**其五，许可与商用合规需逐案审查。** 原始 Inria/MPII 代码为非商业研究许可，不同衍生实现可能采用各自许可；企业与研究者在使用代码、权重、数据集与衍生产物前，应核对具体仓库与版本的许可条款。[cite:7](#cite-7)[cite:8](#cite-8)

---

## 九、主要结论与展望

### 9.1 主要结论

**第一，3DGS 是“表示—渲染—优化”协同设计的范式突破，而非单纯的 NeRF 加速版。** 它以显式各向异性高斯替代隐式 MLP，用可微分的分块光栅化替代光线步进，把质量、实时性与可编辑性第一次同时带到 1080p 无界场景新视角合成中；这一组合改变了领域的研究重心，使显式辐射场成为与隐式神经表示并列的主流路线。[cite:1](#cite-1)[cite:2](#cite-2)[cite:5](#cite-5)

**第二，开源代码与研究许可并存，深刻塑造了生态。** 官方代码在论文公开同期释出，极大降低了复现门槛；但非商业研究许可限制了直接商用，催生社区替代实现与后续更宽松许可项目。3DGS 因此成为“学术影响力极高、开源治理争议并存”的典型案例。[cite:6](#cite-6)[cite:7](#cite-7)[cite:8](#cite-8)

**第三，2024 年是子方向分化年，2025 年是基础设施化年。** 2024 年表面、动态、压缩、大场景、前馈与 SLAM 形成相对独立的研究社区；2025 年这些方向开始收敛为工具链、基准与系统，研究重点转向效率、VR、即时重建、世界模型与评测方法。[cite:10](#cite-10)[cite:11](#cite-11)[cite:12](#cite-12)[cite:13](#cite-13)

**第四，2026 年标准化与平台原生支持标志着 3DGS 进入“基础设施期”。** glTF 扩展获批、SPZ 与 3D Tiles 的压缩和流式方案、Apple RealityKit 原生组件、浏览器与引擎加载器，使 3DGS 从研究演示走向可互操作的三维资产格式；未来竞争将更多体现在资产管线、流式协议、运行时性能与物理/语义能力，而非仅比较单帧渲染质量。[cite:49](#cite-49)[cite:50](#cite-50)[cite:53](#cite-53)[cite:54](#cite-54)[cite:57](#cite-57)

**第五，3DGS 正在与基础模型、世界模型和机器人仿真合流。** VGGT 等前馈三维基础模型提供几何前端，ZipSplat 与 TokenGS 用 token 预测高斯，GWM、GaussGym 与 Real-to-Sim 把高斯场景用于策略训练与评估，X-GS 与 GaussianDWM++ 把 3DGS 接入视觉语言模型与驾驶世界模型。这一趋势表明 3DGS 的角色正从“渲染算法”变为“空间智能的显式世界表示”。[cite:43](#cite-43)[cite:44](#cite-44)[cite:45](#cite-45)[cite:46](#cite-46)[cite:47](#cite-47)[cite:64](#cite-64)

### 9.2 趋势与不确定性

- **趋势一：标准统一后，竞争转向系统与资产管线。** glTF/SPZ/3D Tiles 解决了格式互操作，下一步的差异化将来自大规模流式加载、压缩与延迟的端到端优化、跨引擎一致性与移动/头显功耗。[cite:38](#cite-38)[cite:49](#cite-49)[cite:50](#cite-50)
- **趋势二：token 化与生成式 3D 会继续压缩原语数量。** 从逐像素高斯到场景 token、从逐场景优化到前馈生成，模型将用更少原语表达更复杂场景，并把“高斯预算”变成可调推理参数；这对存储、渲染与编辑都有直接影响。[cite:42](#cite-42)[cite:43](#cite-43)
- **趋势三：物理、反射与语义属性成为新前沿。** 3DGS 正从“看起来真实”走向“物理上可交互、语义上可查询”，PhysGM、RT-Splatting、X-GS 与 GaussianDWM++ 代表了这一方向，但距离统一、稳健、可实时部署仍有距离。[cite:21](#cite-21)[cite:41](#cite-41)[cite:44](#cite-44)[cite:45](#cite-45)
- **主要不确定性：** 其一，论文产出与采用规模缺少统一口径的官方统计，第三方索引之间差异明显；其二，第三方指南中关于消费级产品（如地图服务）采用 3DGS 的说法多未获官方确认，需逐项核实；其三，3DGS 的“实时”与“高质量”依赖硬件、场景规模、原语数量与渲染分辨率，跨论文数字不可直接比较；其四，标准批准时间与产品支持版本以官方仓库、开发者文档与平台公告为准，部分事件（如 Khronos 2 月候选、9 月批准）在第三方材料中存在表述差异；其五，许可条款、训练数据来源与生成内容版权等治理问题仍缺少跨国统一答案。[cite:7](#cite-7)[cite:37](#cite-37)[cite:38](#cite-38)[cite:49](#cite-49)[cite:51](#cite-51)[cite:61](#cite-61)[cite:62](#cite-62)[cite:63](#cite-63)
- **值得跟踪的观察指标：** glTF 高斯扩展的实际引擎覆盖度、SPZ/3D Tiles 在大规模场景中的加载延迟与压缩率、头显端 3DGS 的可持续帧率与功耗、前馈 3DGS 在无位姿与稀疏视角下的质量、以及外推评测协议是否被主流基准采纳。[cite:37](#cite-37)[cite:50](#cite-50)[cite:54](#cite-54)[cite:56](#cite-56)[cite:59](#cite-59)

---

## 十、来源

<a id="cite-1"></a>[cite:1] Kerbl et al. — 3D Gaussian Splatting for Real-Time Radiance Field Rendering (ACM Transactions on Graphics, SIGGRAPH 2023) — https://dl.acm.org/doi/pdf/10.1145/3592433

<a id="cite-2"></a>[cite:2] Inria GRAPHDECO — 3D Gaussian Splatting for Real-Time Radiance Field Rendering (Project Page) — https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/

<a id="cite-3"></a>[cite:3] ACM SIGGRAPH Blog — SIGGRAPH 2023 Technical Papers Awards: Best Papers, Honorable Mentions, and Test-of-Time — https://blog.siggraph.org/2023/07/siggraph-2023-technical-papers-awards-best-papers-honorable-mentions-and-test-of-time.html/

<a id="cite-4"></a>[cite:4] arXiv:2308.04079v1 — 3D Gaussian Splatting for Real-Time Radiance Field Rendering — https://arxiv.org/abs/2308.04079v1

<a id="cite-5"></a>[cite:5] AI Wiki — Gaussian Splatting — https://aiwiki.ai/wiki/gaussian_splatting

<a id="cite-6"></a>[cite:6] GitHub — graphdeco-inria/gaussian-splatting — https://github.com/graphdeco-inria/gaussian-splatting

<a id="cite-7"></a>[cite:7] Gaussian-Splatting License（Inria / MPII，DropGaussian 仓库所附许可文本） — http://raw.githubusercontent.com/DCVL-3D/DropGaussian_release/refs/heads/main/LICENSE_GAUSSIAN_SPLATTING.md

<a id="cite-8"></a>[cite:8] Cybergarden — 7 Cutting-Edge Open-Source Gaussian Splatting Tools for 2026 — https://cybergarden.au/blog/7-cutting-edge-open-source-gaussian-splatting-tools-for-2026

<a id="cite-9"></a>[cite:9] paperguru.ai — 3D Gaussian Splatting Benchmark Summary — https://paperguru.ai/benchmark/pdfs/3d-gaussian-splatting.pdf

<a id="cite-10"></a>[cite:10] arXiv:2401.03890 — A Survey on 3D Gaussian Splatting — https://arxiv.org/abs/2401.03890

<a id="cite-11"></a>[cite:11] arXiv:2403.11134v1 — Recent Advances in 3D Gaussian Splatting — https://arxiv.org/abs/2403.11134v1

<a id="cite-12"></a>[cite:12] arXiv:2407.17418 — 3D Gaussian Splatting: Survey, Technologies, Challenges, and Opportunities — https://arxiv.org/html/2407.17418

<a id="cite-13"></a>[cite:13] arXiv:2510.26694v1 — The Impact and Outlook of 3D Gaussian Splatting — https://arxiv.org/pdf/2510.26694v1

<a id="cite-14"></a>[cite:14] AI Wiki — NeRF — https://www.aiwiki.ai/wiki/nerf

<a id="cite-15"></a>[cite:15] arXiv:2201.05989v1 — Instant Neural Graphics Primitives with a Multiresolution Hash Encoding — https://arxiv.org/pdf/2201.05989v1

<a id="cite-16"></a>[cite:16] IEEE — Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields — https://ieeexplore.ieee.org/document/9878829

<a id="cite-17"></a>[cite:17] arXiv:2311.12775v2 — SuGaR: Surface-Aligned Gaussian Splatting for Efficient 3D Mesh Reconstruction and High-Quality Mesh Rendering — https://arxiv.org/abs/2311.12775v2

<a id="cite-18"></a>[cite:18] CVPR 2024 — Mip-Splatting: Alias-free 3D Gaussian Splatting — https://www.cvlibs.net/publications/Yu2024CVPR.pdf

<a id="cite-19"></a>[cite:19] arXiv:2403.17888v2 — 2D Gaussian Splatting for Geometrically Accurate Radiance Fields — https://arxiv.org/abs/2403.17888v2

<a id="cite-20"></a>[cite:20] SIGGRAPH Asia 2024 — Gaussian Opacity Fields: Efficient Adaptive Surface Reconstruction in Unbounded Scenes — https://cvlibs.net/publications/Yu2024SIGGRAPHASIA.pdf

<a id="cite-21"></a>[cite:21] CVPR 2026 — RT-Splatting: Joint Reflection-Transmission Modeling with Gaussian Splatting — https://openaccess.thecvf.com/content/CVPR2026/papers/Shi_RT-Splatting_Joint_Reflection-Transmission_Modeling_with_Gaussian_Splatting_CVPR_2026_paper.pdf

<a id="cite-22"></a>[cite:22] arXiv:2604.15941 — Neural Gabor Splatting: Enhanced Gaussian Splatting with Neural Gabor for High-frequency Surface Reconstruction — https://arxiv.org/abs/2604.15941

<a id="cite-23"></a>[cite:23] NeurIPS 2024 — LightGaussian: Unbounded 3D Gaussian Compression with 15x Reduction and 200+ FPS — https://proceedings.neurips.cc/paper_files/paper/2024/hash/fd881d3b625437354d4421818f81058f-Abstract-Conference.html

<a id="cite-24"></a>[cite:24] arXiv:2312.04564v2 — EAGLES: Efficient Accelerated 3D Gaussians with Lightweight EncodingS — https://arxiv.org/pdf/2312.04564v2.pdf

<a id="cite-25"></a>[cite:25] Computer Graphics Forum (2025) — 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods — https://onlinelibrary.wiley.com/doi/10.1111/cgf.70078

<a id="cite-26"></a>[cite:26] Preprints (2026) — Toward Efficient Static and Dynamic Gaussian Splatting — https://www.kibme.org/resources/journal/20260804093124109.pdf

<a id="cite-27"></a>[cite:27] arXiv:2401.01339v2 — Street Gaussians: Modeling Dynamic Urban Scenes with Gaussian Splatting — https://arxiv.org/html/2401.01339v2

<a id="cite-28"></a>[cite:28] arXiv:2506.07917v1 — Speedy Deformable 3D Gaussian Splatting: Fast Rendering and Compression of Dynamic Scenes — https://arxiv.org/html/2506.07917v1/

<a id="cite-29"></a>[cite:29] arXiv:2312.02126v1 — SplaTAM: Splat, Track & Map 3D Gaussians for Dense RGB-D SLAM — https://arxiv.org/pdf/2312.02126v1.pdf

<a id="cite-30"></a>[cite:30] SplaTAM 项目页 — Splat, Track & Map 3D Gaussians for Dense RGB-D SLAM — https://spla-tam.github.io/

<a id="cite-31"></a>[cite:31] Preprints — 3D Gaussian Splatting Rasterization: A Survey — https://www.preprints.org/frontend/manuscript/ae490aa5d6326f85aaf271c2b2c023ee/download_pub

<a id="cite-32"></a>[cite:32] arXiv:2403.14627 — MVSplat: Efficient 3D Gaussian Splatting from Sparse Multi-View Images — https://arxiv.org/html/2403.14627v1

<a id="cite-33"></a>[cite:33] arXiv:2404.19702v1 — GS-LRM: Large Reconstruction Model for 3D Gaussian Splatting — https://arxiv.org/pdf/2404.19702v1

<a id="cite-34"></a>[cite:34] LGM: Large Multi-View Gaussian Model for High-Resolution 3D Content Creation — https://dr.ntu.edu.sg/bitstream/10356/180239/2/LGM%20Large%20Multi-View%20Gaussian%20Model%20for%20High-Resolution%203D%20Content%20Creation.pdf

<a id="cite-35"></a>[cite:35] 3D Gaussian Splatting Course — Feed-Forward 3D Gaussian Splatting: From Proof of Concept to Production — https://www.3dgaussiansplattingcourse.com/feed-forward-3d-gaussian-splatting.html

<a id="cite-36"></a>[cite:36] arXiv:2506.08710v4 — SceneSplat++: A Large Dataset and Comprehensive Benchmark for Language Gaussian Splatting — https://arxiv.org/abs/2506.08710v4

<a id="cite-37"></a>[cite:37] arXiv:2607.01556v1 — Mind the Gap: Standard 3DGS Evaluation Primarily Measures Near-Trajectory Interpolation — https://arxiv.org/html/2607.01556v1

<a id="cite-38"></a>[cite:38] arXiv:2609.06157 — From Splats to Silicon: A Workload-Centric Survey of Efficient 3D Gaussian Splatting — https://arxiv.org/html/2609.06157

<a id="cite-39"></a>[cite:39] arXiv:2403.17898v1 — Octree-GS: Towards Consistent Real-time Rendering with LOD-Structured 3D Gaussians — https://arxiv.org/pdf/2403.17898v1

<a id="cite-40"></a>[cite:40] Preprints (2026) — A Comprehensive Survey of 4D Gaussian Splatting for Dynamic Scene Reconstruction — https://www.preprints.org/manuscript/202611.0150

<a id="cite-41"></a>[cite:41] CVPR 2026 — PhysGM: Large Physical Gaussian Model for Feed-Forward 4D Synthesis — https://openaccess.thecvf.com/content/CVPR2026/papers/Lv_PhysGM_Large_Physical_Gaussian_Model_for_Feed-Forward_4D_Synthesis_CVPR_2026_paper.pdf

<a id="cite-42"></a>[cite:42] NVIDIA Research — TokenGS: Decoupling 3D Gaussian Prediction from Pixels with Learnable Tokens — https://research.nvidia.com/labs/toronto-ai/tokengs/

<a id="cite-43"></a>[cite:43] arXiv:2606.05102v2 — ZipSplat: Fewer Gaussians, Better Splats — https://arxiv.org/pdf/2606.05102v2

<a id="cite-44"></a>[cite:44] arXiv:2608.16234 — GaussianDWM++: Language-Grounded 3D Gaussian Driving World Model for Unified Scene Understanding, Editing, and Multi-Modal Generation — https://arxiv.org/html/2608.16234

<a id="cite-45"></a>[cite:45] arXiv:2603.09632 — X-GS: An Extensible Framework for Perceiving and Thinking with 3D Gaussian Splatting — https://arxiv.org/abs/2603.09632

<a id="cite-46"></a>[cite:46] ICCV 2025 — GWM: Towards Scalable Gaussian World Models for Robotic Manipulation — https://openaccess.thecvf.com/content/ICCV2025/html/Lu_GWM_Towards_Scalable_Gaussian_World_Models_for_Robotic_Manipulation_ICCV_2025_paper.html

<a id="cite-47"></a>[cite:47] UC Berkeley EECS Technical Report 2026 — Scaling Robot Learning with World Models and Real2Sim — https://www2.eecs.berkeley.edu/Pubs/TechRpts/2026/EECS-2026-240.pdf

<a id="cite-48"></a>[cite:48] arXiv:2511.04665v2 — Real-to-Sim Robot Policy Evaluation with Gaussian Splatting Simulation of Soft-Body Interactions — https://arxiv.org/pdf/2511.04665v2.pdf

<a id="cite-49"></a>[cite:49] KhronosGroup/glTF — KHR_gaussian_splatting README — http://raw.githubusercontent.com/KhronosGroup/glTF/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md

<a id="cite-50"></a>[cite:50] Cesium — Introducing 3D Gaussian Splats with Hierarchical Level of Detail Using 3D Tiles — https://cesium.com/blog/2026/04/27/3d-gaussian-splats-lod/

<a id="cite-51"></a>[cite:51] RadianceFields — KHR_gaussian_splatting: Ratified glTF Splat Extension — https://radiancefields.com/platforms/the-khronos-group

<a id="cite-52"></a>[cite:52] ExplorXR — Gaussian Splatting, Three Years In: What Shipped, What Still Breaks — https://explorxr.com/posts/gaussian-splatting/

<a id="cite-53"></a>[cite:53] ARGO — Gaussian Splatting Platforms 2026: SuperSplat, PlayCanvas, Spark, Unity, Unreal, RealityKit, Cesium — https://www.ar-go.co/blog/gaussian-splatting-platforms/

<a id="cite-54"></a>[cite:54] Apple Developer Documentation — GaussianSplatComponent — https://developer.apple.com/documentation/realitykit/gaussiansplatcomponent

<a id="cite-55"></a>[cite:55] Apple Developer Documentation — Rendering Gaussian splats with RealityKit — https://developer.apple.com/documentation/visionos/rendering-gaussian-splats-with-realitykit.md

<a id="cite-56"></a>[cite:56] PlayCanvas Blog — New in SuperSplat: Vibe Code Splat Apps, 360° Video and splat-transform 3.0 — https://blog.playcanvas.com/new-in-supersplat-vibe-code-splat-apps/

<a id="cite-57"></a>[cite:57] Three.js Docs — GLTFGaussianSplatLoaderExtension — https://threejs.org/docs/pages/GLTFGaussianSplatLoaderExtension.html

<a id="cite-58"></a>[cite:58] Web3D x3d-public — GaussianSplats specification component ready for review and continuing implementation/evaluation — https://www.web3d.org/pipermail/x3d-public_web3d.org/2026-June/022830.html

<a id="cite-59"></a>[cite:59] TU Graz Pure — VRSplat: Fast and Robust Gaussian Splatting for Virtual Reality — https://tugraz.elsevierpure.com/en/publications/vrsplat-fast-and-robust-gaussian-splatting-for-virtual-reality/

<a id="cite-60"></a>[cite:60] arXiv:2410.17932v2 — VR-Splatting: Foveated Radiance Field Rendering via 3D Gaussian Splatting and Neural Points — https://arxiv.org/pdf/2410.17932v2.pdf

<a id="cite-61"></a>[cite:61] RadianceFields — What Is Gaussian Splatting? The Complete 2026 Guide — https://radiancefields.com/what-is-gaussian-splatting

<a id="cite-62"></a>[cite:62] RadianceFields — Gaussian Splatting Statistics (2026): Market & Industry Data — https://radiancefields.com/gaussian-splatting-statistics

<a id="cite-63"></a>[cite:63] scime atlas — Gaussian splatting research map — https://atlas.scime.ai/research/3d-vision/gaussian-splatting

<a id="cite-64"></a>[cite:64] 澎湃新闻 — CVPR 2025 奖项出炉：牛津 & Meta 博士生王建元获最佳论文（VGGT） — https://www.thepaper.cn/newsDetail_forward_30983081

<a id="cite-65"></a>[cite:65] arXiv:2311.08581v1 — Drivable 3D Gaussian Avatars — https://arxiv.org/pdf/2311.08581v1.pdf
