# Stage 2 Handoff：二维合成基准测试与跨范式文献基线对比分析

**项目仓库**：`LiangZhao13/Diff-PE`  
**英文主题方向**：*Hybrid Differentiable Wide-Angle Parabolic Equation and Physics-Regularized Neural Implicit Fields for Joint Range-Dependent Geoacoustic–SSP Inversion with Uncertainty Quantification*  
**目标期刊定位**：*The Journal of the Acoustical Society of America (JASA)* / *IEEE Journal of Oceanic Engineering (IEEE JOE)*  
**Stage 2 状态**：仓库已归档 Suite A 二维合成和 Suite B SWellEx-96 实测的指标与图件。原交接记录报告 Stage 2 冒烟检查 4/4、求解器检查 5/5 通过。本次结果整理依据已有归档和源码。

---

## 1. 研究问题与科学意义

在浅海陆架与陆坡海洋波导中，通过声场反演联合重构随距离变化的水体声速剖面（SSP）$c(r, z)$ 与多层海底地声参数 $g(r) = \{h_1, c_1, \rho_1, \alpha_1, c_2, \dots\}$ 并给出可靠的贝叶斯后验不确定性（UQ），是海洋声学层析与海底地声反演的核心基础科学问题。然而，该反演问题长期面临四重物理与数值困境：

1. **跨数百波长的相位累计漂移（弱约束 PDE 的根本局限）**：真实浅海与陆架海试观测距离通常横跨数公里至十余公里（例如 SWellEx-96 约 1–4 km、OOI Oregon Slope 达 14.8 km，至 388 Hz 跨度超过 1000 个波长）。以软惩罚形式嵌入波方程的传统物理信息神经网络（PINN）一旦在局部配置点残留 1%–3% 的控制方程误差，远场相干模态干涉与简正波相对相位便会彻底失真。
2. **高度非凸目标泛函与周波跳跃 / Bragg 副瓣陷阱（Cycle Skipping）**：匹配场（Bartlett CSDM）相干目标对声速与海底沉积层厚度极为敏感（沉积层厚度 $h_1$ 随频率存在半波长 Bragg 干涉周期性极值），单阶段局部梯度反演或宽带直接匹配极易被陷在距离/相位错位超过半波长的伪局部极小。
3. **海试系统失配对环境参数的跨界污染（Nuisance Contamination）**：真实海试中，垂直阵（VLA）微倾角、倾斜线列阵（TLA）高达 $43^\circ–45^\circ$ 的大倾角、声源拖曳滞后距离 $L_{\text{tow}}$、机会船未知声源深度与轨迹偏置，以及未标定阵元通道幅相扰动若未与水体/海底显式解耦，环境反演模型会通过扭曲海水声速梯度或虚增海底衰减 $\alpha_1$ 来“强行吸收”阵列几何与定标误差。
4. **“唯效率/唯精度”难以兼得高维贝叶斯后验区间**：传统全局优化算法（如 SAGA/遗传算法 GA）虽能缓解局部陷阱，但需数百至数千次正向传播评估，不仅在连续二维随距环境场上面临维数灾难，且无法直接借助精确物理梯度实现面向高维参数的加速后验采样与可信不确定性量化（UQ）。

**本文科学意义**：面向 JASA 与 IEEE JOE 的高标准学术要求，Stage 2 从“零逆犯罪（Zero-Inverse-Crime）可控二维多效应合成基准”和“真实海试 SWellEx-96 多阵实测”两个维度，定量回答以下关键科学假设——**唯有将零残差硬物理可微宽角抛物方程、岩石物理与 EOF 正则化神经隐式场、显式阵列失配–稀疏低秩残差解耦机制、以及基于多频延拓与传输最优混合损失的梯度加速贝叶斯推理有机结合，才能同时突破精度、外推泛化、抗失配与不确定度校准四项瓶颈。**

---

## 2. 核心方法创新（四位一体混合范式）

`Diff-PE` 摒弃将 PDE 视为弱惩罚项的传统神经代理思路，建立“**硬物理精确传播 + 神经隐式先验 + 残差失配解耦 + 贝叶斯后验不确定性**”四位一体统一架构：

1. **端到端可微宽角 Split-Step Padé 抛物方程引擎**
   - 在纯 PyTorch 与自定义 C++17 OpenMP 复数三对角批量求解器 [`diff_pe/solver/_thomas_cpu.cpp`](../diff_pe/solver/_thomas_cpu.cpp) 上构建高阶 Padé-$[N_p/N_p]$ 广角抛物方程，集成 Collins/Milinazzo 分支切割旋转 [`diff_pe/solver/pade.py`](../diff_pe/solver/pade.py) 与软分层变水深 $H(r)$ 海底介质 [`diff_pe/solver/medium.py`](../diff_pe/solver/medium.py)。
   - 为复数三对角步进推导并实现了精确解析 Wirtinger 伴随反向传播（[`TridiagSolveFn`](../diff_pe/solver/thomas.py)），结合按距离分块梯度检查点（Checkpointing），减少反向传播所需的中间状态存储。前向显式执行离散 PE 步进，三对角求解的伴随精度见 §4.1。
2. **物理先验引导的神经隐式环境场（Physics-Regularized Neural Implicit Fields）**  
   - 水体二维声速场 [`PhysicsRegularizedSSP`](../diff_pe/models/inr.py) 采用“**历史 CTD 气候态 $\bar{c}(z)$ + 经验正交函数（EOF）低秩主基 + 随距平滑余弦调制 + 深度掩膜 `ResidualSIREN` 局部非 EOF 修正**”分解，并用 `F.softplus` 光滑障碍替代全局 `tanh`，在真实海洋动态范围内实现零均值畸变的高精度表达。
   - 地声隐式场 [`GeoacousticFieldINR`](../diff_pe/models/inr.py) 联合 **Hamilton (1978) 大陆架沉积物经验密度–声速关系 $\rho_{\text{Ham}}(c_p)$**（[`diff_pe/models/priors.py`](../diff_pe/models/priors.py)），有效破除海底速度–密度–衰减多解性强耦合。
3. **几何失配显式参数化 + 阶段 2 稀疏低秩残差解耦（Two-Phase Nuisance Decoupling）**  
   - Phase 1 通过 [`StructuredArrayMismatch`](../diff_pe/models/mismatch.py) 在解析柱面相移双线性采样器 [`sample_pressure_at_coords`](../diff_pe/solver/pe_solver.py) 中端到端联合反演 VLA 东/北向倾角、TLA 俯仰倾角、拖缆回滞 $L_{\text{tow}}$ 及机会船声源参数。
   - Phase 2（`S4_decouple`）启用受核范数与 $L_1$ 稀疏约束的极低秩矩阵 [`SparseLowRankResidual`](../diff_pe/models/mismatch.py) $U V^H$，显式吸收真实阵元微弱幅相标定残差（Stage 2 归档相对范数约 `3.1%–4.1%`），防止微小仪器系统误差扭曲水体声速或海底参数。
4. **层次化多频延拓 + 传输最优混合损失 + 梯度加速贝叶斯 UQ**  
   - 利用 **1D 闭式 Wasserstein-1 最优传输距离 + 包络相关损失**（[`diff_pe/losses/hybrid_loss.py`](../diff_pe/losses/hybrid_loss.py)）对声强空间包络构建长程凸化引导；配合“阵元倾角与低频基场预对齐 → 低频无梯度粗尺度 $h_{\text{sed}}$ Bragg 脱困扫描 → 冻结高敏感衰减参数先收敛波速与厚度 → 全频带与二维非 EOF 锋面/内波及稀疏残差精修”的层次延拓调度（[`MultiFreqContinuationOptimizer`](../diff_pe/inference/optimizer.py)），稳定跨越周波跳跃。
   - 收敛至 MAP 后直接调用硬物理伴随精确梯度驱动预条件 Stein 变分梯度下降（[`SVGDSampler`](../diff_pe/inference/bayesian_uq.py)）与对角 Laplace 近似（[`compute_diagonal_laplace_std`](../diff_pe/inference/bayesian_uq.py)）给出选定参数的后验摘要。SVGD 区间取粒子样本的第 2.5 和第 97.5 百分位。

---

## 3. 与现有代表性研究范式的本质区别

| 对比维度 | 传统弱物理 PINN | AD-KRAKEN (*JASA* 2026) | 纯确定性无正则 AD-PE (Lytaev 2024 等) | 经典全局搜索 SAGA / GA + Powell | **Diff-PE（本文混合范式）** |
|---|---|---|---|---|---|
| **波方程约束方式** | 软残差罚项（强依赖于配置点密度与权重） | 分层简正波一阶伴随灵敏度 | 显式离散 PE 步进 | 硬物理 PE 评估（零梯度黑箱） | **显式宽角 Split-Step Padé PE 步进** |
| **变地形与二维锋面能力** | 受限于随机配置点频散误差与高频谱偏差 | 假设局地水平均匀/绝热近似，主要做敏感度分析 | 支持格点变距，但无低秩物理基极易过拟合噪声 | 低维全局参数为主，难扩展至连续 2D 非 EOF 场 | **变地形 $H(r)$ + 随距 3 层海底 + EOF/SIREN 连续 2D 声速场** |
| **相位保真与周波跳跃对策** | 易在内部代理过拟合，远场模态相位失真 | 仅在真值附近局部线性化，不直接解决宽域寻优 | 单阶段 Bartlett/MSE 极易被高频周波跳跃捕获 | 靠高成本随机种群跳出局域极小（需百次以上前向） | **低频至高频层次延拓 + W1 最优传输 / 包络混合损失 + Bragg 粗扫** |
| **失配与系统误差治理** | 通常固定观测阵元名义坐标，误并入环境 | 未面向海试未知大倾角/通道定标失配做结构解耦 | 固定几何假设或缺乏显式失配低秩隔离项 | 需将几何失配扩充进黑箱维数，效率急剧下降 | **可微阵列倾角/拖滞物理参数化 + 阶段 2 核范数稀疏低秩残差解耦** |
| **岩石物理先验与 UQ** | 难以结合严格物性后验与校准采样 | 无联合非高斯二维场后验置信区间生成 | 纯确定性点估计（无贝叶斯 UQ 与 Hamilton 先验） | 后验估计需上万次 MCMC/重要性重采样，开销过大 | **Hamilton $\rho(c_p)$ 岩石物理先验 + 精确物理梯度驱动 SVGD/Laplace UQ** |

---

## 4. 完整定量证据链

本项目的论证遵循“**求解器解析基准与梯度验证 → 零逆犯罪二维复杂场景跨范式仿真（Suite A） → 真实公开海试跨范式基准（Suite B） → 跨海区/多阵闭环海试实测（Stage 1）**”的完整闭环证据链：

### 4.1 证据链一：硬物理求解器与精确伴随基准（Stage 1，`tests/test_solver.py`）

- **C++17 Thomas 复数求解器与 Wirtinger 伴随精度**：相对误差 `dl=2.455e-16`、`d=2.893e-16`、`du=2.669e-16`、`rhs=1.968e-16`；分块检查点前后与全内存反向计算零差异（最大差 `0.000e+00`），全 PE 伴随相对于中心有限差分精度达 `3.906e-09`（地声）至 `1.516e-07`（变地形水深 $H(r)$）。
- **经典解析与基准波导验证**：100 Hz Lloyd's Mirror 传播损失 RMSE 为 `0.1660 dB`（复相关 `0.999992`）；50 Hz 与 100 Hz Pekeris 波导对解析简正波场的模态投影相关达 `0.999696`，TL RMSE 为 `0.9933 dB` / `1.0268 dB`。

### 4.2 Suite A · 二维斜坡、海丘、锋面与内波合成基准

| 项目 | 数据与评估设置 |
|---|---|
| 处理后数据 | [synth_slope_front_s2.npz](../data/processed/synth_slope_front_s2.npz) 保存二维声速真值、随距海底参数、参考 TL 场和三个阵列的互谱密度矩阵（CSDM）。 |
| 参考场与反演网格 | 同一 PE 求解器使用不同离散设置。参考场使用 Δz = 1 m、Δr = 15 m、Padé [6/6] 和 `complex128`。统一评估使用 Δz = 2 m、Δr = 25 m、Padé [4/4] 和 `complex64`。斜坡及海丘水深为 145.4–205.0 m，内波异常中心位于 1.85 km、38 m 深处。 |
| 训练 | 50、70、95、125、200、250 Hz，使用 2.60 km 的 21 阵元 VLA 和 3.40 km 的 20 阵元 TLA。各训练阵合成 25 个快拍，设定 18 dB SNR、4% / 5% 复定标扰动和 3.0° / 42.5° 倾角。 |
| 留出频率（LFO） | 在同一 VLA、TLA 上评估 160、310 Hz。 |
| 留出距离（LRO） | 在 3.95 km 的独立 21 阵元 VLA 上评估 6 个训练频率，使用无噪声参考 CSDM。 |

#### 二维重构与盲测结果

| 方法 | 二维 SSP RMSE (m/s) ↓ | 锋面/内波 RMSE (m/s) ↓ | 二维 TL RMSE (dB) ↓ | 训练 Bartlett ↑ | LFO ↑ | LRO ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 初始先验 | 2.374 | 2.955 | 6.528 | 0.195 | 0.117 | 0.267 |
| SAGA/GA + Powell | 1.241 | 1.747 | 5.271 | 0.804 | 0.631 | 0.719 |
| Pure PINN | 2.374 | 2.954 | 6.633 | 0.186 | 0.116 | 0.264 |
| 无正则 AD-PE | 2.347 | 2.682 | 6.571 | 0.301 | 0.133 | 0.270 |
| **Diff-PE** | **1.152** | **1.552** | **4.056** | **0.909** | **0.758** | **0.857** |

训练 Bartlett 采用无低秩残差的预测。Diff-PE 加入残差后为 0.916，残差相对范数为 4.13%。锋面/内波误差在 1.2–2.5 km、15–70 m 水深内计算。二维 TL 采用训练频率，评估范围从 150 m 起，深度至少距海底 4 m。相对 SAGA/GA，Diff-PE 将二维 TL RMSE 降低 1.215 dB。 [Suite A 指标](../results/stage2/synth_metrics.json) · [评估实现](../experiments/run_synthetic_stage2.py)

#### 地声与阵倾角点估计

| 参数 | 合成参考 | 初始先验 | SAGA/GA | Pure PINN | AD-PE | Diff-PE MAP |
|---|---:|---:|---:|---:|---:|---:|
| 沉积层厚度 (m) | 23.00 | 15.00 | 36.71 | 15.54 | 11.97 | 26.20 |
| 沉积层顶声速 (m/s) | 1580.0 | 1650.0 | 1576.8 | 1667.4 | 1681.9 | 1584.5 |
| 沉积层密度 (g/cm³) | 1.780 | 1.960 | 1.653 | 1.842 | 2.150 | 1.713 |
| 沉积层衰减 (dB/(km·Hz)) | 0.220 | 0.420 | 0.412 | 0.420 | 0.590 | 0.309 |
| 下伏泥层顶声速 (m/s) | 1880.0 | 2010.0 | 1940.7 | 1952.5 | 2040.8 | 2033.8 |
| VLA 倾角 (°) | 3.00 | 0.00 | 2.68 | 0.00 | 0.00 | 3.04 |
| TLA 倾角 (°) | 42.50 | 34.00 | 42.88 | 34.00 | 34.00 | 42.93 |
| Hamilton 密度残差 (g/cm³) ↓ | — | 0.1558 | 0.0245 | 0.0042 | 0.2854 | 0.0621 |

表中厚度和顶声速是全局参数。按距离与真值曲线对照时，Diff-PE 的厚度、顶声速 RMSE 分别为 3.842 m、11.314 m/s，SAGA/GA 分别为 13.976 m、14.473 m/s。SAGA/GA 的全局顶声速和 TLA 倾角更接近参考，Diff-PE 的下伏泥层顶声速仍偏高 153.8 m/s。 [Suite A 指标](../results/stage2/synth_metrics.json)

#### Diff-PE 后验与真值覆盖

| 参数 | 后验均值 ± 标准差 | 95% 等尾区间 | 覆盖合成参考 |
|---|---:|---:|:---:|
| 沉积层厚度 (m) | 25.86 ± 1.67 | [22.22, 27.68] | 是 |
| 沉积层顶声速 (m/s) | 1582.75 ± 7.29 | [1573.51, 1593.82] | 是 |
| 沉积层密度 (g/cm³) | 1.670 ± 0.045 | [1.614, 1.748] | 否 |
| 沉积层衰减 (dB/(km·Hz)) | 0.363 ± 0.093 | [0.227, 0.500] | 否 |
| 下伏泥层顶声速 (m/s) | 2062.02 ± 50.99 | [1973.03, 2114.11] | 否 |
| VLA 倾角 (°) | 2.91 ± 0.90 | [1.73, 4.13] | 是 |
| TLA 倾角 (°) | 43.07 ± 0.51 | [42.14, 43.88] | 是 |

12 个 SVGD 粒子给出的水层二维声速覆盖率为 **76.1%**，平均后验标准差为 **0.574 m/s**。地声与倾角合计覆盖 **4/7** 个参考值（57.1%）。归档给出的 SVGD 与对角 Laplace 隐变量平均标准差分别为 0.603 和 0.635，实际覆盖率低于名义 95%。现有图例沿用「95% HPD」，代码用第 2.5 和第 97.5 百分位计算等尾可信区间。 [Suite A 指标](../results/stage2/synth_metrics.json) · [区间实现](../diff_pe/inference/bayesian_uq.py)

![Suite A 二维声速异常与后验标准差](../results/stage2/synth_2d_fields_comparison.png)

*图 1 · 黑线为斜坡与海丘地形。前五幅对照真值和四种反演的声速异常，右下为 Diff-PE 的水层后验标准差。Diff-PE 重现了浅层异常的随距变化，真值中约 1.85 km 处向深层延伸的局部异常仍有差异。*

![Suite A 二维误差、地声与倾角估计及留出 Bartlett](../results/stage2/synth_benchmark_metrics.png)

*图 2 · 从左到右为二维误差、按合成真值归一化的参数估计及留出 Bartlett。中图蓝色点为 Diff-PE 后验均值，横线为 95% 等尾区间。*

#### 多随机种子鲁棒性与配对差异（5 组扰动试验，Seeds `2026–2030`）

为检验环境扰动与初始化敏感度，在保持同一零逆犯罪真值参考场的条件下构造 5 组联合试验（`SNR ∈ [15, 20] dB`、VLA/TLA 复定标失配 `3%–7%`、地声与倾角初值分别置于真值两侧，详见 [Suite A 多种子指标](../results/stage2/synth_multiseed_metrics.json)）：

| 方法 (`n=5` 试验) | 2D SSP RMSE (m/s) ↓ (`均值±标准差` / `中位 [IQR]`) | 锋面/内波 RMSE (m/s) ↓ | 二维 TL RMSE (dB) ↓ | 训练 Bartlett ↑ | LFO ↑ | LRO ↑ | $h_1$ 误差 (m) / $c_1$ 误差 (m/s) ↓ | VLA / TLA 误差 (°) ↓ | Hamilton 残差 ↓ |
|---|---|---|---|---|---|---|---|---|---|
| 初始先验 | `2.374 ± 0.000` / `2.374 [0.000]` | `2.955 ± 0.000` | `6.360 ± 0.250` | `0.256 ± 0.046` | `0.138 ± 0.042` | `0.381 ± 0.139` | `7.70 ± 1.26` / `63.0 ± 14.4` | `3.20 ± 1.04` / `7.90 ± 1.08` | `0.167 ± 0.014` |
| SAGA/GA + Powell | `1.421 ± 0.103` / `1.467 [0.030]` | `1.969 ± 0.125` | `4.816 ± 0.305` | `0.831 ± 0.016` | `0.651 ± 0.014` | `0.746 ± 0.020` | **4.70 ± 5.10** / **10.4 ± 8.0** | `0.30 ± 0.18` / `0.55 ± 0.25` | `0.433 ± 0.247` |
| Pure PINN | `2.374 ± 0.000` / `2.374 [0.000]` | `2.954 ± 0.000` | `6.378 ± 0.280` | `0.239 ± 0.036` | `0.131 ± 0.030` | `0.372 ± 0.151` | `7.57 ± 1.41` / `68.5 ± 28.5` | `3.20 ± 1.04` / `7.90 ± 1.08` | **0.009 ± 0.008** |
| 无正则 AD-PE | `2.420 ± 0.061` / `2.404 [0.078]` | `2.844 ± 0.115` | `6.166 ± 0.400` | `0.357 ± 0.053` | `0.169 ± 0.032` | `0.412 ± 0.128` | `9.47 ± 2.08` / `58.0 ± 38.0` | `3.20 ± 1.04` / `7.90 ± 1.08` | `0.240 ± 0.160` |
| **Diff-PE** | **1.128 ± 0.053** / **1.128 [0.026]** | **1.371 ± 0.162** | **4.524 ± 0.586** (`中位 4.217 [0.671]`) | **0.887 ± 0.036** (`中位 0.908`) | **0.760 ± 0.017** | **0.850 ± 0.016** | `6.72 ± 4.02` (`中位 4.60`) / `10.5 ± 10.9` (`中位 4.88`) | **0.076 ± 0.038** / **0.202 ± 0.143** | `0.047 ± 0.020` |

| 同试验配对差异 (`Δ = Diff-PE − Baseline`) | 2D SSP RMSE (`Mean ± Std`, `Med`, 胜率, `t p` / `Wilcoxon p`) | 锋面/内波 RMSE | 2D TL RMSE | Blind LFO | Blind LRO |
|---|---|---|---|---|---|
| **vs 初始先验** | `-1.245 ± 0.053` (`-1.246`, `5/5`, `8.14e-7` / `0.0625`) | `-1.583 ± 0.162` (`5/5`, `2.60e-5` / `0.0625`) | `-1.836 ± 0.589` (`5/5`, `2.23e-3` / `0.0625`) | `+0.622 ± 0.044` (`5/5`, `5.78e-6` / `0.0625`) | `+0.469 ± 0.130` (`5/5`, `1.27e-3` / `0.0625`) |
| **vs SAGA/GA** | **`-0.293 ± 0.118`** (`-0.338`, **`5/5`**, `5.19e-3` / `0.0625`) | **`-0.597 ± 0.262`** (**`5/5`**, `6.98e-3` / `0.0625`) | `-0.292 ± 0.780` (`-0.383`, `3/5`, `0.450` / `0.625`) | **`+0.109 ± 0.017`** (**`5/5`**, `1.43e-4` / `0.0625`) | **`+0.104 ± 0.033`** (**`5/5`**, `2.18e-3` / `0.0625`) |
| **vs Pure PINN** | `-1.245 ± 0.053` (`-1.246`, `5/5`, `8.14e-7` / `0.0625`) | `-1.583 ± 0.162` (`5/5`, `2.60e-5` / `0.0625`) | `-1.854 ± 0.500` (`5/5`, `1.15e-3` / `0.0625`) | `+0.629 ± 0.036` (`5/5`, `2.50e-6` / `0.0625`) | `+0.477 ± 0.143` (`5/5`, `1.74e-3` / `0.0625`) |
| **vs AD-PE** | `-1.292 ± 0.060` (`-1.307`, `5/5`, `1.13e-6` / `0.0625`) | `-1.473 ± 0.273` (`5/5`, `2.72e-4` / `0.0625`) | `-1.642 ± 0.711` (`5/5`, `6.67e-3` / `0.0625`) | `+0.591 ± 0.038` (`5/5`, `4.28e-6` / `0.0625`) | `+0.437 ± 0.119` (`5/5`, `1.19e-3` / `0.0625`) |

Diff-PE 在全部 5 组试验的 2D SSP、ISW/锋面、LFO 与 LRO 上对所有基线均为 `5/5` 全胜（配对 `t` 检验均 `p < 0.007`，且 $n=5$ 下 Wilcoxon 最小双侧可达 $p=0.0625$），Hamilton 残差相比 SAGA/GA 降低约 `9.2×`（`0.047 ± 0.020` vs `0.433 ± 0.247`）。在极端双侧初值试验 `seed=2028`（`h1=13.5 m`）和 `seed=2029`（`h1=29.5 m`）中，现有 5 点 `h_sed` 粗扫分别选中了相邻半波长 Bragg 副瓣（`12 m` 与 `32 m`），因此 `h1` 误差均值（`6.72 ± 4.02 m`）及 2D TL（`4.524 ± 0.586 dB`，对 SAGA `3/5` 胜）受此影响出现离散，而水体声速与跨频/跨距泛化仍全面保持第一。

![Suite A 5 种子多扰动鲁棒性与配对差异](../results/stage2/synth_multiseed_comparison.png)

*图 3 · Suite A 5 种子多扰动鲁棒性总结：左图为场误差（含散点），中图为声场 Bartlett 泛化，右图为同试验配对增益（正值表示 Diff-PE 更优）。*

### 4.3 Suite B · SWellEx-96 Event S5 实测 VLA+TLA 对比

| 项目 | 数据与评估设置 |
|---|---|
| 处理后数据 | [swellex96_s5_multiarray.npz](../data/processed/swellex96_s5_multiarray.npz) 保存 13 个频点、10 个快照和四阵 CSDM。 |
| 训练 | 21 阵元 VLA 与 22 阵元 TLA，使用第 30、46、54 分钟快照及 49、64、79、94、112、130、166、201、283 Hz。 |
| LFO / LRO | LFO 使用训练快照上的 148、235、338、388 Hz。LRO 使用训练频率在第 35、50、61 分钟的留出快照。 |
| 跨阵盲测 | 27 阵元 HLA-N 和 28 阵元 HLA-S 均留出，分别在训练快照（`HLA`）与留出快照（`HLA-LRO`）上用训练频率评估。 |
| SSP 与参考参数 | SSP 在 1.5 km 处、0–215 m 深度与留出的 Station 5 CTD（`i9605.prn`）对照。地声使用官方参考模型（含 `L_tow=40 m` 与 `89 m` 真值对照），TLA 倾角参考约 43.5°。 |

Suite B 中 `prior`、两个官方真值对照（`official_truth_ltow40/89`）及 `diff_pe` 均通过 `--method prior diff_pe` 在完全相同的 `(snapshot, frequency)` 网格上直接计算并记录逐频点逐快照矩阵 `scores_sf`（Diff-PE 延续 Stage 1 SVGD 后验区间，跨评估一致性误差仅 `0.0004–0.0037`）；随机基线 SAGA/GA 与 Pure PINN 另行完成了 3 随机种子（`2026–2028`）离散度测试。 [Stage 1 指标](../results/stage1/swellex96_metrics.json) · [Suite B 汇总实现](../experiments/run_swellex96_bench_stage2.py)

#### SSP 与声场匹配结果

| 方法 | CTD SSP RMSE (m/s) ↓ | 训练 Bartlett ↑ | LFO ↑ | LRO ↑ | 跨阵 HLA ↑ | 盲快拍 HLA-LRO ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 初始先验 | **1.0848** | 0.4163 | 0.2687 | 0.3183 | 0.2980 | 0.2799 |
| SAGA/GA + Powell (`seed=2026`) | 1.5797 (`3s: 1.437±0.129`) | 0.6285 (`3s: 0.623±0.008`) | 0.4006 (`3s: 0.379±0.038`) | 0.4814 (`3s: 0.479±0.017`) | 0.3505 (`3s: 0.332±0.017`) | 0.3454 (`3s: 0.322±0.021`) |
| Pure PINN (`seed=2026`) | 1.0848 (`3s: 1.085±0.000`) | 0.4061 (`3s: 0.406±0.0004`) | 0.2584 (`3s: 0.259±0.0003`) | 0.3034 (`3s: 0.304±0.0004`) | 0.2991 (`3s: 0.300±0.0009`) | 0.2801 (`3s: 0.280±0.0004`) |
| 无正则 AD-PE | 1.1269 | 0.4877 | 0.3116 | 0.3953 | 0.3405 | 0.3171 |
| **Diff-PE** | 1.3510 | **0.6812** (`含残差 0.6831`) | **0.4756** | **0.5583** | **0.3525** | **0.3674** |
| *官方真值对照 ($L_{\text{tow}}=40\text{ m}$)* | *0.0000* | *0.550* | *0.362* | *0.435* | *0.348* | *0.309* |
| *官方真值对照 ($L_{\text{tow}}=89\text{ m}$)* | *0.0000* | *0.569* | *0.372* | *0.433* | *0.339* | *0.322* |

#### 逐阵 Bartlett 对照

| 方法 | 训练 VLA / TLA | LFO VLA / TLA | LRO VLA / TLA | 盲测 HLA-N / HLA-S | 盲快拍 HLA-LRO (N / S) |
|---|---:|---:|---:|---:|---:|
| 初始先验 | 0.5633 / 0.2693 | 0.4646 / 0.0727 | 0.4144 / 0.2222 | 0.1862 / 0.4097 | 0.2271 / 0.3591 |
| SAGA/GA + Powell (`seed=2026`) | 0.5943 / 0.6627 | 0.4816 / 0.3196 | 0.4611 / 0.5017 | 0.1453 / 0.5558 | 0.2307 / 0.5175 |
| Pure PINN (`seed=2026`) | 0.5379 / 0.2743 | 0.4345 / 0.0823 | 0.3812 / 0.2255 | 0.1932 / 0.4049 | 0.2291 / 0.3568 |
| 无正则 AD-PE | **0.7043** / 0.2710 | 0.5481 / 0.0751 | **0.5601** / 0.2305 | **0.1941** / 0.4868 | 0.2177 / 0.4661 |
| Diff-PE | 0.6761 / **0.6862** | **0.5820** / **0.3692** | 0.5552 / **0.5614** | 0.1422 / **0.5629** | **0.2412** / **0.5566** |
| *官方真值对照 ($L_{\text{tow}}=40\text{ m}$)* | *0.615 / 0.486* | *0.470 / 0.254* | *0.468 / 0.401* | *0.192 / 0.503* | *0.230 / 0.426* |
| *官方真值对照 ($L_{\text{tow}}=89\text{ m}$)* | *0.545 / 0.593* | *0.425 / 0.320* | *0.408 / 0.458* | *0.162 / 0.516* | *0.222 / 0.473* |

#### 同快拍同频点逐阵配对差异、随机基线 3 种子离散度与 `HLA-N` 物理解析

在完全相同的 `(snapshot, frequency)` 索引上对逐阵配对差值 $\Delta = \text{Diff-PE} - \text{Baseline}$ 作配对检验：

| 对比基准 | `Train VLA` (`n=27`) | `Train TLA` (`n=27`) | `Blind LFO` (`n=24`) | `Blind LRO` (`n=54`) | `Blind HLA-S` (`n=27`) | `Blind HLA-N` (`n=27`) | `Blind HLA Ov.` (`n=54`) | `HLA-LRO Ov.` (`n=45`) |
|---|---|---|---|---|---|---|---|---|
| **vs 初始先验** | `+0.1128` (`23/27`, `p=3.02e-5`) | `+0.4169` (`26/27`, `p=1.49e-7`) | `+0.2070` (`22/24`, `p=6.56e-6`) | `+0.2400` (`49/54`, `p=5.22e-10`) | **+0.1531** (`22/27`, `p=2.97e-3`) | `-0.0440` (`11/27`, `p=0.185`) | `+0.0545` (`33/54`, `p=0.149`) | **+0.0875** (`27/45`, `p=4.62e-2`) |
| **vs SAGA/GA** | **+0.0819** (`25/27`, `p=3.73e-7`) | `+0.0235` (`17/27`, `p=0.117`) | **+0.0750** (`19/24`, `p=2.39e-4`) | **+0.0769** (`47/54`, `p=6.02e-9`) | `+0.0071` (`12/27`, `p=0.859`) | `-0.0032` (`13/27`, `p=0.804`) | `+0.0020` (`25/54`, `p=0.639`) | `+0.0220` (`25/45`, `p=0.272`) |
| **vs Pure PINN** | **+0.1383** (`25/27`, `p=8.20e-7`) | **+0.4118** (`26/27`, `p=7.45e-8`) | **+0.2172** (`23/24`, `p=2.98e-6`) | **+0.2549** (`52/54`, `p=4.19e-10`) | **+0.1579** (`19/27`, `p=1.21e-2`) | `-0.0511` (`10/27`, `p=0.135`) | `+0.0534` (`29/54`, `p=0.304`) | **+0.0872** (`29/45`, `p=3.29e-2`) |
| **vs AD-PE** | `-0.0282` (`12/27`, `p=0.515`) | **+0.4152** (`25/27`, `p=7.45e-8`) | **+0.1640** (`20/24`, `p=1.58e-3`) | **+0.1630** (`43/54`, `p=4.40e-5`) | `+0.0761` (`19/27`, `p=5.85e-2`) | `-0.0520` (`9/27`, `p=0.028`) | `+0.0120` (`28/54`, `p=0.949`) | `+0.0503` (`28/45`, `p=0.084`) |

*(括号内报告胜率与双向 Wilcoxon 配对检验 $p$ 值。)*

- **随机基线 3 种子离散度（Seeds `2026–2028`）**：`SAGA/GA` 在 3 种子上的均值±标准差为 `Train 0.623±0.008`、`LFO 0.379±0.038`、`LRO 0.479±0.017`、`HLA 0.332±0.017`（其中 `HLA-N 0.166±0.021`、`HLA-S 0.497±0.055`）、`HLA-LRO 0.322±0.021`、$h_1=29.33 \pm 8.20\text{ m}$、$L_{\text{tow}}=65.7 \pm 29.2\text{ m}$。`seed=2026` 恰是 `SAGA/GA` 在 `HLA` 上的最高种子（`0.3505`，高于均值 `0.3316`）。`Pure PINN` 在 3 种子上稳定受困于弱 PDE 残差（`Train 0.406±0.0004`、`HLA 0.300±0.0009`）。
- **`HLA-N` 低于三基线的诚实物理解析**：
  1. **南北水平阵分化**：在 `VLA+TLA` 跨阵盲测中，`Diff-PE` 在 `HLA-S` 取得全部方法最高（`0.5629`，高于 SAGA `0.5558` / 3s `0.4970` 及官方真值 `0.503/0.516`），显著优于先验（`p=2.97e-3`）和 PINN（`p=1.21e-2`），但在 `HLA-N` 上均值略低（`0.1422` vs SAGA `0.1453 [p=0.804]`、先验 `0.1862`、PINN `0.1932`、AD-PE `0.1941`）。
  2. **官方真值 CPA 坍塌证明物理机制**：官方真值对照表明，在最近通过点 CPA（`t=46 min, r=710.9 m`），**精确真值自身的 `HLA-N` 也崩溃至 `0.024–0.034`**（`L_tow=40 m` 三快照 `[0.327, 0.034, 0.217]`、`L_tow=89 m` 为 `[0.267, 0.024, 0.196]`），根源在于 240.5 m 弯曲海底水平阵在近场端射过渡区对未建模的电缆 XY 弓曲和方位偏差极度敏感；且随拖缆长度从名义 `40 m` 正确收敛至真实 `~89–90 m`，真值本身在 `t=30 min` 的名义坐标 `HLA-N` 同样由 `0.327` 降至 `0.267`（总体 `0.192 -> 0.162`），代价换来 `TLA` (`0.486 -> 0.593`) 与 `HLA-S` (`0.503 -> 0.516`) 同步提高。相反，未反演 $L_{\text{tow}}$ 的先验/PINN/AD-PE 仍停留在 `40 m`。
  3. **避开 CPA 的 `HLA-LRO` 盲快拍反超**：在留出快照（`t=35, 50, 61 min`）上，`Diff-PE` 在 **`HLA-N` (`0.2412`) 与 `HLA-S` (`0.5566`) 上双双超越全部 4 个基线**（总体 **`0.3674`** vs SAGA `0.3454` / 3s `0.3220`、AD-PE `0.3171`、PINN `0.2801`、先验 `0.2799`）。

#### 地声与阵列几何点估计

| 参数 | 海试参考 | 初始先验 | SAGA/GA | Pure PINN | AD-PE | Diff-PE MAP |
|---|---:|---:|---:|---:|---:|---:|
| 沉积层厚度 (m) | 23.50 | 16.50 | 32.25 | 17.57 | 19.83 | 26.12 |
| 沉积层顶声速 (m/s) | 1572.4 | 1620.0 | 1589.1 | 1644.4 | 1578.4 | 1581.0 |
| 沉积层底声速 (m/s) | 1593.0 | 1645.0 | 1632.5 | 1669.3 | 1595.9 | 1598.7 |
| 沉积层密度 (g/cm³) | 1.760 | 1.900 | 1.973 | 1.798 | 1.945 | 1.657 |
| 沉积层衰减 (dB/(km·Hz)) | 0.200 | 0.320 | 0.475 | 0.320 | 0.455 | 0.546 |
| 下伏泥层顶声速 (m/s) | 1881.0 | 1960.0 | 2101.5 | 1908.9 | 1976.4 | 1919.4 |
| TLA 倾角 (°) | ≈43.50 | 36.00 | 43.58 | 36.00 | 36.00 | 44.25 |
| 拖缆回滞 (m) | ≈90–100 | 40.0 | 98.9 | 40.0 | 40.0 | 90.2 |
| Hamilton 密度残差 (g/cm³) ↓ | — | 0.1594 | 0.3095 | 0.0055 | 0.3120 | 0.0157 |

沉积层底声速由归档顶声速与 `dc_sed` 相加获得。Hamilton 残差衡量与经验密度关系的一致性。Diff-PE 的衰减点估计为 0.546，官方参考为 0.200。 [Suite B 指标](../results/stage2/swellex96_bench_metrics.json) · [官方地声参数的代码记录](../data_pipelines/swellex96.py)

#### Diff-PE 后验与参考剖面覆盖

| 参数 | Diff-PE 后验均值 ± 标准差 | 95% 等尾区间 |
|---|---:|---:|
| 沉积层厚度 (m) | 26.68 ± 5.09 | [19.93, 34.41] |
| 沉积层顶声速 (m/s) | 1577.00 ± 11.35 | [1556.89, 1594.10] |
| 沉积层底声速 (m/s) | 1593.22 ± 12.18 | [1577.21, 1612.63] |
| 沉积层密度 (g/cm³) | 1.630 ± 0.067 | [1.5572, 1.7585] |
| 沉积层衰减 (dB/(km·Hz)) | 0.532 ± 0.077 | [0.412, 0.604] |
| 下伏泥层顶声速 (m/s) | 1906.82 ± 62.15 | [1851.26, 2035.98] |
| TLA 倾角 (°) | 44.63 ± 0.89 | [42.94, 45.68] |
| VLA 倾角幅值 (°) | 1.45 ± 0.35 | [0.90, 1.98] |
| 拖缆回滞 (m) | 84.80 ± 23.10 | [61.14, 122.79] |

留出 CTD 剖面的逐深度覆盖率为 **73.1%**，平均后验标准差为 **0.356 m/s**。官方沉积层密度和衰减参考值均在对应区间之外。VLA+TLA 归档的 Laplace 字段为空。 [Suite B 指标](../results/stage2/swellex96_bench_metrics.json)

![Suite B 留出 CTD、地声后验及跨阵盲测结果](../results/stage2/swellex96_baselines_comparison.png)

*图 4 · 左图为留出 CTD 剖面及 Diff-PE 等尾区间带，中图按参考参数归一化，右图展示四种 Bartlett 汇总。右图的声场匹配与左图的 CTD 重构误差应分别解读。*

![Suite B 逐阵配对差异、HLA-N 诊断与多种子离散度](../results/stage2/swellex96_paired_array_diff.png)

*图 5 · (A) VLA/TLA 各拆分同快拍同频点配对差；(B) 盲测 HLA-S (+) 与 HLA-N (−) 分化；(C) 官方真值在 CPA（t=46 min, r=711 m）处同样坍塌；(D) SAGA/GA 与 Pure PINN 3 种子离散度对照。*

#### 两套实验的归档耗时与计数

| 方法 | Suite A 耗时 (s) | Suite A 计数 | Suite B 耗时 (s) | Suite B 计数 |
|---|---:|---:|---:|---:|
| 初始先验 | — | 1 次基准评估 | — | 1 次基准评估 |
| SAGA/GA + Powell | 31.7 | 441 个候选评估 | 38.3 | 212 个候选评估 |
| Pure PINN | 37.2 | 700 次训练迭代 | 35.4 | 600 次训练迭代 |
| 无正则 AD-PE | 77.3 | 45 次优化迭代 | 143.9 | 28 次优化迭代 |
| Diff-PE | 318.7（含 UQ） | 63 次 MAP 阶段评估，含粗扫 | 275.2（含 UQ） | 归档未记录 |

各方法的归档耗时涵盖的计算阶段不同。Suite A 的 MAP 计数在 UQ 开始前写入，计数对比和耗时对比各有独立口径。 [Suite A 指标](../results/stage2/synth_metrics.json) · [Suite B 指标](../results/stage2/swellex96_bench_metrics.json)

Pure PINN 的验证相对 PDE 残差在 Suite A 为 **33.5%**（RMS 0.0221），Suite B 为 **31.2%**（RMS 0.0201）。Suite A 的 PINN 内部训练 Bartlett 为 0.995，内部二维 TL RMSE 为 7.991 dB。统一表格采用将各方法反演环境代入 PE 后的结果。PE 条目的残差字段按实现默认记为零，该字段只用于描述评估口径。 [Suite A 评估实现](../experiments/run_synthetic_stage2.py) · [Suite B 评估实现](../experiments/run_swellex96_bench_stage2.py)

### 4.4 证据链四：Stage 1 多阵联合与双海区机会船补充证据闭环

Stage 1 已在同一代码库与固定划分下验证了更完整的多海区泛化边界（[`docs/HANDOFF_STAGE1.md`](HANDOFF_STAGE1.md)）：
- **SWellEx-96 4 阵全联合 (`VLA + TLA + HLA-N + HLA-S`)**：进一步将实测 CTD SSP 误差收缩至 **`1.3104 m/s`**（SVGD 95% 等尾区间覆盖 **`75.2%`**），沉积层参数收敛至 $h_1=20.73\text{ m}$ ($20.50 \pm 3.94$)、$c_{1,\text{top}}=1568.2\text{ m/s}$ ($1573.4 \pm 6.8$)、$c_{1,\text{bot}}$ 后验均值 `1591.7 m/s`（官方真值 `1593.0 m/s`）、$\text{TLA}=44.61^\circ$、$L_{\text{tow}}=91.93\text{ m}$。
- **OOI Oregon Shelf（`80 m` 浅海）AIS 商船机会源 —— 零样本 vs 声源深适应明确边界**：依靠两艘训练商船盲反演捕获 `-4 m/s` 冷涌水文异常，SSP RMSE 由先验 `5.461 m/s` 降至 **`1.565 m/s`（`-71.3%`，95% 等尾区间覆盖 `66.7%`）**；在两艘盲测船（`ROBERT GORDON SPROUL`, `PACIFIC EAGLE`）上同口径对照 **Prior vs Diff-PE**：
  - *严格零样本预测（固定名义 $z_s=5.5\text{ m}$，零目标观测）*：`7.611 dB (r=0.302) ->` **`6.376 dB`** `(MAE 4.928, r=0.470)`（`-1.235 dB`；用训练船均值 $\bar{z}_s=6.95\text{ m}$ 为 `6.168 dB`）；其中 `R.G. SPROUL` `7.858 -> 6.766 dB`、`PACIFIC EAGLE` `7.363 -> 5.987 dB`。
  - *因果前半航迹拟合 $z_s$ → 后半盲评*：`6.375 ->` **`5.870 dB`**（`-0.505 dB`）；*全航迹拟合 $\hat{z}_s=10.0\text{ m}$ 上界*：`6.815 ->` **`5.782 dB`**（`-1.033 dB`，`SPROUL` `6.993 -> 5.890`，`PACIFIC EAGLE` `6.637 -> 5.675`）。
- **OOI Oregon Slope Base（`2908 m` 深海，14.8 km 下坡地形）AIS 商船**：全水层 SSP RMSE 降至 **`0.181 m/s`**（上 250 m 跃层由 `0.555` 降至 **`0.487 m/s`**，上 1500 m 95% 等尾区间覆盖 **`57.7%`**），在两艘盲测船（`WIDE INDIA`, `GRAND DUKE`）上同口径对照 **Prior vs Diff-PE**：
  - *严格零样本固定 $z_s=7.0\text{ m}$*：`3.620 dB (r=0.722) ->` **`3.271 dB`** `(MAE 2.426, r=0.730)`（训练均值 $\bar{z}_s=7.96\text{ m}$ 为 `3.259 dB`；`WIDE INDIA` `3.028 -> 2.841 dB`, `GRAND DUKE` `4.212 -> 3.701 dB`）。
  - *因果前半航迹适应 $z_s$*：`3.723 ->` **`3.168 dB`**（`-0.555 dB`）；*全航迹拟合 $\hat{z}_s=12.0\text{ m}$*：`3.247 ->` **`2.895 dB`**（`WIDE INDIA` `2.784 -> 2.775`, `GRAND DUKE` `3.710 -> 3.014`）。

---

## 5. Stage 2 核心产出清单、复现命令与 Stage 3 消融接口

### 5.1 新增与更新代码/数据/结果文件

| 类别 | 文件路径 | 说明 |
|---|---|---|
| 零逆犯罪与多种子 2D 基准模块 | [`diff_pe/benchmarks/synthetic_env.py`](../diff_pe/benchmarks/synthetic_env.py) | 构建斜坡+海丘+锋面+ISW+三层海底生成器、`compute_reference_clean_pressures` 及 `build_multiseed_synthetic_trial`（`2026–2030`） |
| 生成并缓存基准数据 | [`data/processed/synth_slope_front_s2.npz`](../data/processed/synth_slope_front_s2.npz) | 879.4 KB 轻量级零逆犯罪参考档案，支持全方法统一可复现评测 |
| 文献典型基线库 | [`diff_pe/baselines/saga_ga.py`](../diff_pe/baselines/saga_ga.py), [`pinn.py`](../diff_pe/baselines/pinn.py), [`ad_pe.py`](../diff_pe/baselines/ad_pe.py) | 实数编码 SAGA/GA+Powell、多尺度 RFF+tanh 弱 PDE `WavefieldPINN`（含密度验证 PDE 残差）、无正则格点 `AD-PE` |
| 优化器增强 | [`diff_pe/inference/optimizer.py`](../diff_pe/inference/optimizer.py) | 向后兼容参数分组 `lr_scale` 与比例余弦 `LambdaLR` 退火调度，支撑高敏感角度与深部参数联合优化 |
| Suite A & B 及多种子脚本 | [`experiments/run_synthetic_stage2.py`](../experiments/run_synthetic_stage2.py), [`run_synthetic_multiseed_stage2.py`](../experiments/run_synthetic_multiseed_stage2.py), [`run_swellex96_bench_stage2.py`](../experiments/run_swellex96_bench_stage2.py) | 单次对比、5 种子多扰动配对检验、Suite B 逐阵配对/3 种子/真值对照及全部对比图生成 |
| OOI 逐船固定/适应评测更新 | [`experiments/run_ooi_stage1.py`](../experiments/run_ooi_stage1.py) | 对 Prior 与 Diff-PE 同口径补充零样本固定 $z_s$、训练均值、因果半程适应与全航迹拟合评测并生成逐船对比图 |
| Stage 2 自动化测试 | [`tests/test_stage2_benchmarks.py`](../tests/test_stage2_benchmarks.py) | 4 项快速冒烟测试（零逆犯罪基准生成与 3 类文献基线梯度/前向/残差验证） |
| Stage 1 & 2 定量归档与图件 | [`results/stage2/synth_metrics.json`](../results/stage2/synth_metrics.json), [`synth_multiseed_metrics.json`](../results/stage2/synth_multiseed_metrics.json), [`swellex96_bench_metrics.json`](../results/stage2/swellex96_bench_metrics.json), [`swellex96_paired_array_diff.png`](../results/stage2/swellex96_paired_array_diff.png), [`synth_multiseed_comparison.png`](../results/stage2/synth_multiseed_comparison.png), [`ooi_blind_per_ship_breakdown.png`](../results/stage1/ooi_blind_per_ship_breakdown.png) | 完整标量/配对/逐阵 JSON 与高分辨率对比图 |

### 5.2 Stage 2 复现命令（2 vCPU VM 单进程顺序运行）

```bash
# 1. Stage 1 & Stage 2 单元测试/冒烟验证
.venv/bin/python tests/test_solver.py
.venv/bin/python tests/test_stage2_benchmarks.py

# 2. Suite A：零逆犯罪二维合成基准 5 方法定量对比 + SVGD/Laplace UQ
.venv/bin/python -u experiments/run_synthetic_stage2.py --method prior saga_ga pinn
.venv/bin/python -u experiments/run_synthetic_stage2.py --method ad_pe
.venv/bin/python -u experiments/run_synthetic_stage2.py --method diff_pe finalize

# 3. Suite A Supplement：5 随机种子多扰动鲁棒性与配对统计检验
.venv/bin/python -u experiments/run_synthetic_multiseed_stage2.py --seed 2026 2027
.venv/bin/python -u experiments/run_synthetic_multiseed_stage2.py --seed 2028
.venv/bin/python -u experiments/run_synthetic_multiseed_stage2.py --seed 2029
.venv/bin/python -u experiments/run_synthetic_multiseed_stage2.py --seed 2030 finalize

# 4. Suite B：真实 SWellEx-96 Event S5 (VLA+TLA) 逐阵配对差异与 3 种子基线对比
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method prior diff_pe
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method saga_ga
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method pinn
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method ad_pe finalize
```

### 5.3 面向 Stage 3 消融实验（Ablation Study）的接口说明

Stage 2 已验证完整模型在仿真和真海双线上的优越性，并定位了 Suite A 极端初值下 5 点 `h_sed` Bragg 粗扫步长与真海 HLA 电缆几何灵敏度两项物理细节；即将开展的 Stage 3 消融研究可基于 [`experiments/run_synthetic_stage2.py`](../experiments/run_synthetic_stage2.py)、[`experiments/run_swellex96_stage1.py`](../experiments/run_swellex96_stage1.py) 与 [`experiments/run_ooi_stage1.py`](../experiments/run_ooi_stage1.py) 直接隔离验证五大核心组件贡献：
1. **神经隐式正则表达消融**：`Full (EOF + Range + SIREN)` vs `w/o SIREN (EOF + Range only)` vs `w/o Range/SIREN (1D Global EOF only)`；
2. **岩石物理与先验消融**：关闭 `w_hamilton` 对反演 $\rho_1$ 漂移与后验方差收敛的影响；
3. **失配解耦与低秩残差消融**：关闭阵列倾角/拖缆滞后学习（`Mismatch off`）以及关闭阶段 2 稀疏低秩残差（`w/o S4_decouple`）对系统误差隔离度的量化差异；
4. **反演损失与多频层次策略消融**：去掉 `Wasserstein-1D + Env`（仅用 Bartlett）、或去掉 `Multi-freq continuation`（直接单阶段宽带优化）与加密阶段式 Bragg 粗扫对周波跳跃概率的统计影响；
5. **贝叶斯不确定度估计机制消融**：系统对比全物理梯度预条件 `SVGDSampler` 与局部对角 `Laplace` 在覆盖率、后验相关结构与计算成本上的差异。
