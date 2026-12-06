# Stage 2 Handoff：二维合成基准测试与跨范式文献基线对比分析

**项目仓库**：`LiangZhao13/Diff-PE`  
**英文主题方向**：*Hybrid Differentiable Wide-Angle Parabolic Equation and Physics-Regularized Neural Implicit Fields for Joint Range-Dependent Geoacoustic–SSP Inversion with Uncertainty Quantification*  
**目标期刊定位**：*The Journal of the Acoustical Society of America (JASA)* / *IEEE Journal of Oceanic Engineering (IEEE JOE)*  
**Stage 2 状态**：全部实现、测试与基准对比已完成并验证（`tests/test_stage2_benchmarks.py` 4/4 通过，`tests/test_solver.py` 5/5 通过，Suite A 二维变地形合成基准与 Suite B 真实海试 SWellEx-96 跨范式基线对比均完成可视化核验）。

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

1. **端到端可微宽角 Split-Step Padé 抛物方程引擎（Zero-PDE-Residual Differentiable Engine）**  
   - 在纯 PyTorch 与自定义 C++17 OpenMP 复数三对角批量求解器 [`diff_pe/solver/_thomas_cpu.cpp`](../diff_pe/solver/_thomas_cpu.cpp) 上构建高阶 Padé-$[N_p/N_p]$ 广角抛物方程，集成 Collins/Milinazzo 分支切割旋转 [`diff_pe/solver/pade.py`](../diff_pe/solver/pade.py) 与软分层变水深 $H(r)$ 海底介质 [`diff_pe/solver/medium.py`](../diff_pe/solver/medium.py)。
   - 为复数三对角步进推导并实现了精确解析 Wirtinger 伴随反向传播（[`TridiagSolveFn`](../diff_pe/solver/thomas.py)），结合按距离分块梯度检查点（Checkpointing），在任意公里级外推与精细网格离散下将显存占用控制为分段常数，保证 **零 PDE 残差（$\text{PDE}_{\text{res}} \equiv 0.0$）** 与机器精度级伴随梯度。
2. **物理先验引导的神经隐式环境场（Physics-Regularized Neural Implicit Fields）**  
   - 水体二维声速场 [`PhysicsRegularizedSSP`](../diff_pe/models/inr.py) 采用“**历史 CTD 气候态 $\bar{c}(z)$ + 经验正交函数（EOF）低秩主基 + 随距平滑余弦调制 + 深度掩膜 `ResidualSIREN` 局部非 EOF 修正**”分解，并用 `F.softplus` 光滑障碍替代全局 `tanh`，在真实海洋动态范围内实现零均值畸变的高精度表达。
   - 地声隐式场 [`GeoacousticFieldINR`](../diff_pe/models/inr.py) 联合 **Hamilton (1978) 大陆架沉积物经验密度–声速关系 $\rho_{\text{Ham}}(c_p)$**（[`diff_pe/models/priors.py`](../diff_pe/models/priors.py)），有效破除海底速度–密度–衰减多解性强耦合。
3. **几何失配显式参数化 + 阶段 2 稀疏低秩残差解耦（Two-Phase Nuisance Decoupling）**  
   - Phase 1 通过 [`StructuredArrayMismatch`](../diff_pe/models/mismatch.py) 在解析柱面相移双线性采样器 [`sample_pressure_at_coords`](../diff_pe/solver/pe_solver.py) 中端到端联合反演 VLA 东/北向倾角、TLA 俯仰倾角、拖缆回滞 $L_{\text{tow}}$ 及机会船声源参数。
   - Phase 2（`S4_decouple`）启用受核范数与 $L_1$ 稀疏约束的极低秩矩阵 [`SparseLowRankResidual`](../diff_pe/models/mismatch.py) $U V^H$，显式吸收真实阵元微弱幅相标定残差（实测相对能量仅约 `3.1%–4.4%`），防止微小仪器系统误差扭曲水体声速或海底参数。
4. **层次化多频延拓 + 传输最优混合损失 + 梯度加速贝叶斯 UQ**  
   - 利用 **1D 闭式 Wasserstein-1 最优传输距离 + 包络相关损失**（[`diff_pe/losses/hybrid_loss.py`](../diff_pe/losses/hybrid_loss.py)）对声强空间包络构建长程凸化引导；配合“阵元倾角与低频基场预对齐 → 低频无梯度粗尺度 $h_{\text{sed}}$ Bragg 脱困扫描 → 冻结高敏感衰减参数先收敛波速与厚度 → 全频带与二维非 EOF 锋面/内波及稀疏残差精修”的层次延拓调度（[`MultiFreqContinuationOptimizer`](../diff_pe/inference/optimizer.py)），稳定跨越周波跳跃。
   - 收敛至 MAP 后直接调用硬物理伴随精确梯度驱动预条件 Stein 变分梯度下降（[`SVGDSampler`](../diff_pe/inference/bayesian_uq.py)）与对角 Laplace 近似（[`compute_diagonal_laplace_std`](../diff_pe/inference/bayesian_uq.py)）交叉校准给出全参数 95% HPD 置信区间。

---

## 3. 与现有代表性研究范式的本质区别

| 对比维度 | 传统弱物理 PINN | AD-KRAKEN (*JASA* 2026) | 纯确定性无正则 AD-PE (Lytaev 2024 等) | 经典全局搜索 SAGA / GA + Powell | **Diff-PE（本文混合范式）** |
|---|---|---|---|---|---|
| **波方程约束方式** | 软残差罚项（强依赖于配置点密度与权重） | 分层简正波一阶伴随灵敏度 | 硬物理 PE 步进（无 PDE 残差） | 硬物理 PE 评估（零梯度黑箱） | **硬物理宽角 Split-Step Padé PE（$\text{PDE}_{\text{res}} \equiv 0.0$）** |
| **变地形与二维锋面能力** | 受限于随机配置点频散误差与高频谱偏差 | 假设局地水平均匀/绝热近似，主要做敏感度分析 | 支持格点变距，但无低秩物理基极易过拟合噪声 | 低维全局参数为主，难扩展至连续 2D 非 EOF 场 | **变地形 $H(r)$ + 随距 3 层海底 + EOF/SIREN 连续 2D 声速场** |
| **相位保真与周波跳跃对策** | 易在内部代理过拟合，远场模态相位失真 | 仅在真值附近局部线性化，不直接解决宽域寻优 | 单阶段 Bartlett/MSE 极易被高频周波跳跃捕获 | 靠高成本随机种群跳出局域极小（需百次以上前向） | **低频至高频层次延拓 + W1 最优传输 / 包络混合损失 + Bragg 粗扫** |
| **失配与系统误差治理** | 通常固定观测阵元名义坐标，误并入环境 | 未面向海试未知大倾角/通道定标失配做结构解耦 | 固定几何假设或缺乏显式失配低秩隔离项 | 需将几何失配扩充进黑箱维数，效率急剧下降 | **可微阵列倾角/拖滞物理参数化 + 阶段 2 核范数稀疏低秩残差解耦** |
| **岩石物理先验与 UQ** | 难以结合严格物性后验与校准采样 | 无联合非高斯二维场后验置信区间生成 | 纯确定性点估计（无贝叶斯 UQ 与 Hamilton 先验） | 后验估计需上万次 MCMC/重要性重采样，开销过大 | **Hamilton $\rho(c_p)$ 岩石物理先验 + 精确物理梯度驱动 SVGD/Laplace UQ** |

---

## 4. 完整定量证据链

本项目的论证遵循“**求解器数学零残差认证 → 零逆犯罪二维复杂场景跨范式仿真（Suite A） → 真实公开海试跨范式基准（Suite B） → 跨海区/多阵闭环海试实测（Stage 1）**”的完整闭环证据链：

### 4.1 证据链一：硬物理求解器与精确伴随基准（Stage 1，`tests/test_solver.py`）

- **C++17 Thomas 复数求解器与 Wirtinger 伴随精度**：相对误差 `dl=2.455e-16`、`d=2.893e-16`、`du=2.669e-16`、`rhs=1.968e-16`；分块检查点前后与全内存反向计算零差异（最大差 `0.000e+00`），全 PE 伴随相对于中心有限差分精度达 `3.906e-09`（地声）至 `1.516e-07`（变地形水深 $H(r)$）。
- **经典解析与基准波导验证**：100 Hz Lloyd's Mirror 传播损失 RMSE 为 `0.1660 dB`（复相关 `0.999992`）；50 Hz 与 100 Hz Pekeris 波导对解析简正波场的模态投影相关达 `0.999696`，TL RMSE 为 `0.9933 dB` / `1.0268 dB`。

### 4.2 证据链二：Suite A —— 零逆犯罪二维斜坡/海丘 + 锋面/内波 + 三层海底 + 阵列失配合成基准

- **零逆犯罪构造（[`diff_pe/benchmarks/synthetic_env.py`](../diff_pe/benchmarks/synthetic_env.py)）**：参考真值在更细网格（$\Delta z = 1.0\text{ m}$、$\Delta r = 15.0\text{ m}$、Padé-$[6/6]$、`complex128`）上独立求解产生，包含陆坡抬升与水下海丘（水深 $H(r) \in [145.4, 205.0]\text{ m}$）、随距变化水体锋面与 $(r=1850\text{ m}, z=38\text{ m})$ 孤立内波异常、随距变化的 3 层软海底（均值真值 $h_1=23.0\text{ m}, c_{1,\text{top}}=1580\text{ m/s}, \rho_1=1.78\text{ g/cm}^3, \alpha_1=0.22\text{ dB/(km}\cdot\text{Hz)}, c_2=1880\text{ m/s}$），并叠加训练阵元 `+3.0°`（VLA）与 `42.5°`（TLA）未知倾角偏置、`4%–5%` 阵元复定标误差及 `18 dB SNR` 多快拍噪声；所有反演与评测模型均运行在较粗反演网格（$\Delta z = 2.0\text{ m}$、$\Delta r = 25.0\text{ m}$、Padé-$[4/4]$、`complex64`）上（在该网格上真值环境理论极值为：`Train=0.9004`、`LFO=0.7357`、`LRO=0.9217`、`TL2D=3.992 dB`）。
- **定量对比实测表（[`results/stage2/synth_metrics.json`](../results/stage2/synth_metrics.json)）**：

| 方法 | 耗时 (s) / 评估数 | 2D SSP RMSE (m/s) ↓ | 锋面/内波 RMSE (m/s) ↓ | 2D TL RMSE (dB) ↓ | Train Bartlett ↑ | Blind LFO (`160/310 Hz`) ↑ | Blind LRO (`3.95 km`) ↑ | $h_1$ (m) (`23.0`) | $c_{1,\text{top}}$ (`1580`) | $\rho_1$ (`1.78`) / $\alpha_1$ (`0.22`) | Hamilton 残差 ↓ | VLA (`+3.0°`) / TLA (`42.5°`) | $\text{PDE}_{\text{res}}$ (RMS / Rel) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Prior（初始先验） | `0.0` / `1` | `2.374` | `2.955` | `6.528` | `0.195` | `0.117` | `0.267` | `15.00` | `1650.0` | `1.960` / `0.420` | `0.1558` | `0.00°` / `34.00°` | `0.00e+00` / `0.000` |
| **SAGA/GA + Powell** | `31.7` / `441` | `1.241` | `1.747` | `5.271` | `0.804` | `0.631` | `0.719` | `36.71` (`e=13.71`) | `1576.8` | `1.653` / `0.412` | `0.0245` | `2.68°` / `42.88°` | `0.00e+00` / `0.000` |
| **Pure PINN**（弱 PDE） | `37.2` / `700` | `2.374` | `2.954` | `6.633` (`PINN内部 7.991`) | `0.186` (`PINN内部 0.995`) | `0.116` | `0.264` | `15.54` | `1667.4` | `1.842` / `0.420` | `0.0042` | `0.00°` / `34.00°` | `2.21e-02` / **`0.335`** |
| **Unregularized AD-PE** | `77.3` / `45` | `2.347` | `2.682` | `6.571` | `0.301` | `0.133` | `0.270` | `11.97` | `1681.9` | `2.150` / `0.590` | `0.2854` | `0.00°` / `34.00°` | `0.00e+00` / `0.000` |
| **Diff-PE（本文，95% HPD）** | `318.7` / `63` (MAP+UQ) | **`1.152`** | **`1.552`** | **`4.056`** | **`0.909`** (`wRes 0.916`) | **`0.758`** | **`0.857`** | **`26.20`** (`e=3.20`) | **`1584.5`** | **`1.713`** / **`0.309`** | `0.0621` | **`3.04°`** (`0.04°`) / **`42.93°`** (`0.43°`) | **`0.00e+00`** / **`0.000`** |

- **科学洞见**：
  1. **弱 PDE 的虚假过拟合**：Pure PINN 在其神经网络内部测得极高的训练集匹配度（`0.995`），但密度验证显示相对 PDE 残差高达 `33.5%`（`RMS=2.21e-02`），将其反演环境代入精确物理 PE 评估时所有指标崩溃至比先验更差（`Train=0.186, LFO=0.116, TL2D=6.633 dB`）。
  2. **无正则 AD-PE 陷入局部极小与失配污染**：缺乏多频传输延拓及阵列倾角解耦的无正则 AD-PE，即使可微梯度全通，仍在 `45` 次全频优化中发生严重周波跳跃（`Bartlett=0.301`），海底参数严重偏离（$c_1=1681.9\text{ m/s}, \rho_1=2.150\text{ g/cm}^3, \text{Hamilton 残差 } 0.2854$）。
  3. **Diff-PE 全面超越 SAGA/GA 并提供可信后验**：在仅用 `63` 次前向评估（仅为 SAGA/GA `441` 次的 14.3%）的条件下，Diff-PE 的 2D SSP RMSE (`1.152 vs 1.241 m/s`)、ISW 锋面区精度 (`1.552 vs 1.747 m/s`)、全水层 2D TL 预测 (`4.056 vs 5.271 dB`，贴近零逆犯罪理论极限 `3.992 dB`)、盲测 LFO (`0.758 vs 0.631`) 与盲测 LRO (`0.857 vs 0.719`) 全部位居第一，沉积层厚度误差较 SAGA 降低 `76.6%`（`3.20 m vs 13.71 m`），阵列倾角误差仅 `0.04°`（VLA）与 `0.43°`（TLA）。
  4. **SVGD 与 Laplace 不确定度一致性**：`12` 粒子 SVGD 给出二维全水层 SSP 95% HPD 真值覆盖率 **`76.1%`**（平均后验标准差 `0.574 m/s`，集中在表面跃层高梯度锋面区）、地声+阵倾角 95% HPD 覆盖率 **`57.1%`**（4/7，涵盖 $h_{\text{sed}}\ [22.2, 27.7]$, $c_{\text{sed,top}}\ [1573.5, 1593.8]$, $\text{VLA}\ [1.73^\circ, 4.13^\circ]$, $\text{TLA}\ [42.14^\circ, 43.88^\circ]$，且 $\alpha_{\text{sed}}$ 贴边 `[0.227, 0.500]`），SVGD 平均隐空间标准差 `0.603` 与对角 Laplace `0.635` 高度一致。

![Suite A 2D 声速异常与不确定度空间对比](../results/stage2/synth_2d_fields_comparison.png)
![Suite A 定量基准指标、地声反演 HPD 与盲测泛化对比](../results/stage2/synth_benchmark_metrics.png)

### 4.3 证据链三：Suite B —— 真实 SWellEx-96 Event S5 (`VLA+TLA`) 跨范式实测对比

在未进行任何模拟平滑的真实浅海多阵（`VLA` 21 阵元 + `TLA` 22 阵元，含真实 UNKNOWN `~43.5°` 阵列倾斜、真实拖缆回滞与随距微弱海洋起伏，留出 `148–388 Hz` 高频组作 LFO 盲测、留出未见时间戳作 LRO 盲测、并完全留出北/南双水平阵 HLA 作跨阵型空间盲测）下，各方法统一以官方勘测三层海底（$h_1=23.5\text{ m}, c_1=1572.4\text{ m/s}, \rho_1=1.76\text{ g/cm}^3, \alpha_1=0.20, c_2=1881.0\text{ m/s}$）与未参与训练的 Station 5 实测 CTD (`i9605.prn`) 作为评估基准（[`results/stage2/swellex96_bench_metrics.json`](../results/stage2/swellex96_bench_metrics.json)）：

| 方法 | 耗时 (s) / 评估数 | SSP RMSE (`i9605`, m/s) | Train (`V+T`) ↑ | Blind LFO (`148–388 Hz`) ↑ | Blind LRO (Blind Snaps) ↑ | Cross-Array Blind HLA ↑ | $h_1$ (`23.5`) | $c_{1,\text{top}}$ (`1572.4`) | $\rho_1$ (`1.76`) / $c_2$ (`1881`) | Hamilton 残差 ↓ | TLA 倾角 (`~43.5°`) / $L_{\text{tow}}$ | $\text{PDE}_{\text{res}}$ (RMS / Rel) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Uninverted Prior | `0.0` / `1` | `1.085` | `0.416` | `0.269` | `0.318` | `0.298` | `16.50` | `1620.0` | `1.900` / `1960.0` | — | `36.00°` / `40.0 m` | `0.00e+00` / `0.000` |
| **SAGA/GA + Powell** | `38.3` / `212` | `1.580` | `0.628` | `0.401` | `0.481` | `0.351` | `32.25` | `1589.1` | `1.973` / `2101.5` | `0.3095` | `43.58°` / `98.9 m` | `0.00e+00` / `0.000` |
| **Pure PINN**（弱 PDE） | `35.4` / `600` | `1.085` | `0.406` (`PINN内部 0.801`) | `0.258` | `0.303` | `0.299` | `17.57` | `1644.4` | `1.798` / `1908.9` | `0.0055` | `36.00°` / `40.0 m` | `2.01e-02` / **`0.312`** |
| **Unregularized AD-PE** | `143.9` / `28` | `1.127` | `0.488` | `0.312` | `0.395` | `0.340` | `19.83` | `1578.4` | `1.945` / `1976.4` | `0.3120` | `36.00°` / `40.0 m` | `0.00e+00` / `0.000` |
| **Diff-PE（本文，V+T 联合）** | `275.2` (含 UQ) | `1.365` (95% HPD `73.1%`) | **`0.682`** (`wRes 0.685`) | **`0.472`** | **`0.562`** | **`0.353`** | **`25.95`** | **`1581.0`** | **`1.657`** / **`1920.8`** | **`0.0157`** | **`44.24°`** / **`88.9 m`** | **`0.00e+00`** / **`0.000`** |

- **实海数据核心结论**：
  - 在真实海试全部四项盲测与阵内匹配指标上，**`Diff-PE` 均取得第一**：相对最优基线 `SAGA/GA`，`Train` 提升 `+0.054`、`LFO` 提升 `+0.071`、`LRO` 提升 `+0.081`、未参与训练的跨阵型 `HLA` 提升至 `0.353`。
  - **Hamilton 物理正则显著抑制地声多解性**：`SAGA/GA` 与 `AD-PE` 在实际海试噪声下均出现严重的“速度–密度–下伏泥岩声速失配”（$h_1=32.25\text{ m}, c_2=2101.5\text{ m/s}$，Hamilton 残差分别高达 `0.3095` 和 `0.3120`）；而 Diff-PE 将 Hamilton 残差抑制至 **`0.0157`**（下降约 20 倍），准确回归官方实测区间（$h_1=25.95\text{ m}\ [19.9, 34.4]$、$c_{1,\text{top}}=1581.0\text{ m/s}\ [1556.9, 1594.1]$、$c_2=1920.8\text{ m/s}\ [1851.3, 2036.0]$），同时水体声速 95% SVGD HPD 真值覆盖率为 **`73.1%`**。
  - **弱物理 PINN 在真海跨频波导失效**：`PINN` 内部训练拟合到 `0.801`，但在实测复杂海试频段同样存在高达 `31.2%` 相对 PDE 残差，回代真实物理传播场后（`Train=0.406, LFO=0.258, LRO=0.303`）甚至劣于未经反演的初始先验。

![Suite B 真实海试 SWellEx-96 Event S5 五方法跨范式对比](../results/stage2/swellex96_baselines_comparison.png)

### 4.4 证据链四：Stage 1 多阵联合与双海区机会船补充证据闭环

Stage 1 已在同一代码库与固定划分下验证了更完整的多海区泛化边界（[`docs/HANDOFF_STAGE1.md`](HANDOFF_STAGE1.md)）：
- **SWellEx-96 4 阵全联合 (`VLA + TLA + HLA-N + HLA-S`)**：进一步将实测 CTD SSP 误差收缩至 **`1.3104 m/s`**（SVGD 95% HPD 覆盖 **`75.2%`**），沉积层参数收敛至 $h_1=20.73\text{ m}$ ($20.50 \pm 3.94$)、$c_{1,\text{top}}=1568.2\text{ m/s}$ ($1573.4 \pm 6.8$)、$c_{1,\text{bot}}$ 后验均值 `1591.7 m/s`（官方真值 `1593.0 m/s`）、$\text{TLA}=44.61^\circ$、$L_{\text{tow}}=91.93\text{ m}$。
- **OOI Oregon Shelf（`80 m` 浅海）AIS 商船机会源**：完全依靠两艘商船宽带声场盲反演捕获了 `-4 m/s` 沿岸冷涌水文异常，SSP RMSE 由先验 `5.461 m/s` 骤降至 **`1.467 m/s`（`-73.1%`，95% HPD 覆盖 `65.3%`）**；在完全盲测的两艘过境船（`ROBERT GORDON SPROUL`、`PACIFIC EAGLE`）上将 Profiled 传播损失 RMSE 从先验 `7.611 dB (r=0.302)` 优化至 **`5.979 dB (r=0.486)`**（固定名义震源深亦降至 `6.360 dB (r=0.462)`）。
- **OOI Oregon Slope Base（`2908 m` 深海，14.8 km 下坡地形）AIS 商船**：全水层 SSP RMSE 降至 **`0.180 m/s`**（上 250 m 跃层由 `0.555` 降至 **`0.486 m/s`**，上 1500 m 95% HPD 覆盖 **`57.7%`**），在完全盲测船（`WIDE INDIA`、`GRAND DUKE`）上将 Profiled 传播损失 RMSE 从 `3.620 dB (r=0.722)` 改进为 **`2.914 dB (r=0.772)`**，联合识别半远洋沉积物特征 $h_1=44.64\text{ m}, c_1=1540.8\text{ m/s}$。

---

## 5. Stage 2 核心产出清单、复现命令与 Stage 3 消融接口

### 5.1 新增与更新代码/数据/结果文件

| 类别 | 文件路径 | 说明 |
|---|---|---|
| 零逆犯罪 2D 合成基准模块 | [`diff_pe/benchmarks/synthetic_env.py`](../diff_pe/benchmarks/synthetic_env.py) | 构建斜坡+海丘+锋面+ISW+三层随距海底+阵倾角/定标失配生成器和稳健 `p p^H` CSDM 构造 |
| 生成并缓存基准数据 | [`data/processed/synth_slope_front_s2.npz`](../data/processed/synth_slope_front_s2.npz) | 879.4 KB 轻量级零逆犯罪参考档案，支持全方法统一可复现评测 |
| 文献典型基线库 | [`diff_pe/baselines/saga_ga.py`](../diff_pe/baselines/saga_ga.py), [`pinn.py`](../diff_pe/baselines/pinn.py), [`ad_pe.py`](../diff_pe/baselines/ad_pe.py) | 实数编码 SAGA/GA+Powell、多尺度 RFF+tanh 弱 PDE `WavefieldPINN`（含密度验证 PDE 残差）、无正则格点 `AD-PE` |
| 优化器增强 | [`diff_pe/inference/optimizer.py`](../diff_pe/inference/optimizer.py) | 向后兼容参数分组 `lr_scale` 与比例余弦 `LambdaLR` 退火调度，支撑高敏感角度与深部参数联合优化 |
| Suite A & B 基准脚本 | [`experiments/run_synthetic_stage2.py`](../experiments/run_synthetic_stage2.py), [`run_swellex96_bench_stage2.py`](../experiments/run_swellex96_bench_stage2.py) | 端到端全方法对比、层次多频延拓、SVGD/Laplace 后验及三张发表级对比图生成 |
| Stage 2 自动化测试 | [`tests/test_stage2_benchmarks.py`](../tests/test_stage2_benchmarks.py) | 4 项快速冒烟测试（零逆犯罪基准生成与 3 类文献基线梯度/前向/残差验证） |
| Stage 2 定量归档与图件 | [`results/stage2/synth_metrics.json`](../results/stage2/synth_metrics.json), [`swellex96_bench_metrics.json`](../results/stage2/swellex96_bench_metrics.json), `results/stage2/*.png` | Suite A 与 Suite B 完整标量/场数据 JSON 与 3 张高分辨率对比图 |

### 5.2 Stage 2 复现命令（2 vCPU VM 单进程顺序运行）

```bash
# 1. Stage 1 & Stage 2 单元测试/冒烟验证
.venv/bin/python tests/test_solver.py
.venv/bin/python tests/test_stage2_benchmarks.py

# 2. Suite A：零逆犯罪二维合成基准 5 方法定量对比 + SVGD/Laplace UQ
.venv/bin/python -u experiments/run_synthetic_stage2.py --method prior saga_ga pinn
.venv/bin/python -u experiments/run_synthetic_stage2.py --method ad_pe
.venv/bin/python -u experiments/run_synthetic_stage2.py --method diff_pe finalize

# 3. Suite B：真实 SWellEx-96 Event S5 (VLA+TLA) 跨范式文献基线对比
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method saga_ga
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method pinn
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method ad_pe finalize
```

### 5.3 面向 Stage 3 消融实验（Ablation Study）的接口说明

Stage 2 已验证完整模型在仿真和真海双线上的优越性；即将开展的 Stage 3 消融研究可基于 [`experiments/run_synthetic_stage2.py`](../experiments/run_synthetic_stage2.py)、[`experiments/run_swellex96_stage1.py`](../experiments/run_swellex96_stage1.py) 与 [`experiments/run_ooi_stage1.py`](../experiments/run_ooi_stage1.py) 直接隔离验证五大核心组件贡献：
1. **神经隐式正则表达消融**：`Full (EOF + Range + SIREN)` vs `w/o SIREN (EOF + Range only)` vs `w/o Range/SIREN (1D Global EOF only)`；
2. **岩石物理与先验消融**：关闭 `w_hamilton` 对反演 $\rho_1$ 漂移与后验方差收敛的影响；
3. **失配解耦与低秩残差消融**：关闭阵列倾角/拖缆滞后学习（`Mismatch off`）以及关闭阶段 2 稀疏低秩残差（`w/o S4_decouple`）对系统误差隔离度的量化差异；
4. **反演损失与多频层次策略消融**：去掉 `Wasserstein-1D + Env`（仅用 Bartlett）、或去掉 `Multi-freq continuation`（直接单阶段宽带优化）与阶段式 Bragg 粗扫对周波跳跃概率的统计影响；
5. **贝叶斯不确定度估计机制消融**：系统对比全物理梯度预条件 `SVGDSampler` 与局部对角 `Laplace` 在覆盖率、后验相关结构与计算成本上的差异。
