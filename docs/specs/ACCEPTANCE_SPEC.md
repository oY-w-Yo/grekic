# GreKIC · Acceptance Spec

按[设计共识](../CONSENSUS.md)、[数学规格](MATHEMATICAL_SPEC.md#m1)和[工程规格](ENGINEERING_SPEC.md#construction)判定。算例可换用能区分相同错误的输入。指定的历史存档、回归案例及跨项目工作流保留各自的覆盖要求。下文示例的行号从 0 开始。

[判定与证据](#criteria) · [A. 研究工作流](#workflows) · [B. Solver](#solvers) · [C. Greedy algorithm](#greedy) · [D. 数学组件](#components) · [E. 数值基础](#numerics)

<a id="criteria"></a>

## 判定与证据

1. 对照每项承诺，说明前提、实际输入、独立预期、允许的差异及核对位置。身份、顺序、必需调用、状态变化、失败类别及规定的精确值按对应约定判断。实现路径开放时核对共同满足的关系。
2. 连续量在看候选结果前按[误差尺度](#numerics)确定单位、逐项或范数判据、容差及参照自身误差。依据不足时列明尚不能判定的对象。不得以调宽容差、更换触发条件或删除旧断言来掩盖偏差。
3. 留下能复核判断的版本、运行环境、输入及配置、推导或可复现命令、原始结果和差异位置。单包、跨项目和研究结论分别报告。明确区分未运行、缺少依据、明确不符与通过。
4. 通过须有证据支持适用的硬性约束和规定的覆盖范围。沿用已有证据时明确对应版本、适用条件及变化是否影响结论。变化触及前提、计算或使用方时，定向复验受影响的部分。

### 安装与公开接口

本轮 baseline 为 2027-01-01 架构审查前冻结的工作树，基于 `3895414`，含当时的直接 prediction 改动。核实实际加载版本和这些改动。按 Consensus §5 区分新接口、明确取消的能力及仍需保护的行为。

- 从安装后的包核验 `grekic.__file__`，在源码树外运行单包测试。核对 `src/grekic/`、setuptools、Python 3.10 起的版本要求、NumPy 唯一运行时依赖及[各模块职责和依赖方向](ENGINEERING_SPEC.md#construction)。
- 仅用 `grekic` 顶层完成两个 solver、具体 kernels、内置 selection rules、`Operator` 和 `KernelExpansion` 的常规使用。分别从 `grekic.kernel`、`grekic.greedy`、`grekic.analysis`、`grekic.utils` 实测开发与独立计算入口。跨入口同名对象检查 identity。检查 `_Solver`、`fit_greedy_model` 和 `GreedyFitResult` 的内部边界。
- 按 Consensus §5 迁移表逐项核对旧 import、参数、attributes、旧 full save 引用的 module paths 及替代入口。检查源码、API、测试名和文档中的旧数学统称及缩写已按对象替换。检查旧具名 spatial derivative 与相应 diagonal methods 已退出公开接口。BEGKC 及跨包验证用 `op_` 或 partial derivatives 接替旧调用，保留独立数学参照。保留 `grekic.interpolation.interpolator`，读档能力按 A4 和 B6 分别取证。`PolynomialKernel` 及 `"polynomial"` 工厂选项保持移除，涉及它们的旧存档由原版本读取。

### 旧行为与测试组织

**旧测试的行为保障必须继承，具体断言可以在有明确依据时演进。** 本轮同时重构测试体系。保留有效的回归保障，重新审视现有测试的职责、组织和取舍。旧文件划分、函数名和用例数量不限定目标结构。

除明确批准的行为变更或有证据的错误预期外，既有行为继续受保护。适用的旧测试在新测试接替前须保持通过。已失效的触发条件可替换，需验证新条件确实触发待检行为。合并、拆分、重写或移除测试时，须能说明原先验证了什么、由哪些测试接替，或哪一项预期因何失效。不能为迁就实现而削弱正确的数学预期。

旧测试依赖私有字段或已取消的入口时，查明原有保障，以仍适用的实际行为接替。原有数值精确断言先保留，失败时定位首个差异，核查实现、参照及计算顺序后再判断。允许舍入差异本身不足以提前放宽断言。

| 类别 | 组织依据 | 核验目标 |
|---|---|---|
| 模块单元测试（unit tests） | 按代码模块组织 | 直接调用函数或类，核对其核心行为，包括局部数学结果、输入输出、边界、异常和状态变化 |
| 分层行为测试 | 按已确认的 A 至 E 层行为规范组织 | 从数学定义、设计约定与研究需求独立确定预期，核验研究工作流、solver、greedy algorithm、数学组件和数值基础 |

- **证据复用。** 两类测试分别组织。已有断言足以验证某项规范时，维护一份并标明它覆盖的行为与适用条件。只覆盖其中一部分时，补验尚无依据的部分。输入相同而能发现不同错误的测试可分别保留。

在 `tests/behavior/` 下维护测试专用的共享数学参照。复用独立 QR 投影、已选子系统直接求解、kernel 的解析导数等计算。具体用例负责选择问题、给出输入和理论前提、确定比较尺度并作出断言。

参照计算独立于被核验的 GreKIC 计算路径。用手算小例、解析解或另一种独立算法核对共享公式自身。简单且只用一次的期望值可直接写在用例中。

**Package-level testing。** 各包维护自身的 `tests/unit/` 与 `tests/behavior/`。只验证一个包的数学性质时，即使计算成本较高，测试仍归该包，执行频率单独安排。

**单包默认执行范围。** 在 GreKIC 根目录运行 `pytest` 时执行全部单包测试，包含标记为 `slow` 的高成本用例。快速检查用 `pytest -m "not slow"`，仅运行高成本用例用 `pytest -m slow`。按目录筛选和按计算成本筛选可以组合。测试所属类别与计算成本分别记录。

**Cross-package validation。** `Codebase/cross_package_validation/` 与各包目录并列。涉及多个包协作的行为规范、验收入口和结果核对逻辑由相关项目共用。任一参与包变更时，复用同一组联合验收要求，记录实际使用的各包版本。

PU-GK 论文的跨库验收由该目录提供共同入口。原始实验脚本、数据和 45 份实际存档留在 `Research/projects/localized_kernel_framework/`。GreKIC 与 PUM 先后重构时，分别按已约定的版本组合核验。

**C 层和 D 层均须能脱离两个 solver 独立验收。** 通过单包测试直接核验算法递推与数学组件，公开的独立入口另查实际调用。

从规格逐项核对证据能否识别对应错误，再从旧测试反查原有保障及接替位置。两条路径如果共用同一公式，相同的结果只支持入口一致性，另用独立参照检查数学值。

### Greedy path 与连续数值的兼容性

固定问题、candidate 顺序、实际配置和规则状态。先定位首个分歧，区分设计改变、已确认修正、舍入与执行错误。决策稳定时要求一致。若计算误差足以改变排序或阈值比较，给出实际比较量、差距、误差依据及后续影响。

| 决策 | 必须保护的行为 | 数值敏感时可能有差异的结果 |
|---|---|---|
| Selection | score、定义域、排序与并列规则 | 近并列时的 selected index |
| Stopping | 判据、比较方式和时机 | 靠近阈值时的 terminal iteration |
| Model selection | metric、方向与并列规则 | 近并列时的 retained iteration |

每次运行按实际计算的量严格执行规则。验收容差不进入算法。分歧成立后，沿各自有序 prefix 重新核验 residual、power、后续决策、retained model 和研究结论。只对照最终 prediction 无法检验 greedy path。

同一独立的 selected index set 上，可按原始 index 对齐 kernel coefficients。逐列比较 Newton basis 和 Newton coefficients 另须对齐加入顺序和尺度。PUSM 等下游会直接使用 coefficients，须单独验证。精确值如重合点的 squared distance 和成功更新后已选位置的 squared power 精确为零。其他量按 E 逐项考虑条件性与舍入，避免全包统一 `rtol`、`atol`。高 condition number 本身不足以判定失败或解释任意偏差。

<a id="workflows"></a>

## A. 研究工作流

### A1 应用

对同一 retained model $s_I$，在[原始问题](ENGINEERING_SPEC.md#d)上核验以下三个层次。$V_I$ 为 selected Riesz representers 张成的空间。等式指精确算术，浮点验收按 E。

| 层次 | Interpolation | Collocation |
|---|---|---|
| Selected conditions | $s_I(x_i)=y_i$ | $\lambda_i(s_I)=y_i$。以 global index 区分同点不同 functionals |
| 全部 candidates | 逐项核对 $y_j-s_I(x_j)$ 与独立子系统解 | 逐组核对 $y_j-\lambda_j(s_I)$ 和独立解。开启 condition normalization 时逐行换算尺度 |
| 独立 evaluation | 核验训练集外的 function values，目标已知时另查 pointwise error | 核验 function values 及其他受支持的 functional values，包括与训练不同的 operators |

对来自 $f\in\mathcal H_K$ 的精确 conditions，独立核验 projection。覆盖 $f\in V_I$ 时由空间包含和唯一性得到的全域精确恢复，以及 $f\notin V_I$ 时的有限空间逼近。对适用的 $\lambda$（含 point evaluation functional）核验

$$
|\lambda(f-s_I)|\leq \|f-s_I\|_{\mathcal H_K}P_I(\lambda).
$$

只有有限组相容 conditions 时，核验相应 candidate residual bound，避免外推到其他位置。

**Linear PDE collocation。** 用 Method of Manufactured Solutions，从解析解 $u$ 独立推导 $f=\mathcal Lu$ 和 $g=\mathcal Bu$。分别在独立 interior points 和各类 boundary points 检查 PDE residual $f-\mathcal Ls_I$、boundary residual $g-\mathcal Bs_I$，另行核验 solution error $u-s_I$。同样覆盖 $u\in V_I$ 和 $u\in\mathcal H_K\setminus V_I$。从离散 residual 推断连续 solution error 需另证问题的适定性和稳定性等前提。

### A2 路径、收敛与稳定性

用有序 preselection、完整 History 和 result summary 还原选择顺序、更新前后 metrics、停止原因和实际用于 prediction 的模型。用原问题、配置和规则状态按 prefix 独立重算全部合法 candidates 的比较量，如 $f/P$ 的 score。只读胜者 score 无法验证最大性。History 无需保存逐步向量。

固定 kernel 和尺度，按嵌套空间验证精确算术下每个固定 functional 的 power 及固定 candidate pool 的 maximum remaining power 单调不增。精确 RKHS 数据下 RKHS norm of the error 也单调不增。RMS residual、maximum absolute residual 与独立测试集误差均可上升。测试集误差要在对应 prefix 上另算。若需回看 retained iteration 之后的 state，用相同设置改为 `keep_last`、`retain_fit_state=True` 重跑，先核对路径。

比较不同 budget $M$ 时，分别标出 preselection 数量 $m$、terminal iteration $T$、retained iteration $t_*$ 及对应的 expansion size，$m+t_*\le m+T\le M$。不同 budget 的 retained models 未必是连续 prefixes。

**误差分解。** 固定 $I$。令 $s_I$ 为精确解，$\widetilde s_I$ 为实际 coefficients 定义的数学展开，$\widehat s_I(x)$ 为返回的浮点结果。依次区分 approximation、construction 和 evaluation 的误差。

$$
f(x)-\widehat s_I(x)
=(f(x)-s_I(x))+(s_I(x)-\widetilde s_I(x))+(\widetilde s_I(x)-\widehat s_I(x)).
$$

固定存档跨版本求值只隔离 evaluation 的差异。误差估计另需独立参照。由外部选定 matrix 与尺度调用 `estimate_cond(A)`，用扰动实验和高精度结果分析敏感性。

**数值稳定性的回归案例。** 保留 PU-GK 第 6.2 节重跑中暴露的病态算例及其高精度参照。对固定 prefix 核验同一个数学子问题，另行核对自由运行时的完整路径和结果。新的路径若在此前已经分歧，不能把原 prefix 的高精度数值直接套用到新 prefix 上。

| 案例 | 核验重点 |
|---|---|
| 全局第 3,287 步 | 固定共同的 3,286 个 centers，对照全候选直接求解和两个争议候选的高精度 residual。区分 score 计算误差与规则执行错误 |
| 第 161、114、128 号局部模型 | 固定各自分歧前的有序 prefix，对全部剩余候选独立重算 residual，核对领先候选、score 间隔和实际选择 |
| 第 114 号局部模型的保留决策 | 分别核对规则是否选取历史中的最优步、历史指标能否准确反映插值子问题，以及已存展开和实际预测的误差 |

回归依据是数学定义、独立计算与可解释的数值偏差。历史浮点 selection 和保留步记录实际行为，不直接作为数学正确性的唯一判据。

#### 性能与计算路径

固定有代表性的 workload，对齐数据、kernel、规则、budget、精度、保留状态、硬件与并行度，说明预热、重复、计时边界及波动。分别按相同规模及相同评价数据达到给定精度的成本比较。`fit_time_sec` 包括输入处理、preselection、全部 $T$ 步、model selection 和交付。`predict_time_sec` 包括输入检查和求值。若扩展 200 步而保留 120 步，空集起步的 prediction 只用 120 项。单独测量 `evaluate`、运行峰值与拟合后常驻内存。PU-GK 分开评估局部拟合与总耗时，并行 wall time 由外层测量。

对照本轮 baseline，检查两个 solver 的直接 prediction、Collocation 逐列计算和固定 operators 的复用。计时结合实际工作量和调用证据，不预设提速比例。完整论文实验主要用于正确性复现。收尾后以新版为 baseline 的专项 profiling 另行开展，包括 custom kernel 的 `diagonal`、`op_cross_diagonal` 逐点 fallback 在 initialization 与完整 `fit()` 中的成本。

选取超过实际分块规模的请求，以显式 matrix 对照数值，以调用范围、分配记录或代码路径检查默认分块。对普通和 operator evaluation 分别覆盖 product、prediction、expansion。检查直到全选时 Greedy 也只取 diagonal 和所需 columns，不额外组装或逐列积存完整 candidate Gram matrix。区分 Newton 工作区、下游 cache 和显式请求的 matrix。

### A3 组件与策略扩展

- 从只实现 `eval` 的 custom kernel 完成 Interpolation，再扩展到只提供部分有序 derivative formulas 的 Collocation。独立推导训练和求值所需的 pairings，覆盖训练可行而某项 evaluation 缺公式的情形，按 D 核对。
- 两个 solver 均用 custom selection rule 和 model selection rule。preselection 3 项后扩展 10 步，选模收到第 0 至 10 步，History 只有 10 条。若保留第 4 步，用 7 项独立解核对交付，terminal expansion size 为 13。仅更换有效选模规则时，路径、停止原因和完整 History 保持一致。
- 对同一 fixed linear problem，从同一初态和规则状态连续扩展 20 步，与先 8 步再 12 步对照。避免提前停止，按累计规模核对 C 的全部量。第二次 `run_greedy_process` 的 `max_steps=12`，首末记录的 `(iteration, n_selected)` 分别为 `(1, 9)` 和 `(12, 20)`。
- 用 NGKC 场景检验独立入口。重新 linearize 后用新 operators、target values 和继承顺序重建 initial model，budget 等于继承数量时只解该模型。跨问题只复用仍有效的 blocks 或 columns。同一问题内，用完整 initial model 初始化下游 workspace。Observer 从原有 $n$ 列 `state.basis_values[j, :n]`、同尺度 column 和 record 的 normalization factor、Newton coefficient 增量维护 $V_{ik}=N_k(x_i)$ 与 $w_{n+1}(X)=w_n(X)+a_{n+1}N_{n+1}(X)$，对照独立重算。构造 nonlinear residual 和 linear residual 会选不同 index 的输入，检查 custom rule 依前者选择，Newton coefficient 与递推仍用后者。NGKC 迁移与 adaptive relinearization 不在本轮范围。
- 直接构造 `KernelExpansion`，按 D 检验。取 $K(x,y)=e^{-(x-y)^2}$，按 $u(0),u'(0)$ 排列，给 $c=(1,1)$。由 Riesz representers $(g,2xg)$、$g=e^{-x^2}$ 得 $s(x)=(1+2x)g$，$s'(x)=(2-2x-4x^2)g$。另用相应问题的 Newton basis $(g,\sqrt2 xg)$ 和 $a=(1,\sqrt2)$ 核对内部计算。

<a id="archive"></a>

### A4 跨项目研究复现

**执行范围。** PU-GK 全部论文实验在保护范围内。沿用原实验的 PUM `e3af0c3`、脚本、输入与配置作为参照，标明实际版本组合及迁移调整，核实环境实际加载的 GreKIC。区分论文环境、兼容基线和候选版本。

| 判定 | 参照与处理 |
|---|---|
| 论文结果复现 | 保留论文原始环境（GreKIC `0e5601b`）作为复现入口。逐项对照原文的数字和结论，明确列出哪些定量陈述在新环境中无法复现 |
| 本轮重构兼容性 | 以本轮冻结工作树为对照。若重构后延续了已有行为，独立核验支持相应数学决策，且已查明并确认既有差异，则该差异本身不阻止 GreKIC 通过验收。本轮新增的显著差异仍须逐项查明原因并单独确认 |

#### A4.1 存档求值

45 份实际存档支撑论文第 6.2 节的图 5 和表 3。验收时，逐项核对论文陈述与定量依据。

| 层次 | 验收依据 |
|---|---|
| 存档完整性 | 13 份全局模型和 32 份 PUM 模型全部直接加载。保持原始文件不变，分别记录实际加载的 GreKIC 和 PUM 版本 |
| 数值兼容性 | 使用原 90,000 点测试网格和 evaluation 顺序。逐模型核对保留规模、预测向量、RMSE 和原实验的 condition number 统计，记录最大逐点差异及其位置。对 condition number 说明正且有限的估计覆盖范围 |
| 科学陈述 | 按原图表的配置与预算序列，逐项核验容量利用率、全局误差平台、局部方法的误差趋势、改善倍数、condition number 变化及表中数值。原始存档不能单独验证训练过程与耗时，这些陈述需用重跑和独立计时补充 |

**数值复现和数学正确性分别核验。** 同一模型跨版本求值用于分离求值差异。从原训练数据重新拟合，比较 selection、停止、保留 prefix、系数及测试网格上的结果。比较不同版本时分别标明论文环境、重构基线及重构后版本，避免把已经存在的差异归因于本轮重构。

使用解析解、独立直接求解或高精度计算验证数学行为。在可追踪的 prefix 上分别核对 selection 及模型选择是否遵循输入记录，以及记录中的 residual 和 power 是否准确反映相应插值子问题。相同输入产生相同输出只能证明该项结果可复现。

逐份读取原件并复算。专项只覆盖这 45 份历史模型。新文件的保存与重载另按 [B6](#persistence) 核对。

#### A4.2 实验流程与重新拟合

完整流程的参照为从空缓存出发运行 34 步。允许合并不同构建的实跑记录覆盖这 34 步，并在优化后定向复验。逐步标明实际构建、输入、结果和复用依据。曲面实验明确区分原件与去掉无效零偏移的副本，分别说明能支持的结论。该例外不改变存档逐份复算的要求。

**论文结果分三层核验。**

| 层次 | 要求 |
|---|---|
| 数值结果 | 对照图表背后的数据，按 greedy path 与连续数值结果的原则核对误差、模型规模、condition number 及几何指标等 |
| 科学结论 | 逐项核对结论及其定量依据，包括方法间的比较、改善幅度和随实验参数变化的趋势。比较方向相同仍须核对幅度 |
| 计算性能 | 在可比的运行条件下独立评估性能回归，考虑环境和计时波动。涉及并行效率与可扩展性的结论也须核对其依据 |

**显著变化须单独审查并确认。** 说明变化原因、影响的图表及科学结论。即便变化源于正确的数值修正，也须在确认影响后才能判定论文实验兼容。不得为复现原论文数字保留已知的数学错误。

**第 6.2 节的既有差异。** 历史重新拟合中，论文版与当时的 `d42e234` 分别保留 5,575 和 3,002 个全局 centers，测试 RMSE 改善倍数分别为 11.29582 和 13.34428。共同 prefix 的独立复核支持当时的基线在第 3,287 步对两个争议候选的选择。若新版延续该结果，按已确认的既有差异记录，明确说明新环境从头拟合未复现原文约 11 倍的数字。该决定不改变 45 份实际存档的验收要求，也不能据此推断其他实验已复现。

#### A4.3 下游接入与迁移

各类保留真实跨包工作流，沿实际调用路径验证受保护的数学行为，记录参与包的版本、适配与独立参照。区别旧接口检查、真实工作流复算和 A3 单包场景。

| 用途 | 核验重点 |
|---|---|
| PUM 调用 solver | 核对 `GreKApproximator` 的 `store_cond`、旧 `solver.estimate_cond()` 与 `predict_time_sec` 读取。显式选定 matrix 和尺度复算统计。PU-GK 对各 subdomain 从 kernel coefficients 独立计算 `l2_norm` 和 `linf_norm` 后汇总 distribution。Prefix 核验由 retained state 读取 Newton 数据，另作独立数值对照 |
| PUSM 保留 local solution | 对照外部重建结果、独立直接解和独立 `KernelExpansion` 的 function values 与 functional values。Domain 检查归下游。旧 workaround 不要求公开 normalized coefficients 或 normalization factors |
| 复用数学组件 | 按 BEGKC 的 weight 和 PUSM nonlinear recovery 所需的 operators 核对独立 kernel matrix 与导数。检查 `nonlinear_optimal_recovery` 中 `supports_shared_cross_columns()` 对默认 registry 的依赖，验证实际共享的 columns 对应同一数学请求 |

PUM、PUSM 可调整，BEGKC 可重做接入。下游自身完整算法和论文表述由对应项目处理。

<a id="solvers"></a>

## B. Solver

按[输入和尺度](ENGINEERING_SPEC.md#d)、[模型交付](ENGINEERING_SPEC.md#g)及[研究记录](ENGINEERING_SPEC.md#h)对两个 solver 分别取证。用相同有序 point evaluation conditions、kernel、尺度、preselection 和规则交叉核验路径、停止、保留、预测及 metrics。两者共用的计算另用独立参照。

### B1 输入、配置与尺度

- 用位置和名称分别传入 `kernel`、`selection_rule` 和 `max_centers` 或 `max_functionals`。检查必填、其余 keyword-only、两类 rule object，以及 `fit(X, y, ...)` 和 `fit(X, L, y, ...)` 各自的 keyword-only 选项。构造时赋值与拟合前改值分别检查。核实 `fit_config_` 按开始时实际生效的选项和默认值生成原类型 dictionary，事后修改配置不改变 snapshot。
- 直接构造 `TrainingData(X, y)`。Collocation 分别用单个 `Operator` 和序列，核对 group 数量、行数、维度、names 和默认 group index。`Group` 只含 `X`、`L`，`CollocationData` 的 groups、拼接 targets、offsets 和 names 与输入一致。按 E 检查有限实值、正规模与逐行对应。保留原始行序与 indices，允许同一 point 上不同 functionals。判重、清洗与一般验秩归调用者。
- 用未入选的超阶 functional 检查组装前拒绝。对无全局 strict positive definiteness 保证但所需子系统独立的情形核对实际计算。
- 仅 Collocation 有 `normalize_conditions`，默认 `False`。开启时逐项检查有限正 $s_i=\sqrt{G_{ii}}$、$\widehat y_i=y_i/s_i$、精确单位 diagonal 和双侧缩放的 columns。追踪 preselection、selection、递推、stopping、model selection 到交付前均在同一尺度。用非零 target value 除后舍零的输入检验 `_divide_by_scales()` 在 target normalization 阶段即报告数值范围错误。确认取消 `normalize_selection_only` 和逐步 `raw_*`。用可表示的非零常数逐行同步缩放 condition 两侧，核对同一 prefix 的函数、absolute residual 和 power。只依赖不变量的规则在稳定决策下应保持路径及选模结果。与未开启时的路径可不同。

**带符号的选模指标。** 取 $G=I_2,y=(2,1)^\top$，开启 normalization，空集起步，用 $f$-greedy 走两步。第一条 condition 两侧同乘 $-1$ 后，顺序仍为 `[0,1]`，Newton coefficients 从 $(2,1)$ 变为 $(-2,1)$。`best_score` 若指定 `coefficient`，应从保留第 2 步改为保留第 1 步。

**同点不同 functionals。** 取 $K(x,z)=e^{-2(x-z)^2}$，原点按 $u(0),u'(0)$ 排列，$y=(3,4)^\top$。独立求导得 $G=\operatorname{diag}(1,4)$。空集起步，用 $f$-greedy，budget 2，仅启用 `residual_max_tol=3.5`，保留末步。

| `normalize_conditions` | 首次 absolute residual | 首步后用于停止的 maximum absolute residual | 加入序列 |
|---|---|---:|---|
| `False` | $(3,4)$ | 3 | `[1]` |
| `True` | $(3,2)$ | 2 | `[0]` |

若只在 selection 时缩放，选 0 后会误用 4 继续扩展。另设 `preselected_indices=[0]`，关闭 accuracy stopping，保留末步。独立参照中第 0 步两种尺度的 RMS residual 分别为 $2\sqrt2$ 和 $\sqrt2$。`keep_last` 在此无需为第 0 步补算 metrics。第 1 步的 selected absolute residual、selected power、normalization factor、Newton coefficient 分别为 $(4,2,2,2)$ 和 $(2,1,1,2)$。两次交付的原始 kernel coefficients 均为 $(3,1)$。

#### 非对角项的双侧 scaling

将上一例的一阶导数移到 $z=1/2$，点值仍在原点。令 $q=e^{-1/2}$。右变量求导给出 $G_{01}=-2q$。取 $S=\operatorname{diag}(1,2)$，得

$$
G=\begin{pmatrix}1&-2q\\-2q&4\end{pmatrix},\qquad
S^{-1}GS^{-1}=\begin{pmatrix}1&-q\\-q&1\end{pmatrix}.
$$

检查两个指定 columns 的方向、行序与双侧 scaling。保留两项时按原始 index 对齐，两次的 kernel coefficients 均应为 $G^{-1}y$。只检查单位 diagonal 无法发现所有 scaling 错误。

### B2 拟合与失败

设 $N$ 为 candidate 数量。成功时 `fit()` 返回原实例，`is_fitted_` 为真，$0\le T\le\min(M-m,N-m)$。区分以下结果。

| 情形 | 判据 |
|---|---|
| 正常停止而 $m=T=0$ | 两个 solver 抛 `ValueError`，说明首次扩展未成功的原因。用首个 selected power 恰等于 `power_tol` 触发。检查未取列、未调用 model selection、未发布空模型或空 History。独立 loop 可正常返回零步 |
| 正常停止而 $m>0,T=0$ | 选模配置有效时保留完整 initial model，History 存在且为空。覆盖 budget 用完、初始 accuracy 达标和无法继续扩展 |
| $T>0$ | 按 C 分别核对终点和 retained prefix。完整 History 包括 $t_*$ 之后的成功步骤 |
| 输入、preselection、公式、规则、observer、数值更新、back substitution、尺度还原或结束输出失败 | 整次失败，保留异常原因。数值失败检查 stage、运算、已成功构造的数量及可确定的 iteration 和 index。检查未发布部分模型、History、summary 或 failure state，修正后可在原实例重试 |
| 首次成功后再次拟合 | 立即抛 `RuntimeError`，已发布模型、History、state、summary 和最近 prediction 记录保持不变 |

在最后的交付阶段注入失败，核对模型、History、配置、数据概况及必要输出均准备成功后统一发布。JSON conversion 不参与拟合。可复现的失败若已有完整非空 prefix，可缩短 budget，以 `keep_last` 和 `retain_fit_state=True` 重跑核对。

### B3 Retained model

按 selection order 记 $J=(i_1,\ldots,i_n)$。`n_selected_terminal_` 为 $m+T$，`retained_iteration_` 为 $t_*$，`n_selected_` 为 $n=m+t_*$，读取规模无需复制 array。`selected_indices_` 恰为全部 preselection 及前 $t_*$ 次扩展。核对 `selected_centers_` 或 `selected_points_` 的 `(n,d)` 行序和 `selected_kernel_coefficients_`，两种 `retain_fit_state` 设置都应可读。

- 按原始问题独立组装并解 $G_{J,J}c=y_J$。从 $B$ 取 $L=B[J,:n]$，核对 $L^\top D c=a$，$D$ 为相应 $s_i$ 的 diagonal matrix，未开启 condition normalization 时取单位阵。常规拟合只对 retained prefix 做一次 back substitution，沿用既定运算顺序。启用时只在此后由 Collocation 还原一次原始 coefficients，得到有限 `float64`，见[除法边界](#underflow)。
- 用不同长度的 groups、同点不同 functionals 和交错顺序。若两组区间分别为 $[0,2)$ 和 $[2,5)$，取 $J=(4,1,2,0)$。公开的 selected arrays 按 $J$ 对齐。交付时按区间做一次 boolean mask 分组，组内对应 `(1,0)` 与 `(4,2)`。逐行核对 points、operators、原始尺度 coefficients 同步排列。重复 prediction 不重新分组。
- 拟合后改变原输入及后续配置，核对模型、prediction 和已保留 snapshot。按需取得的各次 solution 可独立使用。检查既定的独立性，不以统一 array 包装或一律深拷贝为判据。

#### 终点系数无法直接截短

取 $X=(0,1,2)$，以精确可表示的 $1,1/2,1/16$ 分别给出距离 $0,1,2$ 上的 kernel values，亦即此点集上 $K(x,z)=2^{-(x-z)^2}$ 的值。直接用这三个数构造 block，避免经 `exp` 舍入后改变并列。取目标 $y=(1,3/2,-15/16)$。preselected index 0，总预算 2，采用 $f$-greedy 和默认选模规则 `keep_best_rmax`。Collocation 用同一组 point evaluation conditions。

第 0 步的函数为 $K(\cdot,0)$，residual 为 $(0,1,-1)$。两个未选项同分且 power 均为正，按原索引选 1。两个 centers 的直接解为

$$
\begin{pmatrix}1&1/2\\1/2&1\end{pmatrix}
\binom{c_1}{c_2}=\binom{1}{3/2},
\qquad (c_1,c_2)=(1/3,4/3).
$$

第三点的预测为 $11/16$，residual 为 $-13/8$。maximum absolute residual 从 $1$ 增到 $13/8$，所以 $T=1$ 而 $t_*=0$。两个 solver 都应交付 **1 个系数，值为 1**。在 $X$ 上预测为 $(1,1/2,1/16)$。若误截终点系数，首点就只得到 $1/3$。若误用终点整个模型，第三点会得到 $11/16$。两个偏差可分别定位。

该例 History 只有一条，`iteration=1`、`n_selected=2`。保留 state 时也只能核验第 0 步。若外部显式对两步的 Gram matrices 调用 `estimate_cond`，分别得到 1 和 3。

### B4 Prediction 与 evaluation

对 `(q,d)` 的有限实坐标，按原序返回 `(q,)`，含重复行。空点值请求 `(0,d)` 返回 `(0,)`。未拟合时拒绝调用。形状、维度、复数或非有限输入按 E 核对。外部公式的原始返回值在 slicing、broadcasting 前检查。先成功预测，再制造失败，核对上次成功记录和模型仍可用。

独立计算 $Q_{jk}=\mu_j(v_{i_k})$ 时按展开列定位相应 Riesz representer。以 $Qc$ 核对 selected conditions 和独立 evaluation points，分别比较整批、分块与重排还原。逐行参数随行选取，公式缺失按实际请求判断。另查调用路径。

- Interpolation 直接使用拟合时 kernel 的 `eval_prod(X, S, c)`，检查自定义覆写生效。
- Collocation 用已分组数据做 block evaluation。按 solver 的 operator 在前的 `evaluate(M, Z)` 顺序核验，区别于 `expansion.evaluate(Z, M)`。点值与 `predict` 按同一数学定义比较。
- 两个 solver 的常规 `fit` 和 `predict` 检查直接路径，另按需调用 `get_kernel_expansion()` 对照，覆盖未保留 state 的情形。

### B5 History、summary 和 verification

1. `len(history)`、`records`、`get_field_values(name)` 与 `records_to_dicts()` 对应全部 $T$ 条 scalar records。逐条按 C 核对时点和求解尺度。只有成功扩展写入后调用一次 `step_observer(record)`。比较默认 `None`、与 `verbose` 单独或同时启用、改变 `report_every` 的情况。默认 `verbose=False, report_every=10`。输出频率不改变 observer 调用。用不可 pickle 的 callback 验证该次调用后未被 solver、`fit_config_` 和存档持有。
2. `retained_quality_` 在 $t_*>0$ 时取该条 record 的三项 Diagnostics，在 $t_*=0$ 时只含实际已算的 initial metrics。覆盖 `keep_last` 且无 accuracy stopping 所需指标、默认只需 `residual_max`、custom rule 另需其他指标。$T=0$ 复用 retained quality，$T>0$ 的 terminal quality 取最后一条 record。核对没有另设 `terminal_quality_` 或 `meets_tolerance`。
3. `result_summary()` 的 `solver_type`、`data`、`config`、`fit_time_sec`、`stop_reason` 对应实际记录。`initial_model` 只有 `n_selected=m`。`terminal_model` 有 `n_selected`、`quality`。`retained_model` 有 `iteration`、`n_selected`、`selected_indices`、`kernel_coefficients` 和 `quality`，按 selection order 核对，不含 coefficient statistics。`history` 覆盖全部 $T$ 步，零步为空列表。导出不补算。
4. `predict_summary()` 首次成功前抛 `RuntimeError`。仅保留最近一次成功 `predict()` 的 `n_points`、`n_selected` 和 `predict_time_sec`，与直接读取计时一致。失败调用、`evaluate` 和 verification 不覆盖，不保存 prediction values。

**摘要与原始记录。** 分别构造负无穷 log score、可表示的正负无穷摘要字段和缺值，检查 History 与严格 JSON 的不同表示。存在整数编码上限时，在配置与保留步之后的历史中分别检查边界内外的整数，含 score、log score 及正负号。拟合和选模按原值完成，仅超限值在摘要中使用对应标记。

在同一嵌套配置中混用正常值、NumPy 值、集合、NaN、只能转成文本及不能取得文本的对象，另查转为文本后同名的键。对严格 JSON 往返结果，逐项核对替代表示、相邻正常值和完整历史。修改返回内容后再次生成，核对原模型、历史、实际配置及最近预测记录保持不变。

**保留范围。** 默认 `retain_fit_state=False`，检查拟合后无额外完整输入副本与 numerical state。设为 `True` 时，分别核对 `training_data_`、`collocation_data_` 和截至 $t_*$ 的 `retained_state_`。用 `at_iteration`、`slice_prefix` 按对应参数回看，区分空集初值和已完成全部 preselection 的第 0 步。较早 prefix 的 residual、squared power 仅在需要 state 时恢复。$t>t_*$ 的 records 不代表仍持有相应 basis columns。

**按需 verification。** 从 `grekic.analysis` 调用 `verify_iteration(solver, t)`，覆盖 $0\le t\le t_*$，越界步号在有 state 时抛 `ValueError`。追踪正常拟合没有逐步 verification 或 condition number 计算。

- 按 selection order 取 prefix 的 triangular block、Newton coefficients 和 normalization factors。更早的非空 prefix 独立做 back substitution 和相应尺度还原，禁止截短交付的 kernel coefficients。无需重建完整 Gram matrix。
- 在原始训练 points 或 functionals 上，独立核对两种 expansion 的实际 evaluation results，逐行验算 discrepancy（Newton 减 kernel）和 global index。用含显著非零差异的例子区分符号、错行与错误置零。仅对同一求解尺度上已记录的同名 residual metrics 作对照。第 0 步无 History record，不补造。浮点差异本身不要求为零，数学正确性按独立参照与 E 另判。
- 成功与失败均核对模型、History、prediction 记录、停止与保留结果不变。

**非零 discrepancy 的参照例。** 取 linear kernel，$h=2^{-27}$，$w=1/2+h$，依次用 $e_1,e_2,(1/2,w,h)$ 三个 points，$y=(0,0,h)^\top$。Preselect 前两行，扩展一步并用 `keep_last`。为复现下述路径，对 diagonal 和第三列使用相同的 $g=1/2+h+2h^2$。按 binary64 就近舍入、并列取偶，先算 $w^2+h^2$ 再加 $1/4$ 可精确得到 $g$。若先算 $1/4+w^2$ 再加 $h^2$，则可能在扩展前就失去正的 squared power。用准确的 $g$，逐项扣减得 $(g-1/4)-w^2=h^2$，先求和再扣减却得 $g-(1/4+w^2)=2h^2$。此时 selected power 为 $h$，实际 Newton diagonal 为 $2h$，Newton coefficient 为 1。

用实际 diagonal 回代得 $c=(-1/2,-w,1)^\top/(2h)$。在第三行，Newton 求值得 $2h$，将 kernel 的三个乘积精确求和再舍入得 $h/2$，故 discrepancy 为 $3h/2$。这些值对应上述运算顺序。其他求和顺序按两条路径的实际结果核对符号和大小。

<a id="underflow"></a>

#### 同一非零系数在不同除法中丢失

取 linear kernel $K(p,q)=p^\top q$，两点 $(x,0),(1,1)$，$x=2^{500}$，目标为 $(2^{-100},Y)$。令 $a=2^{-600}$。`preselected_indices=[0]`，总预算 2，精度停止关闭，选 `keep_last` 并保留拟合状态。两点独立，直接解为

$$
c_1=Y-a,\qquad c_0=(2a-Y)/x.
$$

| 条件 | 末步 | 核验第 0 步时首个丢失位置 |
| --- | --- | --- |
| 关闭 condition normalization，$Y=2^{-599}$ | $c=(0,a)$，真零合法 | 求解尺度三角回代，非零分子 $a$ 除以 $x$ 得 $2^{-1100}$，舍入为零 |
| 开启 condition normalization，$Y=2^{-200}$ | 原始系数约为 $(-2^{-700},2^{-200})$，均有限非零 | 三角因子为 $[1]$，求解尺度系数 $a$ 可表示。仅在还原原始尺度时 $a/x$ 舍入为零 |

两例均先得到有效的末步模型。按[prefix 核验](ENGINEERING_SPEC.md#h)，`verify_iteration(solver, 0)` 须抛出 `FloatingPointError`，指出第 0 步及对应运算，不返回报告。对照调用前后的已拟合状态、预测、历史及末步核验能力。若把总预算改为 1，只交付发生上述损失的单项模型，则在[拟合交付](ENGINEERING_SPEC.md#g)时失败。另核对[内积提前下溢](MATHEMATICAL_SPEC.md#m3)的已知限制，区分除法前已经成为零的分子。

<a id="persistence"></a>

### B6 保存与重载

逐一验证省略 mode、`mode="compact"`、原生 pickle 和 `mode="full"`。用 B3、B4 的独立参照核对重载后的模型、独立 expansion 和新输入求值。所有模式均保留一次成功拟合限制。核对 full save 前的运行时警告。保存不改变原实例或后续默认模式。模拟保存失败，原文件受保护，目标不存在时无可误认为成功的残缺文件。

| 模式 | 核验内容 |
|---|---|
| Compact | retained model、`is_fitted_`、`fit_time_sec`、`stop_reason_`、`n_selected_terminal_`、`retained_iteration_`、`retained_quality_`、`fit_config_`。已有 quality 直接可读。无完整输入、GreedyState、History 和此前 prediction 记录。可再次 compact save。`result_summary()` 和 full save 抛 `RuntimeError`，保护原文件 |
| Full | 另存 History、fit diagnostics、最近成功的 prediction 记录和仍持有的输入及 retained state。覆盖 $T=0$ 的空 History，区别于 compact 缺少 History。分别检验保留及释放 state 的拟合，后者不能通过 full save 恢复 state |

未保留 state 的原实例及两种重载，或原有 state 仅经 compact save 重载，访问 `retained_state_` 和 verification 时核对 `RuntimeError`、缺失原因与恢复提示。失败后 prediction 仍可用。旧存档的实际跨版本求值另按 [A4](#archive) 核对。

<a id="greedy"></a>

## C. Greedy algorithm

脱离 solver 检查[构造](ENGINEERING_SPEC.md#e)和[决策](ENGINEERING_SPEC.md#f)。用 keyword-only 参数调用 `run_greedy_process`，由外部持有 `GreedyState`，提供同序同尺度的 `column(j)`。检查 `GreedyProcessResult` 的 state 为原对象，candidate 数来自 `state.residual`，`max_steps` 为追加预算，History 只含本次成功扩展，`iteration` 从 1 起，`n_selected` 累计。按 A3 验证续算。核对两个 solver 的内部入口共用这份 loop，独立入口外层自行处理 initialization、preselection、model selection 与 back substitution。

**独立数学参照。** 可在欧氏空间显式给定 Riesz representers，按行组成 $W$，令 $G=WW^\top$、$y=Wf$。每个有效 prefix 按加入顺序抽取 $W_I$，对 $W_I^\top=QR$ 作正对角薄 QR 分解。用 $Q$ 的正交投影核对全部候选，不调用被审查的 Newton 递推生成期望结果。

$$
B=WQ,\qquad L=R^\top,\qquad a=Q^\top f,\qquad
r=W(f-Qa),\qquad P_i^2=\lVert w_i-QQ^\top w_i\rVert^2.
$$

这里 $w_i$ 为第 $i$ 行的转置。空 prefix 的投影为零。一般 functionals 用已选子系统的直接解与投影交叉核验。数值敏感时提高参照精度，区分固定 prefix 的运算误差与路径决策发生分歧。

每个有效 prefix 按[数学前提](MATHEMATICAL_SPEC.md#m2)核对 $G_{I,I}=LL^\top$、正交性、projection、interpolation conditions、能量和单调性。相减接近零时按原运算尺度核对绝对误差。区分 selected power 和实际 Newton diagonal。

### Ordered preselection

省略、`None`、空序列从空集开始，$r=y$、$q=\operatorname{diag}G$。检查一维 integer array、混合 Python 和 NumPy 整数，拒绝 `set`、`frozenset`、非法维数和越界。调用方保证不重复。取

$$
W=\begin{pmatrix}2&0&0\\3/2&1/2&0\\0&0&1\end{pmatrix},\qquad I_0=\{0,1,2\}.
$$

给定 `[0,1,2]`，先取 0 后两项 squared power 为 $1/4,1$，仍按 1、2 加入。另给 `[2,0,1]`，检查两条路径的实际顺序、对应 QR 和独立解。总 budget 为 3 时 $m=3,T=0$。超预算或任一项无法构造均失败。整个 preselection 无逐项停止、选模、record 或 observer。

逐步检查初始 diagonal、剩余 squared power 和实际 Newton diagonal，任一非正或非有限则失败。另以 $(1,0),(1,2^{-26})$ 为两行构造 $W$，按行序加入，第二项相对 squared power 不超过 machine epsilon 且为正，应警告并继续。另查预警判据，例如 $q_j=2^{-1064},G_{jj}=2^{30}$ 均为正，binary64 的商舍入为零，仍应预警，不能据此拒绝该项。不能由数值失败推断 linear dependence。此阶段不使用 `power_tol`。

### Selection、更新与失败时点

- 对 `select(abs_residual, power, selected_mask)` 按全部合法 candidates 独立验算 $\beta=0$、$0<\beta<1$、$\beta=1$、$1<\beta<\infty$、$\beta=\infty$。区分已选、未选且零 power、未选且正 power。内置规则完全并列先取正 power 再取最小原 index。唯一最高分但零 power 时仍按适用的定义域选择。$\beta>1$ 只允许正 power，尚有未选项却无合法分母时独立调用报错，loop 正常停止。
- 对比内置、继承覆写及独立 custom rule。检查实际调用、返回的有效未选 index 与同一列、规则自定并列及异常传播。Record 的 selected index、absolute residual、power、score 与 log score 取更新前的实际值。用改写传入临时数组的 custom rule 核对 state 和记录不受改写影响。
- 按有 budget 的 `for` loop、提前停止的 `break` 和主循环三项 Diagnostics 及稳定的 `rms()` 检查计算路径。首次选择前准备 absolute residual、power，每个所需 state 只算一次，更新后的 Diagnostics 与下次 selection 复用。预分配 F-order 的 $B$，检查优先以 $B[:,n]$ 作输出，已有列及只读或可写 cache 提供的原始列不被改写。
- 按 QR 核对新列 $b$ 和符号。普通扩展复用 selected power $p$ 作 normalization factor，record 保留该值和带符号的 $a=r_j/p$。原位依次更新 $r\gets r-ab$、$q\gets\max(q-b^2,0)$。$q_j$ 精确置零，保留未选项的微小正值及实际递推的 residual。只有成功更新才增加 `n_selected`。
- 以非有限新列、更新中的 overflow 和 invalid operation 分别检查失败。异常后工作数组可能部分更新，无回滚或从该 state 续算要求。与正常停止区分。仅 Newton coefficient 本次除法允许非零分子 underflow 为零，例如 $r_j=2^{-600},p=2^{500}$，核对实际零 coefficient 与保留的 residual。交付阶段按 B5。

取 $G=\operatorname{diag}(4,1)$、$y=(-4,1)^\top$，以 P-greedy 从空集开始，预算 2，`power_tol=1`。首项 $p=2$、$a_1=-2$。下一项 $p=1$ 恰等于阈值，停止于一项，第二步不写入记录。若改为 preselection 两项，在配置有效时可完整初始化，普通扩展阈值不参与判断。

另可用受控故障检验失败行为。保持同一问题和阈值，仅在请求第二列时故意返回零列。此时阈值检查应先停止，根本不会请求第二列。再将阈值改为 0，此时才会取到故障列。该列与给定对角不一致，不能作为合法 kernel 的数学反例。它只用于确认收到非正实际对角时，普通步警告停止，不改选其他 candidate，不改变有效 prefix，preselection 阶段则整体失败。

### Diagnostics、stopping 与 model selection

验收时在每步更新后按全部 candidates 独立重算 `residual_max`、`residual_rmse` 和 `power_max`。`residual_tol`、`residual_max_tol`、`power_max_tol` 分别比较 RMS residual、maximum absolute residual、maximum remaining power。各项默认 0 关闭，全关闭时即使 residual 全零也不触发 accuracy stopping。实现只比较已有 scalars。覆盖单项、默认 `all`、`any`、等号和回升。非空第 0 步仅算启用的 stopping 和 model selection 所需指标，空集起步省略。没有其他原因先触发时 budget 用尽优先于 candidates 耗尽，仍有 budget 却已全选报告 `all_candidates_selected`。另查 `power_tol` 默认 `1e-14` 与 accuracy stopping 的区别。

**精度停止原因。** 对照 [Engineering §f](ENGINEERING_SPEC.md#f)，仅启用 `residual_tol` 时达标报 `residual_too_small`，其他精度达标报 `accuracy_reached`。用 $G=I_2,y=(1,0)^\top$ 和 $f$-greedy，依次只开 `residual_tol=0.25`、只开 `residual_max_tol=0.25`、同时开 `residual_tol=0.25` 和 `power_max_tol=0.5` 且取 `any`。选中行 0 后 residual 为零，maximum remaining power 为 1，第三种只有 RMS residual 达标，仍报 `accuracy_reached`。分别从空集扩展和指定 `[0]` 开始，覆盖剩余 budget 和恰好用尽两种情况。核对独立 loop、两侧 `stop_reason_`、summary 及 compact/full 重载。

按实际候选 prefixes 核对两个 solver 的默认规则 `keep_best_rmax`、`keep_best_rmse`、`keep_last`、`best_score` 和 custom rule，空集从第 1 步起，非空 preselection 包括第 0 步。最小值完全并列取最早步。例如 $G=I_3,y=(2,1,-1)^\top$，`preselected_indices=[0]`，budget 为 2，$f$-greedy 取 1。两步 maximum absolute residual 均为 1，默认保留第 0 步，RMS residual 严格下降，`keep_best_rmse` 和 `keep_last` 均保留第 1 步。检查非法返回、逐项缺值与非有限值。`best_score` 要求每个候选都有指定字段，即便 preselection 耗尽 budget，也不得为第 0 步补造单步 score。按指定 prefix 的 `kernel_coefficients` 对照直接解。

### 同一路径上区分 selection、停止与保留

给定 preselection `[0]`、总预算 3，使用 $f$-greedy。令

$$
G=\begin{pmatrix}1&0&0\\0&1&1/2\\0&1/2&1\end{pmatrix},
\qquad y=(2,1,-1)^\top.
$$

第 0 步 residual 为 $(0,1,-1)^\top$，行 1、2 同分且 power 均为 1，取行 1。第一步 residual 为 $(0,0,-3/2)^\top$。若再扩展，唯一未选项为行 2。以下是全部可能 prefix 的精确值。

| 步号 | 本次选中行 | 更新前选中项 score | 当前 maximum absolute residual | 当前 maximum remaining power |
| --- | --- | ---: | ---: | ---: |
| 0 | preselection 完成 | 无 | 1 | 1 |
| 1 | 1 | 1 | $3/2$ | $\sqrt{3}/2$ |
| 2 | 2 | $3/2$ | 0 | 0 |

启用 maximum absolute residual 阈值 $0.5$ 和 maximum remaining power 阈值 $0.9$。`any` 在第 1 步因 power 达标停止。`keep_last` 保留第 1 步，默认 `keep_best_rmax` 保留第 0 步。后者没有达到任何阈值，仍是合法结果。两次运行历史均只有第 1 步。`all` 则走到第 2 步。

若将 maximum absolute residual 阈值改为 1，`any` 在第 0 步即停止。`all` 仍须走到第 2 步，因为第 0 步 residual 达标时 power 尚未达标，到第 1 步 residual 又超限。

### 数学零分、score 下溢与 log score

取 $\beta=2$，两个未选项的 power 均为 1，absolute residual 为 $(10^{-200},2\cdot10^{-200})$。精确分数为 $(10^{-400},4\cdot10^{-400})$，在 binary64 中均舍入为零。两者 log score 有限且相差 $\log 4$，selection 应取行 1。若实际 residual 为零且没有抬高它的下限，log score 才是 $-\infty$。跨步选模应单独构造记录，分别按实际指定的 score 或 log score 验证最早最小值。

默认不抬高小量，显式下限按约定另验。合法的数学零分以 `selection_log_score` 选模时，核对负无穷并列和原始数值，区别于 summary 中的局部替代。令 $A$ 为 absolute residual，$P$ 为 power。$\beta=4$、$A=P=10^{100}$ 时，中间幂可能 overflow，但 score 为 $10^{100}$，log score 为 $100\log 10$。独立核对排序、History 和 summary。

<a id="components"></a>

## D. 数学组件

直接给定数学输入，脱离 solver 和 Greedy 验收 [Kernel](ENGINEERING_SPEC.md#a)、[Operator](ENGINEERING_SPEC.md#b) 和 [KernelExpansion](ENGINEERING_SPEC.md#c)。从标量解析式、独立逐点计算或高精度结果确定预期。不同入口的一致性用于检查 dispatch、尺度和索引。

### Kernel 和 regularity

- 对 Gaussian、Matérn 3/2、5/2、7/2、9/2、WeightedKernel、自定义有限秩 kernel 逐对核验矩形块、diagonal、单列、分块 product 和换侧转置。检查只实现 `eval` 时默认 `diagonal` 逐点调用、`eval_prod` 分块调用，内置 radial kernels 与 WeightedKernel 保留专用 diagonal。点值覆写须覆盖零阶 derivative、整批和单行，正阶 derivatives 另查依据。
- 按定义分别判断 `is_spd`、`is_spd_on(points)` 和 selected Riesz representers 的独立性。覆盖 $\gamma=0$ 的常数 1、单点和多点 rank 1、重复坐标、零 weight 及用户覆写。WeightedKernel 的点值保证另需 base kernel 在该组 points 上有保证且 weight 均非零。Custom kernel 含内置类的用户子类，不凭继承授予数学保证或专用优化。无需一般验秩。
- 用 Gaussian 解析式与半整数 Matérn 的独立有限和核验 radial factors、partial derivatives 和 operator formulas。先对独立 arguments 求导再令两点重合。覆盖非单位方向、混合坐标、错位重合点、近邻与 $\gamma=0$。外部 radial kernel 默认差分只供显式调用并警告，不能作为缺失公式的隐式 fallback。
- 正尺度 Matérn 的单侧对称训练上限 $k=1,2,3,4$ 分别测试边界及超阶，保留 3/2 的一阶 directional derivative collocation。独立 evaluation 按总阶 $2k$ 判断，内置通用 mixed partial derivatives 另限每侧至多二阶。已知超出数学范围报 `ValueError`，数学可行但缺必要公式报 `NotImplementedError`。仅在作用可交换时用换序关系核对。

- 直接读取 `max_collocation_order`。核对四种正尺度 Matérn 的 $k$、Gaussian 与零尺度常数基核的 `inf`、WeightedKernel 的 base kernel 上限、未知 regularity 的 `None`。用 Matérn 3/2 区分单侧训练上限 1 与独立求值总阶上限 2。
- 独立调用 `partial_derivative` 与 `partial_derivatives`。对一维 Matérn 3/2 取 $\gamma=1,x=0,y=1$，按 $(1,0),(0,0),(1,0),(0,1)$ 的两侧阶数请求，预期依次为 $1/e,2/e,1/e,-1/e$。另查单项覆写、按坐标顺序组装 gradient 及其与 directional derivative 的关系。

### Operator 与有序 pairing

对 $A_{ij}=L_i^{(1)}M_j^{(2)}K(x_i,y_j)$ 用逐对双线性展开核对两侧 coefficients、符号与交叉项。`Operator` 的 `value`、`gradient`、`laplacian`、`partials` 混用常量和逐行数据，保留 scalar 和 direction 长度，微分只作用于未知函数。一般零组合可用，零项仍检查 direction shape。切片或重排时同步取行。Callable 预计算、更新与 Robin 等具体问题前提归调用方。核对 docstring 的 argument、shape、行对应与专用写法。

1. **判阶。** 逐点按浮点累加后实际非零的 multi-index 判阶。取一维 `Operator(value=1, laplacian=1, partials={(2,): b})`。正尺度 Matérn 3/2 训练在 $b=-1$ 时通过判阶，$b=-1+2^{-53}$ 时须在组装前拒绝。判阶不自动改写实际求值输入。
2. **化简。** 两类 kernel 可跳过原零项。内置 kernel 可合并重叠贡献。用记录调用的 custom kernel 验证明示表达默认保留，跨项抵消本身不使缺失公式可用。比较二维 `laplacian=1` 和显式两项 `partials`，后者不反推 Laplacian 路径。
3. **Dispatch。** 覆盖三个专用分量组成的九种有序 pairing。`op_eval_direct` 每次只收一个 pairing，返回已含两侧全部 coefficients 的贡献。用非单位且异号的系数暴露漏乘或重复乘。缺失或明确未实现时才将该 pairing 两侧完整展开，核对每个所需 partial 的贡献。其他 pairing 可继续走 direct formula。Custom kernel 不自动借反向公式或搜索等价表达。用 $K(x,y)=xy$ 和方向 2、3 分别检查在 `eval` 之外只提供 `op_eval_direct` 或只提供相应 mixed partial 时结果均为 6。仅提供旧 `directional_second_derivative` 时不得自动识别，缺公式报 `NotImplementedError`。

<a id="short-circuit"></a>

**多重故障。** 对 $K(x,y)=x^\top y$，行侧方向 $(1,1)$、列侧在 $(1,1)$ 取值。direct formula 缺失时两个必要 partial contributions 各为 1。两者齐备返回 2，一项成功另一项缺失必须丢弃部分和并报告缺项。若一项缺失而另一项会抛普通异常，先遇缺项可立即放弃该 pairing。实际遇到的普通异常直接传播。不限定访问顺序。

### Blocks 与 WeightedKernel

| 入口 | 独立检查 |
|---|---|
| `op_eval` | 完整表达给出 `(n,m)`，检查不同组长度、交错行列、活跃项变化和原始 shape。自定义公式拒绝整批时无须搜索可行拆批 |
| `op_cross_diagonal`、`op_diagonal` | 等长两侧取 `A[i,i]`，结果 `(n,)`，交叉项可负。默认逐行取两侧对应参数调用 `op_eval`，不请求无关位置。调用者保证两侧等长，不要求 Kernel 对违反前提的输入报错。默认自配对取同一组的 cross-diagonal |
| `op_eval_prod` | 分块调用 `op_eval` 累加 $Ac$，结果 `(n,)`。另查专用覆写。Diagonal 和 product 不依赖新的 direct hooks |
| 多组计算 | 无 target values 直接组装 matrix。按组取 diagonal、用 offsets 定位 global index 后逐组取 column、分块累加 product。与独立逐项参照核对。仅请求完整 matrix 时组装全部 blocks |

对内置 radial kernels，在同一 block 混用 `value`、`gradient`、`laplacian`，另做批量 mixed partial 请求。检查每次求值内重复需要的距离、相同方向投影及相同 $(n,k)$ 的 radial factors 是否共享。改变方向、作用侧或 $(n,k)$ 检查误用。允许融合计算。改变底层数据后重新调用，应使用新值。

直接对 $w(x)K(x,y)w(y)$ 求导，对照 WeightedKernel 的 `op_eval`、`op_cross_diagonal`。检查两侧各自作 $T_w(L)u=L(wu)$ 的 product rule，保留专用结构后调用 base kernel 的对应方法。用混合项、嵌套权重及常权重 $c$ 的 $c^2K$ 核对。检查通用流程无需识别 WeightedKernel。

- 对 `weight(X, alpha)` 验证零阶和所需 derivatives 的 `(n,)` 实值有限返回，拒绝 `(n,1)`。区分已知为零、无贡献无需请求和必要 derivative 缺失。若 weight 抛出 `DerivativeUnavailableError`，须传播该原因。取 $K=1,w(x)=x$，则 $K_w(x,z)=xz$。在原点，点值自配对为 0，两侧各取一次 derivative 的自配对为 1。
- 取 base kernel 恒为 1，$w(x)=(x+1)(x+2)$。在 $0,1,2$ 上 diagonal 为 $(4,36,144)$，单侧一阶同位值为 $(6,30,84)$。记录一次 evaluation 内同组固定 points、同一 multi-index 的按需复用。不同输入分别计算。独立 evaluation 间改变只读视图的底层数据，检验无跨次复用。

### 独立 KernelExpansion

用 `KernelExpansion(kernel, X, c, L=None)` 核对 `kernel`、`X`、`L`、`c`。Interpolation 省略 `L`，Collocation 覆盖单组及多组，同一 group order 内逐行对齐。无需 solver、target values、History 或 Gram 求解。`eval(Z)` 与 `evaluate(Z, M)` 均以 evaluation points 在第一侧，展开列在第二侧。检查 coefficients 长度、行序、参数、输入形状及 pickle 往返。空点值请求不取 pairing。非空请求用缺公式且 coefficient 为零的列验证仍需该 pairing。

- 独立构造单组及多组 expansion，分别改动原 points、coefficients、逐行 operator 参数，并尝试写入公开 attributes 返回的数组。拒绝写入或只改动副本均可。核对 `eval`、`evaluate` 和 pickle 重载后仍保持原值。例取 $K(x,z)=1+xz$，$X=[[1]],c=[2]$。原输入的 $c_0$ 改为 3 后，已构造的 expansion 在 1 处仍为 4。
- 常数 kernel $K=1$，两个不同 centers，$c=(2,-1)^\top$，展开恒为 1，Gram matrix 的 rank 为 1。有限和仍可用。
- 一维 Matérn 3/2，$\gamma=1$，第二侧原点二阶 derivative、coefficient 1。点值 $s(x)=(|x|-1)e^{-|x|}$，含 $s(0)=-1$。对称训练需要两侧各二阶，已超范围。
- 对有序独立 family，另用手算的 Newton basis 核对 C 与 B5 的内部数学关系。若 $Q$ 为与原始 Riesz representers 的 cross-Gram matrix，$U$ 为对应 Newton basis 的 evaluation matrix，精确算术下 $UL^\top=QD^{-1}$、$Ua=Qc$。无需公开 Newton basis 或 Newton expansion。

#### 顺序与保留 prefix

取 $K(x,y)=1+xy$，center 顺序为 $(1,0)$。Riesz representers 为 $(1+x,1)$。以常数项和线性项为正交单位坐标，直接正交归一化得

$$
N_1(x)=\frac{1+x}{\sqrt2},\qquad
N_2(x)=\frac{1-x}{\sqrt2},\qquad
L_{\rm raw}=\begin{pmatrix}\sqrt2&0\\1/\sqrt2&1/\sqrt2\end{pmatrix}.
$$

令 $c=(2,-1)^\top$，则 $s(x)=1+2x$，$a=(3/\sqrt2,-1/\sqrt2)^\top$。保留第一项的 Newton prefix 为 $\tfrac{3}{2}(1+x)$，在首个 center 给出 3。直接截短 $c$ 却得到 $2(1+x)$，在同一点给出 4。若改按 $(0,1)$ 建基，则有序基变成 $(1,x)$，同一完整函数的 Newton 系数为 $(1,2)^\top$。

<a id="numerics"></a>

## E. 数值基础

**Validation。** 按[共享输入约束](ENGINEERING_SPEC.md#construction)核对入口类型、转换、shape、dimension 和 finiteness。实数及整数参数拒绝 bool 和数值字符串，开关仅接受 Python `bool`。坐标和 target values 不得丢弃虚部。底层索引工具的整数 indices 范围左闭右开，越界报 `IndexError`。按用途验证整数向量与 boolean mask。覆盖只读输入、切片和非连续视图。检查工作区对合格输入直接引用，独立交付结果按其保护要求核验。每项只检查一次，单独检查 shape 时不扫描 finiteness。Kernel 构造检查参数，计算方法与内部 distance functions 信任调用方。新结果在产生或接收时检查一次，外部结果用可被 slicing 或 broadcasting 掩盖的错误 shape、复数或非有限值检验。

**Distances。** 独立核对 `pairwise_euclidean_distance`、`pairwise_squared_euclidean_distance`，不再走 `pairwise_distance` 或 `RBFKernel.distance_metric`。给定合法 `(n,d)` 和 `(m,d)` 输入，按原始 Euclidean distance 验证 `(n,m)`、行序、重复点和空行。近邻不按容差合并。

### 比较尺度

在无上溢、下溢且满足相对误差模型的 binary64 运算中，令 $u=2^{-53}$，$\eta_k=ku/(1-ku)$，要求 $ku<1$。以下参照来自[点对与点积的舍入误差](MATHEMATICAL_SPEC.md#m6)及[矩阵向量积定义](MATHEMATICAL_SPEC.md#m10)。输入是实际转换后的可表示数。令 $z=x-y$、$R=z^\top z$、$r=\sqrt R$、$A=a^\top z$。逐点以直接算法的前向误差为尺度，

$$
|\widehat R-R|\le\eta_{d+2}R,\qquad
|\widehat r-r|\le\eta_{d+3}r,\qquad
|\widehat A-A|\le\eta_{d+1}\sum_\ell |a_\ell z_\ell|.
$$

另一侧投影同理。用独立近似值代替精确参照时另计其误差。对给定系数的 $m$ 项展开，若第 $j$ 项 kernel value 误差界为 $b_j$，用 $\sum_j b_j|c_j|+\eta_m\sum_j|\widehat q_jc_j|$ 区分 kernel value 误差与求和误差，$\widehat q_j$ 为参与点积的 kernel value。接近相消时按绝对贡献比较。

**极端尺度。** 距离、radial kernel value 与 residual 范数按[运行时边界](ENGINEERING_SPEC.md#construction)选用稳定表达和标准运算。保留常数 kernel 端点、精确重合、Matérn 与 residual 停止算例的独立核验。真实平方超出 binary64 表示范围时，独立请求平方距离允许按浮点范围舍入。最终值可表示不保证所有中间量均可表示。需要专门恢复机制的案例保留为研究对照。

<a id="gaussian"></a>

**Gaussian 一、二阶指定回归。** 一维取 $x=0,\ y=h>0$，令 $s=\gamma h^2$。由 kernel 定义独立微分，按[低阶恒等式](MATHEMATICAL_SPEC.md#m6)逐条核验通用偏导与专用 operator。非零值检查符号和相对误差，容差计入实际输入和指数求值的误差，不能用绝对容差放过反号或信号丢失。解析真零另验，例如重合点的一阶导数按极限取零。

- **二阶符号。** 取 $h=2^p,\ \gamma=2^{-2p}$，$p\in\{0,250,265,270,300,415\}$。分别核对 $\Delta_x K/\gamma$、$\partial_x^2 K/\gamma$ 和 $-D_h^{(x)}D_h^{(y)}K$，三者的解析值均为 $2/e$。
- **一阶尾部。** 取 $\gamma=10^{-250},\ h=\sqrt{200/\gamma}$。负径向导数 $-\psi'(h)$、第一变量梯度及同侧一阶偏导各与 $2\gamma h e^{-s}$ 比较，名义 $s=200$ 时约为 $3.91425\times10^{-211}$。

**Gaussian 极端尺度的范围核对。** 以下两例须对照解析值，记录实际结果或异常并披露影响。核查计算路径是否仅凭 kernel value 舍零就将导数置零。禁止这种推断。按本节的运行时判据区分通用稳定表达和专用恢复分支，不要求在极端尺度恢复所有可表示的结果。

- $h=2^{-200},\ \gamma=800\cdot2^{400}$。$e^{-800}$ 在 binary64 中舍为零，$\partial_x K=2\gamma h e^{-800}$ 和 $\partial_x^2 K=(4\cdot800-2)\gamma e^{-800}$ 均为正的正规数。分别核对通用偏导与专用 operator。
- $h=2^{510},\ \gamma=2^{513}$，两点方向均为 $2^{-257}$。方向导数的自配对均为 1，交叉项舍为零。对照舍入后的单位阵核对 kernel matrix 组装与两点 Collocation 拟合，目标 $(1,2)$，$\beta=1/2$，预算 2，关闭 condition normalization，保留末步和拟合状态。

**逐项验收。** 以下条件用于比较数值结果，不改变算法内部的并列、停止或拒绝判据。

| 对象 | 参照与误差尺度 |
|---|---|
| 距离平方、距离、两侧投影 | 对实际重合点四项均为精确零，覆盖错位、局部重合和重复点。对不同点按实际点差核验，投影使用绝对项和。整块、交换两侧、分块、单列、单点和重排分别与独立参照比较。两侧交换后距离转置，对应投影还要变号。仅凭投影值接近零不能推断重合 |
| kernel value、偏导与 operator evaluation | 分别核验重合极限与真实近邻。用解析式或提高精度与改变步长后稳定的独立参照，按核参数、实际距离、方向及线性组合中各项的绝对贡献确定误差。对组合或相减得到的理论零值检查绝对误差。数学上精确的端点与规定置零的位置单列 |
| 展开、矩阵乘向量与 Newton 递推 | 固定系数时分开核对每项 kernel value 与点积累加。同一 prefix 的基和系数另按分解 residual、回代 residual 及独立求解核验。逼近、构造、求值误差分别报告。不能用预测值相近替代系数验收 |
| residual 统计与决策 | 固定 residual 向量，按停止判据独立计算最大值和 RMSE。对 $N$ 个分量的非零向量，正常浮点范围内以直接平方、求和、除法、开方的 $\eta_{N+2}$ 相对误差为参照。全零向量的 RMSE 精确为零。在同一 prefix 核对历史的字段尺度、停止使用的求解尺度与选模指定字段的尺度。跨尺度时按行换算后再聚合 |
| condition number | `estimate_cond(A)` 仅针对给定实对称正定问题，取 $(A+A^\top)/2$ 消除舍入偏斜。以已知谱核对最大与最小 eigenvalue 之比。计算得到的最小 eigenvalue 非正时发 warning 并返回 `np.nan`。对易受扰动的结果分别记录矩阵误差、最大与最小 eigenvalue和有效估计覆盖范围，按需用独立分解核对。估计变化不构成新的停止条件 |

**证据与兼容性。** 在数学上允许的范围内，参照本身的误差须纳入容差。初等函数、递推及病态系统需给出具体算例的精度依据。既有回归断言仍按旧测试保障逐项核对。涉及显著变化时，从第一个偏离的量追踪至 greedy path 与研究结论。

**超出相对误差模型时。** 以可表示的结果和独立数学值核对稳定构造。例如 residual 向量 $(a,-a)$ 的 RMSE 为 $|a|$，可分别取 $a=2^{600}$ 和 $2^{-600}$，检查中间平方上溢或下溢对停止决策的影响。结合[prefix 核验的两个除法](#underflow)区分必须报告的信号丢失与更早内积舍零的已知限制。高精度或精确算术仅作独立参照。

**运行时路径。** 对照 [Engineering 的运行时限制](ENGINEERING_SPEC.md#construction)，查阅实际计算路径及触发条件，记录对应代码位置或调用证据。逐项排查 GreKIC 自行拆解 exponent 和 mantissa、专门恢复 subnormal numbers 或 exponential tail、高精度复算挽救结果等禁用路径。对 kernel 微分求值另查极端尺度专用的 exponent splitting 和 compensated summation。允许通用稳定等价式、scaling 及标准数值库内部实现。仅核对输出值不足以判断这些限制。

- 上述 $s=800$ 的 Gaussian 例中，统一使用稳定等价式可以得到非零导数。若只在 exponential tail 舍零后专门用 $\exp(\log(2\gamma h)-s)$ 恢复结果，即使只使用 binary64 且结果为 normal number，仍违反约定。
- 取 $K(x,y)=x^\top y$，$y=(1,1,1)$，第一侧方向为 $(2^{800},-2^{800},1)$。按此顺序直接求和得到 1。若实现仅因极端尺度启用专用 compensated summation，即使同样得到 1 也不通过。
