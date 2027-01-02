# GreKIC 设计共识

## 1. 定位与研究需求

GreKIC 以 **greedy kernel methods** 为核心。`GreKInterpolator` 处理 pointwise interpolation，`GreKCollocator` 处理 linear differential operators 在指定 points 上的 collocation。两者共用 generalized interpolation 的数学框架和 greedy construction。

| 用途 | GreKIC 提供的能力 |
|---|---|
| 应用 | 从 interpolation data 或 collocation data 拟合模型，计算 function values 和支持的 functional values |
| 研究 | 沿 greedy path 研究选择依据、收敛性、稳定性与计算成本，区分停止时点和实际保留的模型 |
| 开发 | 自定义 kernel、derivative formulas、selection rule 和 model selection rule，独立运行 greedy loop |
| 集成 | 用给定的 kernel、points、operators 和 coefficients 独立构造并求值 `KernelExpansion`，无需先拟合 solver |

一次 `fit()` 对应一个固定的 linear problem。Nonlinear iteration、linearization、partition of unity、Schwarz iteration 和实验调度由下游组织。GreKIC 不处理 integral functionals 或其他 nonlocal functionals。

## 2. 设计原则

**按任务确定数学前提。** 允许实对称 positive semidefinite kernel。给定 coefficients 的有限和只需本次求值涉及的 pairings。构造 Newton basis 要求选中的 Riesz representers 线性无关，完整 candidate Gram matrix 可以奇异。经典 approximation error bound 需要目标属于相应 RKHS 且 conditions 精确。有限组 conditions 相容可支持相应的训练 residual bound，不能据此推断其他位置的 approximation error。

**按实际计算分配职责。** 数学对象按需构造。Greedy construction 只取 diagonal 和选中的 columns，不组装完整 candidate Gram matrix。Prediction 直接使用 retained model，保持与 kernel expansion 数学等价，允许专用计算路径。复用一次计算中不变的数据，跨实验的 cache 由下游管理。

**在入口和新结果处检查。** 对新输入按需组合 dtype conversion、shape、dimension 和 finiteness 检查，每项只做一次。仅检查 shape 时不扫描 finiteness。内部沿用已有保证。Kernel 构造时检查自身参数，计算方法和内部 distance functions 信任输入，独立调用者负责输入合法。新结果在产生或接收时检查一次，特别是外部公式的原始 shape、实值和有限性，避免 slicing 或 broadcasting 掩盖错误。

**数值稳定性优先来自数学构造。** 采用稳定的等价表达、合理的运算顺序、标准浮点运算、scaling 和必要的 numerical checks。运行时不自行拆解 exponent 与 mantissa，不为 subnormal numbers 增设恢复分支，也不用高精度复算挽救结果。独立核验可用精确算术和高精度参照。已知舍入限制须说明实际影响。

**区分工作区和已交付结果。** 输入符合要求时直接引用，调用者在 `fit()` 期间保持输入不变。Greedy 只修改自己的工作区，外部提供的 kernel column 只读。拟合完成后，修改原输入不影响模型。各次 solution 可独立使用。自定义 kernel、weight 与公式的提供者负责其数学一致性，包括重载后的使用。

## 3. 整体架构

采用 `src/grekic/` 布局、setuptools 和 Python 3.10 及以上版本。NumPy 是唯一运行时依赖。下图箭头从使用方指向依赖方，省略 `utils` 和共用的 `_Solver`。

```mermaid
flowchart TD
    A[analysis] --> I[GreKInterpolator]
    A --> C[GreKCollocator]
    I --> G[greedy]
    C --> G
    I --> E[KernelExpansion]
    C --> E
    I --> K[Kernel]
    C --> D[CollocationData]
    C --> V[Multiple-group evaluation]
    E --> K
    E --> V
    E --> H[Group]
    D --> H
    V --> H
    V --> K
    K --> O[Operator]
    H --> O
```

| 位置 | 职责 |
|---|---|
| `kernel/` | `kernels.py` 定义 `Kernel` 与公开求值入口。`generalized_kernels.py` 定义 `Operator`，处理单个 block 的 regularity、simplification、formula dispatch 与 partial derivative fallback。`radial_kernels.py` 和 `weighted_kernel.py` 各自提供专用公式与优化 |
| `interpolation/` | `interpolator.py` 放置轻量的 `TrainingData(X, y)` 和 `GreKInterpolator`。直接构造 TrainingData，从 `X.shape` 取得规模与维度 |
| `collocation/` | `Group`、`CollocationData` 和 `GreKCollocator` 组织分组、尺度及交付。`evaluation.py` 以独立 functions 组织多个 blocks |
| `expansion.py` | `KernelExpansion` 可复用 Group 和求值函数，独立于 solver、CollocationData 和 Greedy |
| `greedy/` | `selection.py`、`model_selection.py` 分别维护两类 rules。`state.py` 负责 `GreedyState`、单步更新、prefix reconstruction 和 back substitution。`history.py` 维护 `GreedyHistory` 和 `GreedyStepRecord`。两个调用入口共用一个文件和一份 loop，文件名暂定 `fitting.py` |
| `_solver.py` | 轻量内部基类 `_Solver` 共享 attributes 读取、summary 和 persistence。两个 solver 各自实现 `fit()`、`predict()` 和 `get_kernel_expansion()` |
| `analysis/` | `verification.py` 提供 `verify_iteration(solver, t)` |
| `utils/` | `validation.py` 提供可组合的 array、scalar 和 result validation，`distances.py` 负责距离和方向投影，`conditioning.py` 估计给定 matrix 的 condition number，`_json.py` 处理 summary 的 JSON conversion |

`Kernel` 把 instance 传给 `generalized_kernels.py` 中的函数，后者通过 instance 调用公式，不反向导入 kernel classes。Greedy 只接收求解尺度下的 `targets`、`diagonal` 和 `column(j)`，无需知道具体 kernel、points、groups 或 condition normalization。

**Public API。** 常规配置、拟合和预测只需从 `grekic` 顶层导入 `GreKInterpolator`、`GreKCollocator`、`Operator`、`KernelExpansion`、内置的具体 kernels 和 selection rules。自定义、独立计算与下游开发使用 `grekic.kernel`、`grekic.greedy`、`grekic.analysis` 和 `grekic.utils`。常用对象允许同时从顶层导入，同名入口指向同一对象。`_Solver`、`fit_greedy_model()` 和 `GreedyFitResult` 属于内部实现。通过 attribute 或 callback 取得的对象按直接使用需求决定是否单独导出其类型。

## 4. 核心行为决定

### a. Kernel 与 derivatives

保留 Gaussian、Matérn 3/2、5/2、7/2、9/2 和 `WeightedKernel`。内置 radial kernels 使用原始 Euclidean distance。保留 `pairwise_euclidean_distance` 与 `pairwise_squared_euclidean_distance` 两种独立计算，取消 `pairwise_distance` 和 `RBFKernel.distance_metric`。重合点的距离与方向投影精确为零，近邻不按容差合并。其他 geometry 由 custom kernel 实现。

$\gamma=0$ 合法，此时 radial kernel 恒为 1，单点矩阵正定，多点矩阵的 rank 为 1。分别判断全局 strict positive definiteness、给定 points 上的保证和已选 Riesz representers 的线性无关性。重复坐标、零 weight 和用户覆写都可能改变保证。

对称训练在组装前按逐点合并后的有效阶数检查全部 functionals。正尺度下，四种 Matérn kernel 的单侧训练上限 $k$ 依次为 1、2、3、4。独立求值按两侧总阶不超过 $2k$ 判断，内置 Matérn 通用 mixed partial derivatives 仍限每侧至多二阶。保留 Matérn 3/2 的一阶 directional derivative collocation。已知超出数学范围报 `ValueError`，数学上允许但缺少可用公式报 `NotImplementedError`。混合求导换序要求两侧作用可交换。

`kernel.max_collocation_order` 给出 symmetric collocation 的单侧最高 derivative order，无上限时为 `inf`，未知时为 `None`。独立求值的范围与实际可用公式另行判断。

`partial_derivative(X, Y, alpha, beta)` 给出一个 mixed partial derivative block。`partial_derivatives(X, Y, requests)` 默认逐项调用前者，按请求顺序保留重复项和零阶项。批量优化须尊重单项覆写。完整 gradient 由调用者按坐标顺序组装。

Custom kernel 继承 `Kernel` 时，只需实现 `eval(X, Y)` 即可用于 Interpolation。默认 `diagonal(X)` 逐点调用 `eval`，`eval_prod(X, Y, c)` 分块完成 matrix-vector product，均可覆写。保留内置 radial kernels 和 WeightedKernel 的专用 diagonal 算法。Matrix、column、diagonal 和零阶 derivative 遵循同一 kernel 定义。点值覆写贯穿所有点值路径，正阶 derivatives 另需依据。用户定义的内置 kernel 子类按 custom 处理，继承关系本身不授予 strict positive definiteness、regularity 或专用优化的保证。外部 radial kernel 的默认差分只供显式调用并警告。

### b. Operator 与 kernel evaluation

对 $L=\sum_\alpha a_\alpha(x)D^\alpha$，在 $x_i$ 上取 point evaluation 得到 collocation functional $\lambda_i=\delta_{x_i}\circ L$。调用者在给定 points 上准备好 numerical coefficients。外部可使用 callable，传入 GreKIC 时常数保留为 scalar，逐点 coefficients 和 directions 与 points 逐行对齐。切片时同步取出对应行。在新 points 上求值或重新 linearize 时由外部更新数据。

`Operator(value=a, gradient=b, laplacian=c)` 表示 $aI+b\cdot\nabla+c\Delta$，仅对未知函数求导。`partials` 以 multi-index 到 coefficient 的映射补充任意支持的 partial derivatives。保留显式结构，包括给定 direction 的长度。一般 linear combination 可为零。Robin condition 的法向量非零、两项 coefficients 不同时为零等问题前提由构造该 operator 的一方保证。即使 derivative 项为零，也检查传入 direction 的 shape。

设 $X,Y$ 的 shape 分别为 `(n, d)` 和 `(m, d)`，$A_{ij}=L_i^{(1)}M_j^{(2)}K(x_i,y_j)$。`op_` 表示单个 block 的 operator evaluation。Docstring 说明 argument、行对应关系、shape 和专用写法。

| Kernel API | 返回值与默认计算 |
|---|---|
| `op_eval(X, Y, L, M)` | $(n,m)$ 的 $A$，按完整的 operator expression 求值 |
| `op_cross_diagonal(X, Y, L, M)` | $n=m$ 时返回 $(n,)$ 的 $A_{ii}$。等长由调用者保证。逐行选取两侧的 points 和 coefficients 调用 `op_eval` |
| `op_diagonal(X, L)` | 返回 `(n,)`，默认调用 `op_cross_diagonal(X, X, L, L)` |
| `op_eval_prod(X, Y, c, L, M)` | 分块调用 `op_eval` 并累加 $Ac$，返回 $(n,)$ |

Diagonal 和 product 只计算所需结果。内置 kernel 保留专用路径，custom kernel 可按需覆写。各路径遵循相同的数学定义。专用的 direct hook 仅设 `op_eval_direct`，无需另外定义 `op_cross_diagonal_direct` 或 `op_eval_prod_direct`。

1. **Mathematical admissibility。** 对每个 point 合并同一 multi-index 的 coefficients，以浮点累加后实际非零的项确定 derivative order，检查已知 regularity。只消去精确零。判阶时的合并不改写求值输入。
2. **Algebraic simplification。** 两类 kernel 均可跳过原本为零的项。内置 kernel 可合并重叠贡献以减少 numerical cancellation。Custom kernel 默认按显式表达求值，跨项化简由调用者或该 kernel 决定。`partials` 走通用路径，不反推专用 operator。需要 Laplacian 专用公式时直接写 `Operator(laplacian=1)`。
3. **Formula evaluation。** 两侧的 `value`、`gradient`、`laplacian` 形成九种有序 pairing。各 pairing 优先用 direct formula，仅在缺失或明确未实现时按定义将两侧完整展开为 partial derivatives。所有活跃项必须可算。遇到缺项可立即丢弃该 pairing 的不完整结果，不规定访问顺序。实际遇到的计算异常直接传播。不自动搜索等价表达或拼凑局部公式。内置 kernel 可在条件成立时利用 symmetry，custom kernel 自行决定是否复用反向公式。

Custom kernel 可提供 `partial_derivative(X, Y, alpha, beta)` 和 `op_eval_direct(X, Y, L, M)`。后者接收单个有序 pairing，返回包含两侧全部 coefficients 的贡献，外层直接累加。`gradient` 使用给定的 direction vector。同一次求值内，内置 kernel 按需复用相同的 geometry 和 radial factors，包括跨 pairing 的共同计算。

**WeightedKernel。** 作为随包提供的 custom kernel，通过公开 API 实现 $K_w(x,y)=w(x)K(x,y)w(y)$。对 shape 为 `(n, d)` 的 `X` 和长度为 $d$ 的 multi-index，`weight(X, alpha)` 返回 shape 为 `(n,)` 的 $D^\alpha w(X)$，零阶返回 function values，已知为零时返回零，缺少必要的 derivative 时明确报错。组合 weight 由下游构造。无需继承 `DifferentiableFunction` 或引入通用的 `KernelTransformation`。

WeightedKernel 在 `op_eval` 和 `op_cross_diagonal` 内对两侧分别应用 $T_w(L)u=L(wu)$ 的 product rule，保留专用结构，再调用 base kernel 的对应 `op_` 方法。一次 evaluation 内，同组固定 points 上同一 multi-index 的 weight values 或 derivatives 按需计算并复用。不同输入分别计算，不跨独立 evaluation 缓存。通用求值流程无需识别 WeightedKernel。

### c. Kernel expansion 与独立求值

`KernelExpansion(kernel, X, c, L=None)` 表示 $\sum_k c_k v_{i_k}$。Interpolation 省略 `L`，使用 kernel translates。Collocation 提供 `L`，使用相应的 kernel columns。仅当对应 linear functional 在 RKHS 上连续时，才称该列为 Riesz representer。多组时按 group order 给出同序的 `X`、`c`、`L`，组内逐行对齐。直接公开 `kernel`、`X`、`L`、`c`。Coefficients 使用原始尺度。独立构造或从 solver 取得后，修改原输入或读出的数组均不得改变该 expansion 的数值表示。构造与求值无需 target values、solver、History 或求解 Gram 系统。

`expansion.eval(Z)` 返回 $s(Z)$，`expansion.evaluate(Z, M)` 返回 $Ms(Z)$。Evaluation points 在第一侧，展开所用的 points 在第二侧。空的点值请求返回零行，不请求 pairing。非空请求须覆盖全部展开列，零 coefficient 不自动删列。

两个 solver 均可用 `get_kernel_expansion()` 按需取得独立 solution，无需 `retain_fit_state=True`。Newton basis 和 Newton expansion 留作内部计算及核验，不再公开 `NewtonBasis`、`NewtonExpansion` 或 `get_newton_expansion()`。

### d. 输入、分组与 condition normalization

两个 solver 的前三个 constructor 参数依次是 `kernel`、`selection_rule` 和总 budget（`max_centers` 或 `max_functionals`），均必填，可按位置或名称传入。其余参数为 keyword-only。`selection_rule` 和 `model_selection_rule` 均使用 rule object。

```python
# GreKInterpolator
def fit(self, X, y, *, preselected_indices=None, step_observer=None): ...

# GreKCollocator
def fit(self, X, L, y, *, names=None, preselected_indices=None, step_observer=None): ...
```

训练时 points 与 scalar target values 逐行对应，取有限实值，行数与空间维度为正。Interpolation 在 TrainingData 中统一检查输入，提供 $y$、$K(x_i,x_i)$ 和按需计算的 $K(X,x_j)$。保留输入顺序和原始 indices，允许同一 point 对应不同 functionals。调用者负责满足不重复和线性无关等前提。GreKIC 检查 numerical feasibility，不承担 duplicate detection、deduplication 或一般验秩。

**Collocation data。** 单个 `Operator` 表示 single group。`Operator` 序列表示 multiple groups，由外部按相同顺序提供 `X`、`L`、`y` 序列。检查 group 数、行数和维度，语义对应由调用者保证。每个 `Group` 只存 `X` 和 `L`。`CollocationData` 维护 `groups`、拼接后的 `targets`、`offsets` 和可选的 `names`。省略 names 时按 group index 标识。Global indices 按输入 group 顺序和组内行序排列。

仅给定 kernel、points 和 operators 即可组装 Gram matrix。多组求值按组计算 diagonal，用 offsets 定位 selected functional 后逐组取所需 column。仅在请求完整 matrix 时组装各 blocks。Product 分块累加。Solver 与 KernelExpansion 复用这些求值函数。

**Condition normalization。** 仅 Collocation 提供 `normalize_conditions=False`。开启后，同一 condition 两侧同乘非零实数时，固定 prefix 的函数、absolute residual 和 power 在精确算术下不变。读取带符号量的规则可能改变选择。不按数据自适应平衡 groups。开启后可能改变原问题的 greedy path、stopping 和 model selection。

令 $G_{ij}=\lambda_i^{(1)}\lambda_j^{(2)}K$。关闭时使用原始问题。开启时由 Collocation 取有限且严格为正的 $s_i=\sqrt{G_{ii}}$，将每条等式两侧同时除以 $s_i$，向 Greedy 提供

$$
\widehat y_i=y_i/s_i,\qquad \widehat G_{ii}=1,\qquad
\widehat G_{ij}=G_{ij}/(s_i s_j).
$$

Preselection、selection、递推、stopping 和 model selection 一律使用同一求解尺度。只保存该尺度的逐步 metrics。取消 `normalize_selection_only` 和逐步 `raw_*` 字段。分析指定模型时可按组计算 PDE residual 和 boundary residual。Target normalization 和交付时的尺度还原由 Collocation 的 `_divide_by_scales()` 负责，必要的非零信号除后变零按数值范围错误处理。

### e. Greedy construction

**两个入口。** 两个 solver 分别准备求解尺度下的输入。内部 `fit_greedy_model()` 初始化 `GreedyState`、完成 preselection、调用 `run_greedy_process()`，再做 model selection 和 back substitution，交付 `GreedyFitResult`。GreedyState 统一承担 incremental Gram–Schmidt、in-place state update、prefix reconstruction 和 `kernel_coefficients()`。后者可按指定 prefix 长度求解。

下游可自行准备并持有 state，直接调用同一份 loop。外层负责 initialization、preselection 及按需进行的 model selection 和 back substitution。

```python
run_greedy_process(
    state=state, column=column, selection_rule=rule, max_steps=max_steps,
    power_tol=1e-14, residual_tol=0.0, residual_max_tol=0.0,
    power_max_tol=0.0, stopping_mode="all", step_observer=None,
)
```

独立入口使用 keyword-only 参数。`max_steps` 是本次追加的 budget，candidate 数量从 `state.residual` 取得。`column(j)` 可复用缓存，必须与 state 的 candidate 顺序和尺度一致。原位更新调用方的 state，返回 `GreedyProcessResult(state, history, stop_reason)`。History 仅含本次成功的 greedy steps，`iteration` 从 1 开始，`n_selected` 为累计数量。

**Preselection。** `preselected_indices` 接受有序整数序列，包括一维 integer array，排除 `set` 和 `frozenset`。省略、`None` 或空序列从空集开始。调用者保证 indices 不重复。按给定顺序构造完整的 initial model，不自动去重或重排。预选数 $m$ 占用总 budget。超预算或无法完整构造时整次失败，不交付部分 prefix。数值失败本身不足以证明 linear dependence。

Preselection 与 greedy extension 共用单步计算。Preselection 要求相应的初始 diagonal、剩余 squared power 和实际 Newton diagonal 有限且严格为正。有限正值的相对 squared power 不超过 machine epsilon 时只警告。此阶段不使用 `power_tol`，不逐项选模、停止、写 History 或调用 observer。完整 preselection 构成第 0 步。

**单步计算。** Index $j$ 由 preselection 的顺序或 selection rule 决定。将对应的 Riesz representer 对当前 Newton basis 做 orthogonalization，再做 normalization，得到下一个 Newton basis function。保留 Newton basis values $B$ 的预分配与 F-order layout。已成功加入 $n$ 列时，优先把下一列 `B[:, n]` 作为 projection、subtraction 和 normalization 的输出，已有列及原始 kernel column 保持不变。

普通 greedy extension 先检查 selected power。若 $P_I(j)$ 不超过 `power_tol`（默认 `1e-14`），在取列前停止。否则复用 $P_I(j)$ 作为 normalization factor。非有限新列使计算失败。有限的实际 Newton diagonal 非正时发出 warning 并在更新前停止。两种停止均不改选其他 candidate。

设 $b$ 为新列，$q$ 为 squared power，$r$ 为 signed residual。依次计算 $a=r_j/P_I(j)$，原位更新 $r\gets r-ab$、$q\gets\max(q-b^2,0)$，将 $q_j$ 精确置零。保留未选位置的微小正值及实际递推的 residual。Overflow 和 invalid operation 报错。仅 Newton coefficient 的这次除法允许非零分子因 underflow 得到零。

只有成功更新才增加 `n_selected`。计算异常时工作数组可能已部分更新，不要求从该 state 续算。`fit()` 不交付部分结果或保存 failure state。保留异常原因、stage、运算、已成功构造的数量及可确定的 iteration 和 index。研究可复现的成功 prefix 时可缩短 budget，以 `keep_last` 和 `retain_fit_state=True` 重跑。

### f. Selection、Diagnostics、stopping 与 model selection

**Selection。** `SelectionRule.select(abs_residual, power, selected_mask)` 决定选谁。保留完整的 $\beta$-greedy 族。P-greedy 最大化 power，$f$-greedy 最大化 absolute residual。$\beta>1$（含无穷）仅比较实际 power 为正的未选项。尚有未选项但无合法分母时，独立调用内置规则报错，greedy loop 正常停止。

默认不抬高小量，区分数学零分与正分数 underflow。内置规则按实际排序量取最高分，完全并列时优先正 power，再取最小原索引。Custom rule 自行决定并列规则。框架检查返回结果，非法选择或规则异常使拟合失败。

**Diagnostics。** 主循环采用有明确 budget 的 `for` loop，提前停止用 `break`。第一次 selection 前准备 `abs_residual` 和 `power`，以后每个所需 state 只计算一次，当步 Diagnostics 和下一步 Selection 共用。主循环显式列出三项计算，`rms()` 封装数值稳定性处理。

```python
# Diagnostics
residual_max = max(abs_residual)
residual_rmse = rms(abs_residual)
power_max = max(power)
```

**Stopping。** 在完整非空 initial model 和每个成功的 greedy step 后，按 `residual_tol`、`residual_max_tol` 和 `power_max_tol` 分别检查 RMS residual、maximum absolute residual 和 maximum remaining power。各项默认 `0.0` 表示关闭。默认 `stopping_mode="all"` 要求同一步满足全部启用项，`"any"` 满足一项即可。全部关闭时不触发 accuracy stopping。只比较已有 scalars。没有其他原因先触发时，预算用尽优先于 candidates 耗尽。尚有预算但选完 candidates 时报告 `all_candidates_selected`。精度达标时，若只启用 `residual_tol` 则报告 `residual_too_small`，其他组合报告 `accuracy_reached`。两者只解释停止原因，不另设 `meets_tolerance`。

**Model selection。** 停止决定 terminal iteration $T$，`ModelSelectionRule` 决定 retained iteration $t_\ast$。只比较完整的非空 prefixes。非空 preselection 可直接停在 $t=0$，也可在后续扩展后选回 $t=0$。第 0 步仅计算已启用的 stopping 和 model selection 所需的 metrics，包括 custom rules。空集起步默认省略。不另设 initial diagnostics 选项。

| Rule | 保留的 prefix |
|---|---|
| `keep_best_rmax`（两个 solver 的默认值） | `residual_max` 最小者，完全并列取最早步 |
| `keep_best_rmse` | `residual_rmse` 最小者，完全并列取最早步 |
| `keep_last` | 最后一步 |
| `best_score` | 指定字段最早达到最小值的步。每个候选都须有该字段，不为第 0 步补造单步 score |

Custom rule 接收完整的可选序列。仅更换有效的 model selection rule 不改变选点路径、终点和逐步 History。Residual metrics 可能上升，retained model 可以早于终点，也可能未达到触发停止的阈值。

### g. Solver 与模型交付

每个 solver 实例最多成功拟合一次。`fit()` 开始时记录实际配置 `fit_config_`，包括 kernel、两类规则、budget、tolerances 和生效的默认值。使用保留原始类型的 dictionary，后续配置修改不改变该 snapshot。

| 正常停止时的路径 | `fit()` 的结果 |
|---|---|
| $m=T=0$ | 抛出 `ValueError` 说明首次扩展未成功的原因。不调用 model selection，不发布空模型或空 History。独立 greedy loop 可正常返回零步 |
| $m>0,\ T=0$ | 配置有效时交付完整 initial model，History 存在且为空 |
| $T>0$ | 按规则交付非空 retained prefix，保留全部 $T$ 条 records |

计算异常或规则出错时整次拟合失败，不以较早的 prefix 代替。模型、完整 History、配置 snapshot、数据概况和必要输出准备成功后统一发布，返回 solver 自身。JSON conversion 不参与拟合。失败可在原实例重试。成功后保护已发布结果，再次拟合报 `RuntimeError`。取消全包的 `_immutable_copy()` 和 `_ArrayView`，保留必要的 snapshot 和模型独立性。

**Back substitution。** 取 $n=m+t_\ast$，按 selection order 记 $J=(i_1,\ldots,i_n)$。从 $B$ 取 triangular block $L=B[J,:n]$，用前 $n$ 个 Newton coefficients $a$ 在求解尺度上做 back substitution。未启用 condition normalization 时解 $L^\top c=a$。常规拟合只对 retained prefix 做一次 back substitution，沿用已有浮点运算顺序。无需先恢复完整 numerical state。

启用 condition normalization 时解 $L^\top \widehat c=a$。Collocation 仅在此后还原一次 $c_k=\widehat c_k/s_{i_k}$。$\widehat c$ 只作中间量。交付的 kernel coefficients 必须为有限 `float64`。Back substitution 或尺度还原中发现非有限 coefficient 或非零分子除后变零，拟合失败。若此前的内积已经 underflow 为零，除法检查可能无法识别。

**Retained model。** 以下 attributes 均可在 `retain_fit_state=False` 时读取。

| GreKInterpolator | GreKCollocator |
|---|---|
| `kernel` | `kernel` |
| `selected_indices_` | `selected_indices_` |
| `selected_centers_` | `selected_points_` |
| `selected_kernel_coefficients_` | `selected_kernel_coefficients_` |
| `n_selected_` | `n_selected_` |

Indices 包含 preselection，指向原输入。Coordinates 的 shape 为 `(n_selected, d)`，与 indices 和原始尺度的 kernel coefficients 按 selection order 逐行对齐。`n_selected_` 是 retained model 的 expansion size，计数无需复制 array。Collocation 使用 global indices。同一 point 对应不同 selected functionals 时重复出现。`selected_points_` 可按需构造，不另设 `selected_functionals_`。需要同时读取 points、operators 与 coefficients 时用 `get_kernel_expansion()`。Condition normalization factors 保留在内部供计算和 verification 使用。

**Prediction。** 两者均以 `predict(X)` 计算 function values，只检查新输入及其 dimension，空输入返回零行，重复行保持原序。计算结果须与 retained kernel expansion 数学等价，尊重 custom kernel 的定义。常规 `fit()` 和 `predict()` 无需构造 expansion object。

- Interpolation 直接调用拟合时 kernel 的 `eval_prod(X, S, c)` 计算 $K(X,S)c$，由 Kernel 决定分块与内存使用。
- Collocation 在 `fit()` 结束时按各组 global index 区间用 boolean mask 一次性分组，组内保持 selection order。Selected points、operators 和原始尺度 coefficients 同步排列。`predict()` 直接用分组数据做 block evaluation，`evaluate()` 计算 functional values。由 solver 取得的 expansion 使用相同的 group order。

### h. History、verification 与保存

**记录。** 所有有独立使用价值的计算结果均可从 solver 或 History 取得。`is_fitted_` 表示拟合成功，`fit_time_sec` 覆盖完整拟合。`stop_reason_` 和 `n_selected_terminal_` 描述终点及其规模 $m+T$，`retained_iteration_` 给出 $t_\ast$。

`solver.history_` 覆盖第 1 至 $T$ 步，包括 $t_\ast$ 后的成功扩展。`len(history)` 给出步数，`records`、`get_field_values(name)` 和 `records_to_dicts()` 提供访问与导出。每步保留一条 scalar record，不逐步保存完整 state。Solver 不重复提供逐步 metrics 的 attributes。

| 时点 | Record |
|---|---|
| Selection，更新前 | selected index、selected absolute residual、selected power、score 和 log score |
| 构造 | normalization factor 和带符号的 Newton coefficient |
| 更新后 | iteration、累计规模 $m+t$、`residual_max`、`residual_rmse` 和 `power_max` |

每个成功的 greedy step 写入 History 后调用一次可选的 `step_observer(record)`。每次 `fit()` 的 `step_observer` 默认为 `None`。两个 solver 均支持 `verbose=False`、`report_every=10`。Solver 负责进度输出，`report_every` 不改变 callback 频率。Callback 只在本次调用有效，不写入 solver、`fit_config_` 或 pickle。

**Quality。** `retained_quality_` 返回已有 metrics 组成的 dictionary。$t_\ast>0$ 时取 History 第 $t_\ast$ 步的三项 Diagnostics。仅当 $t_\ast=0$ 时保留已计算的 initial quality，不补算缺项。$T>0$ 时 terminal quality 取最后一条 record，$T=0$ 时复用 `retained_quality_`，不另设 `terminal_quality_`。

**State。** 默认 `retain_fit_state=False`，initial residual 和 initial squared power 用完即可释放，不另留完整输入副本。设为 `True` 时保留输入 snapshot 和截至 $t_\ast$ 的构造数据。Interpolation 的 initial residual 可与只读的 $y$ 共享存储。较早的 retained prefix 仅在需要 state 时恢复 residual 和 squared power。

仍持有相应数据时，`training_data_` 和 `collocation_data_` 分别提供 TrainingData 和 CollocationData。两者均从 `retained_state_` 访问 GreedyState，按需用 `at_iteration()` 或 `slice_prefix()` 回看可用前缀。需要研究 $t_\ast$ 之后的 numerical state 时，在可复现条件下用 `keep_last` 和 `retain_fit_state=True` 重跑。

**Verification。** `grekic.analysis.verify_iteration(solver, t)` 在持有相应 state 时按需核验 $0\le t\le t_\ast$。History 反映 greedy 递推，prediction 使用交付的 kernel coefficients。浮点下 selected power 与实际 Newton diagonal 可能不同，两种 expansion 的求值也可能有显著差异。Verification 独立于默认拟合流程。

- 按 selection order 取得对应 prefix 的 triangular block、Newton coefficients 和 normalization factors。更早的非空 prefix 单独做 back substitution 并还原尺度，不截取交付模型的 coefficients。无需重建完整 Gram matrix。
- 对原训练 points 或 functionals 计算两种 expansion 的实际结果，逐行取 discrepancy（Newton 减 kernel）。在同一求解尺度上与已有的 residual metrics 对照。第 0 步没有 History record，不补造历史指标。两种 expansion 可能共用公式，结果一致仍需独立参照才能判断公式正确性。
- 若更早 prefix 的 back substitution 或尺度还原检出非零分子除后变零，抛出 `FloatingPointError`，指出步号与运算，本次不返回报告。核验不改写已拟合模型、History、prediction 记录、停止原因或选模结果。

取消逐步 condition number 计算及 `store_cond`、`condition_number_provider`。`estimate_cond(A)` 由调用者选择实对称正定 matrix 和尺度。沿用对称化后的 eigenvalue 判据，计算所得最小 eigenvalue 非正时发出 warning 并返回 `np.nan`。

**Summary。** `result_summary()` 按需组织独立的严格 JSON-compatible dictionary，保留原始计算记录。无法直接表示的字段局部替代，尽量保留其余信息。导出不补算，不以 JSON 的表达范围限制拟合或选模。

| 内容 | 来源 |
|---|---|
| `solver_type`、`data`、`config`、`fit_time_sec`、`stop_reason` | Solver 类型、数据概况、`fit_config_`、完整拟合计时及停止原因 |
| `initial_model` | 仅 `n_selected`，即 $m$ |
| `terminal_model` | `n_selected` 和已有的 `quality` |
| `retained_model` | `iteration`、`n_selected`、`selected_indices`、`kernel_coefficients` 和 `quality`。Coefficient statistics 由调用者按需计算 |
| `history` | 全部 $T$ 条 records，$T=0$ 时为空列表 |

`predict_summary()` 只记录最近一次成功 `predict()` 的 `n_points`、`n_selected` 和 `predict_time_sec`。计时包括输入检查与求值，也可直接从 solver 读取。失败调用、`evaluate()` 和 verification 不覆盖该记录。无需保存 prediction values。

**Persistence。** `save(path, mode="compact")` 和原生 pickle 默认使用 compact save。

- Compact save 保留 retained model、`is_fitted_`、`fit_time_sec`、`stop_reason_`、`n_selected_terminal_`、`retained_iteration_`、`retained_quality_` 和 `fit_config_`。保存时提取已有 quality，重载后无需 History 即可读取。省略完整输入、GreedyState、History 及先前的 prediction 记录。
- `mode="full"` 另存 History、fit diagnostics、最近一次成功的 prediction 记录以及仍持有的输入与 retained state。已释放的数据无法恢复。
- Compact save 重载后可继续 prediction、支持的 evaluation 和再次 compact save。缺少 History 时请求 `result_summary()` 或 full save 报 `RuntimeError`。保存失败保护原文件。重载后仍遵守一次成功拟合的约定。

## 5. 继承、迁移与验证

本轮以 2027-01-01 架构审查前冻结的工作树为对照（基于 `3895414`，含当时的直接 prediction 改动）。本文明确调整之外，延续既有数学前提、行为、异常和研究用途。保留 `grekic.interpolation.interpolator` 的存档路径。已移除的 `PolynomialKernel` 和 `"polynomial"` 工厂选项不恢复，旧存档由创建它的版本读取。

**输入与数值行为。** 数值参数拒绝布尔值及数值字符串，开关仅接受 Python `bool`。坐标和 target values 不得通过丢弃虚部接受复数。整数索引可混用 Python 和 NumPy 整数。保护稳定的 greedy 决策和连续数值结果。发生差异时先定位首个分歧，区分设计改变与舍入影响，沿各自路径核验并评估对研究结论的影响。按具体对象、尺度和敏感性确定误差依据。验收容差不进入算法的并列或停止判断。

**术语。** 代码、测试和文档按含义区分 functional $\lambda_i$、functional value $\lambda_i(u)$、condition $\lambda_i(u)=y_i$ 和 target value $y_i$。无 targets 的分组用 `Group`，带 targets 的数据用 `TrainingData` 或 `CollocationData`。旧的统称及其缩写随对应接口退役。

**迁移边界。** 以本文的公开入口、数据顺序和尺度为准。迁移时核对旧 import、旧 full save 引用的模块路径和 `mode="default"` 到 `mode="compact"` 的改名。

| 原入口或数据 | 本轮决定 |
|---|---|
| `point_selection_rule`、Collocation 的 `max_terms` | 分别改用 `selection_rule` 和 `max_functionals` |
| `build_training_data()`、`duplicates.py` | 直接构造 TrainingData，判重和清洗归调用者 |
| Kernel 的单侧训练上限 | 改用 `max_collocation_order` |
| 具名 spatial derivative 与相应 diagonal methods | 改用 `op_eval`、`op_cross_diagonal`、`op_diagonal` 或批量 partial derivatives。取消旧方法及其自动识别。Custom kernel 的专用公式用 `op_eval_direct` 提供 |
| `FunctionalPairRegistry`、`GeneralizedKernelEvaluator`、公开的 callable binding | 改用 Operator、Kernel 的 `op_` 方法和多组求值函数 |
| `GreedySolverState`、`process.py`、`basis_builder` | 统一用 GreedyState，两个入口共用 loop，传入 `column(j)`。`representer_coefficients()` 改为 `kernel_coefficients()` |
| `selected_condition_indices_`、`kernel_expansion_.coefficients` | 通过 `selected_indices_`、`selected_kernel_coefficients_` 按 selection order 读取 |
| `selected_condition_scales_`、`condition_scales_`、`selected_representer_coefficients_` | 不再单独公开。读取 grouped solution 用 `get_kernel_expansion()` |
| `GreedyHistory.to_dict()` | 导出逐步记录用 `records_to_dicts()` |

- **PU-GK。** 保护全部论文实验。第 6.2 节的 13 个 global models 和 32 个 PUM models 逐份读取原件并复算。区分固定存档求值、重新拟合、greedy path 和性能。34 步流程可合并不同构建的有效记录并定向复验。曲面实验区分原件及去除无效零偏移的副本。显著变化追踪到科学结论及其定量依据。
- **跨包调用。** 核对 `GreKApproximator` 的 `store_cond`、旧 `solver.estimate_cond()`、`predict_time_sec` 及 `nonlinear_optimal_recovery` 通过默认 registry 实现的 `supports_shared_cross_columns()`。PU-GK 从 coefficients 计算各 subdomain 的 `l2_norm` 和 `linf_norm`，再汇总 distribution。Prefix 核验从 retained state 读取 Newton 数据，保留独立数值参照。
- **PUSM。** 后续可直接保留独立 KernelExpansion 作为 local solution，由 PUSM 负责 domain 检查。既有 workaround 不要求 GreKIC 公开 normalized coefficients 或 condition normalization factors。
- **NGKC。** 重新 linearize 时由下游决定继承哪些 points 及其顺序，使用新的 operator 和 target values 重新构造 initial model。Budget 等于继承数量时只求解该模型。相同 linear problem 可继续使用已有 state，跨 linearization 只复用仍有效的 kernel blocks 或 columns。
- **Nonlinear residual selection。** NGKC 在首次 selection 前按完整 initial model 初始化 workspace。`step_observer` 读取原有 $n$ 列 `state.basis_values[j, :n]`，结合 record 的 normalization factor、Newton coefficient 和下游提供的同尺度 column，增量维护 $V_{ik}=N_k(x_i)$ 和 $w_{n+1}(X)=w_n(X)+a_{n+1}N_{n+1}(X)$。自定义 SelectionRule 使用下游计算的 nonlinear residual 选择 index。GreKIC 继续用 linear problem 的 signed residual 计算 Newton coefficient 并递推。Adaptive relinearization 与相应 stopping 归 NGKC。

PUM、PUSM 可按需调整，BEGKC 可重做接入。BEGKC 和跨包验证中的旧具名方法调用迁至新入口，保留原有数学保障。GreKIC 本轮不承担 NGKC 的迁移或旧入口兼容。

**测试与性能。** 继承旧测试实际保护的行为，可重组用例或替换失效的触发条件。单元测试按模块组织，行为测试按 A 研究工作流、B solver、C greedy algorithm、D 数学组件、E 数值基础五层核验。算法和数学组件均能独立验收。区分单包结果与跨包实验。

本轮对照 baseline 检查直接 prediction、Collocation 逐列计算和固定 operators 的复用。性能比较使用代表性 workload，完整研究实验主要用于正确性复现。本轮收尾后另以新版本为 baseline 做专项 profiling，包括 custom kernel 的 `diagonal` 与 `op_cross_diagonal` 逐点 fallback 在 initialization 和完整 `fit()` 中的实际耗时。
