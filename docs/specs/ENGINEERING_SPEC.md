# GreKIC · Engineering Spec

本文约束 [GreKIC 设计共识](../CONSENSUS.md) 中的工程行为。数学对象和成立条件见 [Mathematical Spec](MATHEMATICAL_SPEC.md#m1)，判定方法见 [Acceptance Spec](ACCEPTANCE_SPEC.md#criteria)。Python 的行与列从 0 编号。第 0 步表示完成 initialization，之后每次成功的 greedy extension 计一步。

[Construction](#construction) · [a. Kernel](#a) · [b. Operator](#b) · [c. KernelExpansion](#c) · [d. 输入与尺度](#d)

[e. Greedy construction](#e) · [f. Selection 与 stopping](#f) · [g. Solver](#g) · [h. History 与保存](#h) · [迁移](#compatibility)

<a id="construction"></a>

## Construction

使用 setuptools、Python 3.10 及以上版本，NumPy 为唯一运行时依赖。开发和测试依赖单独管理。`pyproject.toml` 和 `tests/` 位于仓库根目录，安装 `src/grekic/`。从安装后的包核验公开入口，使用说明与示例同步更新。

### 导入与依赖

| 入口 | 公开用途 |
|---|---|
| `grekic` | `GreKInterpolator`、`GreKCollocator`、`Operator`、`KernelExpansion`、内置具体 kernels 与 selection rules。常规配置、拟合、预测无需导入实现模块 |
| `grekic.kernel` | `Kernel`、`RBFKernel`、各具体 kernel、`Operator` 和自定义公式接口 |
| `grekic.greedy` | `SelectionRule`、`ModelSelectionRule`、内置规则、独立调用所需的 `GreedyState` 和 `run_greedy_process` |
| `grekic.analysis` | `verify_iteration` |
| `grekic.utils` | `estimate_cond`、Euclidean distance 计算与通用 validation |

同名入口引用同一对象。读 attributes 和接收 callback 不要求调用者导入返回类型。`_Solver`、`GreedyFitResult`、`fit_greedy_model` 及内部计算辅助对象不进公开 API。公开调用无需了解内部文件划分。包内依赖指向定义所在模块，避免经包根反向导入。

文件组织遵循 [Consensus §3](../CONSENSUS.md#3-整体架构)。尤其要满足以下依赖关系。

- `kernel/kernels.py` 中的 `Kernel` 将自身传给 `generalized_kernels.py` 的函数。后者负责 `Operator` 与单个 block 的求值规则，不反向导入 `Kernel` 或具体 kernel classes，不依赖 Collocation。`radial_kernels.py` 和 `weighted_kernel.py` 各自维护专用计算。
- `collocation/evaluation.py` 的独立函数组织多个 blocks。`expansion.py` 可以使用 `Group`、Kernel 和这些函数，不依赖 solver、`CollocationData`、Greedy 或 target values。`interpolation/interpolator.py` 同时定义 `TrainingData` 和 `GreKInterpolator`。
- `greedy/selection.py` 和 `model_selection.py` 分管两类规则，`state.py` 负责单步计算、prefix reconstruction 及 back substitution，`history.py` 负责记录。两个入口同文件、同一份 loop，文件名暂定 `fitting.py`。Greedy 不导入具体 kernel、operator、solver 或任何 normalization 模式。
- 两个 solver 各自实现 `fit`、`predict`、`get_kernel_expansion`。`_solver.py` 的轻量基类共用 attributes、summary 和 persistence，无数学流程调度职责。`analysis/verification.py` 仅在明确请求时使用已拟合结果。

<a id="blocks"></a>

### 工作区、输入与检查

一次拟合固定一组输入。点矩阵为 `(n, d)`，$d>0$，一维问题也保留第二轴。训练时 $n>0$。坐标、targets、coefficients 为有限实数，不通过丢弃虚部接受复数。数值判断以实际转换后的 binary64 输入为准。

| 参数 | 入口责任 |
|---|---|
| 整数和索引 | 接受 Python 和 NumPy 整数，允许混用。逐项检查后再转换，拒绝浮点数，即使值为整数。Python 索引范围左闭右开，底层索引工具越界报 `IndexError` |
| 实数 | 接受上述整数与实浮点标量，取值范围按具体参数。数值输入拒绝布尔值及数值字符串 |
| 开关 | 只接受 Python `bool`。布尔 mask 与开关分别校验 |
| 新的 arrays | `utils/validation.py` 的 dtype conversion、shape、dimension、finiteness、scalar 与 result checks 独立组合。仅检查 shape 不扫描 finiteness |
| 外部结果 | 核对原始 shape、实值、有限性和特定定义域，先检查再做可能掩盖问题的 slicing、broadcasting 或类型转换。禁止把布尔矩阵当作实数公式值 |

`TrainingData`、Collocation 输入、独立 expansion 和独立规则在各自入口检查新输入一次。`predict` 只检查本次 evaluation points 和维度匹配。内部直接沿用仍然成立的保证，构造 state、逐列调用及组装结果不重新扫描已验证的数据。Kernel 构造时检查自身参数。其计算方法及内部距离函数的输入由调用者保证，独立调用也遵守这些前提。每个新结果由产生方或接收方核对一次。仅当实际执行已知内置逻辑时才能沿用该实现的保证，不能根据父类或名称推断。

- 输入符合要求时可直接引用。调用者在 `fit` 期间保持输入不变。固定 kernel column 即使是可写 cache view 也只读。只在独立工作区内做原位更新。
- 拟合返回后原输入的修改不得改变已交付模型。`retain_fit_state=True` 时能读取拟合时的输入。不得通过改动取出的记录破坏已交付结果。保留必要 snapshot 或独立存储，不沿用 `_immutable_copy` 和 `_ArrayView`。
- 自定义 kernel、weight 及公式在求值和重载后仍须保持数学一致。提供者负责外部状态，GreKIC 不冻结闭包。
- 训练按需取 diagonal 和单列，不预先组装或逐列另存完整 candidate Gram matrix。乘积默认分块，小问题可一次完成。用户显式请求的矩阵、上游提供的缓存、所选子系统和 Newton workspace 与此区分。
- 运行时用稳定的等价表达、齐次 scaling、`log1p`、`hypot` 等标准运算及必要检查。GreKIC 不自行拆解 exponent 和 mantissa，不为 subnormal numbers 或 exponential tail 设计专用恢复分支，不用高精度复算挽救结果。对 kernel 的微分求值，也不为极端尺度专设 exponent splitting 或 compensated summation。这些限制不涉及标准数值库内部如何实现基本运算。失败时区分可丢弃的工作区和已发布结果。

<a id="a"></a>

## a. Kernel 与 derivatives

### Kernel 定义与点值

令 $X,Y$ 分别有 $n,m$ 行，空间维度均为 $d$。依据 [数学 §1](MATHEMATICAL_SPEC.md#m1) 和 [§6](MATHEMATICAL_SPEC.md#m6)，内置 Gaussian、Matérn 3/2、5/2、7/2、9/2 使用 Euclidean distance 和有限非负 $\gamma$。`evaluate_distances(r)` 接收原始距离。`RBFKernel` 不再接收 `distance_metric`。

$\gamma>0$ 时各内置 radial kernel 对互异 points 严格正定。Diagonal 为 1。$\gamma=0$ 时恒为 1，正阶导数为零，非空点列的 Gram matrix 的 rank 为 1。单点仍严格正定。`is_spd` 表示任意互异点列上的保证，`is_spd_on(X)` 针对具体点列。重复坐标不能获得严格正定保证。无保证不等于判定奇异，求解过程也不以此自动拒绝输入。对选中 functionals 的 Gram matrix，正定性取决于对应 Riesz representers 的线性无关性。完整 candidate matrix 允许奇异。

| 入口 | 结果与职责 |
|---|---|
| `eval(X, Y)` | shape `(n, m)`，$M_{ij}=K(x_i,y_j)$ |
| `diagonal(X)` | shape `(n,)`，$K(x_i,x_i)$。默认逐行调用 `eval`，先检查单个 `(1,1)` 结果再读值 |
| 第 $j$ 列 | 对应 $M_{:j}$，保留所有候选行及其顺序 |
| `eval_prod(X, Y, c)` | 以长度 $m$ 的 coefficients 返回长度 $n$ 的 $Mc$。默认分块调用 `eval`，核对实际返回矩阵再相乘 |

继承 `Kernel` 时只实现 `eval` 即可用于 Interpolation。允许覆写 diagonal 和 product。内置 radial kernels 和 WeightedKernel 保留专用 diagonal。重排、重复或截取行列后结果按相应位置对齐。子类覆写点值后，matrix、diagonal、column、零阶 partial derivative、product、prediction 与 expansion 必须尊重该定义。

`pairwise_euclidean_distance` 与 `pairwise_squared_euclidean_distance` 独立计算。令 $z=x-y$，两侧方向投影均使用该 $z$。交换两侧，距离矩阵转置，方向投影相应转置并变号。重合点即使在非对角位置也精确给出零距离、零平方距离和零投影。投影为零不能推出点重合。近邻不按容差合并。距离本身可表示时，不能仅因平方不可表示而丢失它。点对几何及尺度依据见[数学 §6](MATHEMATICAL_SPEC.md#m6)。

### Regularity 与公式范围

矩形 block 的 mixed partial derivative $D_x^\alpha D_y^\beta K$ 以第一个 argument 的 multi-index 在前。每个 multi-index 长度为 $d$，各分量为非负整数，判阶时不允许整数回绕。仅在数学上允许交换两侧求导时才能用转置恒等式。先求导再取同位值，不能由 $K(x,x)$ 为常数推出 mixed derivative 为零。

| Kernel | 对称训练每侧上限 $k$ | 独立请求两侧总阶上限 | 通用公式 |
|---|---:|---:|---|
| Gaussian | $\infty$ | $\infty$ | 高阶 Hermite |
| Matérn 3/2 | 1 | 2 | 每侧至多二阶且总阶至多 2 |
| Matérn 5/2 | 2 | 4 | 每侧至多二阶 |
| Matérn 7/2 | 3 | 6 | 每侧至多二阶 |
| Matérn 9/2 | 4 | 8 | 每侧至多二阶 |
| 零尺度常数基核 | $\infty$ | $\infty$ | 正阶导数为零 |

Matérn 各行指正尺度。对称训练在任何 diagonal 或 column 组装前对全部行判阶。独立请求只检查实际涉及的 pairing，无需额外的自配对。Matérn 3/2 支持一阶 directional derivative collocation，允许 Laplacian 与点值独立配对，不允许 Laplacian 自配对。Matérn 7/2 的三阶自配对可能在数学上成立但缺少可执行公式。已知超限与缺少公式分别按 [b](#errors) 处理。

`kernel.max_collocation_order` 可在拟合前直接读取，返回表中单侧上限 $k$，无上限为 `inf`，未知为 `None`。WeightedKernel 沿用 base kernel 的训练上限。该值不承诺公式可用，也不直接给出独立请求的总阶上限。

自定义 kernel 的 regularity 可以未知。用户编写的内置 kernel 子类按 custom 处理。继承关系本身不授予 strict positive definiteness、regularity 或专用优化权限。用户可显式声明有依据的保证。点值覆写不能自动推导正阶公式。自定义 radial kernel 的默认差分只供显式调用并警告，拟合、operator evaluation 和 expansion 不隐式采用。

### 独立 partial derivatives

- `partial_derivative(X, Y, alpha, beta)` 返回 $(n,m)$ 的 $D_x^\alpha D_y^\beta K(X,Y)$。双侧零阶与 `eval` 一致。
- `partial_derivatives(X, Y, requests)` 接受有序的 `(alpha, beta)` 序列，依次给出每个请求的 block，保留重复项和零阶项。默认逐项调用单项入口，批量优化不得绕过单项覆写。
- 完整 gradient 可按坐标顺序将 $(e_i,0)$ 或 $(0,e_i)$ 对应的 blocks 沿末轴组装为 `(n,m,d)`。`Operator(gradient=a)` 给出 directional derivative。

### 径向核的计算

`RBFKernel` 与具体径向核族通过缩放径向导数因子衔接。对于 $K(x,y)=\phi(r^2/2)$，空间微分总阶数 $n=|\alpha|+|\beta|$ 和径向求导阶数 $k$ 共同确定所需因子 $F_{n,k}(r)=r^{2k-n}\phi^{(k)}(r^2/2)$。重合点采用解析极限。两侧 functionals的数学适用性仍分别判断。

- `RBFKernel` 根据空间链式法则确定所需因子，处理坐标、组合系数、换侧符号和算子收缩。
- `MaternKernel` 共享半整数 Matérn 的径向递推，合并可消去的负幂并给出重合点极限。各具体 Matérn 核提供径向多项式和光滑性信息。
- `GaussianKernel` 提供相应径向因子，保留 Hermite 偏导公式及其批量计算能力。

**Gaussian 一、二阶导数。** 通用偏导和专用算子按[无量纲半径与径向因子](MATHEMATICAL_SPEC.md#m6)或等价公式安排乘法次序，减少中间量提前下溢造成的信号丢失。核值舍入为零不能单独作为导数置零的依据。极端尺度仍受[运行时边界](#construction)限制，须说明对导数、配对和拟合的实际影响。

**径向导数与空间导数。** `evaluate_distances_gradient` 和 `evaluate_distances_laplacian` 分别给出 $\psi'(r)$ 与 $\psi''(r)$。令 $r=\|x-y\|_2>0$，$u=(x-y)/r$，则

$$
\nabla_x K=\psi'(r)u,\qquad
\nabla_y K=-\nabla_x K,\qquad
\Delta_x K=\psi''(r)+(d-1)\psi'(r)/r.
$$

尤其在 $d>1$ 时，单独使用径向二阶导数通常会漏掉空间 Laplacian 的第二项。

对支持的阶数先合并可消去的负幂。单独的径向因子出现奇异表达，不足以判定空间导数不存在。

**重合点。** $r=0$ 时不定义单位方向 $u$，取所请求空间导数的解析极限。对上述内置径向核在支持范围内的导数，[径向微分公式](MATHEMATICAL_SPEC.md#m6)中只有 $\eta=2\kappa$ 的项可能保留。例如在 $x=y$ 处，

$$
\partial_{x_i}\partial_{y_j}K=
\begin{cases}
2\gamma\,\delta_{ij} & \text{Gaussian},\\
\gamma^2\,\delta_{ij} & \text{Matérn }3/2.
\end{cases}
$$

对角捷径、错位重合点和逐点调用必须满足同一极限。

<a id="b"></a>

## b. Operator 与 kernel evaluation

<a id="bind"></a>

### Operator 的数据边界

`Operator` 描述已经在一组 points 上确定的 linear differential operator。第 $i$ 行代表的 functional 为 $\lambda_i=\delta_{x_i}\circ L$。调用者在外部定义、求值并传入 numerical coefficients。GreKIC 不接受代替这些数值的 coefficient callables，不提供公开 `bind(X)`。Nonlinear iteration、更新 linearization、跨问题 cache 与 integral functionals 均在包外。

| Keyword | 作用于未知函数 $u$ | 与 `X.shape == (n, d)` 的关系 |
|---|---|---|
| `value` | $a_i u(x_i)$ | scalar 或逐行 `(n,)` |
| `gradient` | $b_i^\top\nabla u(x_i)$ | 给定 $d$ 维 direction 或逐行 `(n,d)`，保留其长度 |
| `laplacian` | $c_i\Delta u(x_i)$ | scalar 或逐行 `(n,)` |
| `partials` | $\sum_\alpha p_{i,\alpha}D^\alpha u(x_i)$ | 从 multi-index 到 scalar 或逐行 coefficient 的映射 |

各项可组合。所有 coefficients 必须为有限实数。Multi-index 非空、长度为 $d$，各分量为非负整数，允许全零。与 points 对齐时检查维度和行数，即使某项为零也不得隐藏错误 shape。输入已给定的 scalar 保留为 scalar，切片、重排、分块按相同 indices 同步选取逐行数据。新 points 由调用者另给相应的 Operator。

`Operator(laplacian=-a, value=c)` 只对 $u$ 求导。Robin condition 的 $b_i=\beta_i n_i$ 由外部计算，提供者保证 $n_i$ 非零且 $\alpha_i,\beta_i$ 不同时为零。一般 linear combination 允许零 functional，仍保留行号。显式 `laplacian` 保持专用结构。`partials={(2,0): 1, (0,2): 1}` 不触发自动识别 Laplacian。Docstring 与示例须说明专用写法。

<a id="simplify"></a>

### 判阶与化简

对每行、每个 multi-index 合并各分量的贡献。`gradient` 展开到 $e_k$，`laplacian` 展开到 $2e_k$，`value` 对应零阶。按输入顺序作浮点累加，只有实际为零才消去，不设截断容差。取余下项的最高阶做 [regularity 检查](#a)。没有活跃项时结果为零。判阶结果不自动改写实际求值输入。

两类 kernel 均可跳过原本为零的项。内置 kernel 可合并重叠贡献，减少 numerical cancellation，保留可用专用结构。Custom kernel 默认按原显式表达求值。即使判阶时发现抵消，也不能替它改写为另一套导数请求。跨项化简由调用方或 custom kernel 决定。仅改动外部 numerical coefficients 不改变 kernel 分类。

<a id="dispatch"></a>

### 每个有序 pairing 的求值规则

设 $A_{ij}=L_i^{(1)}M_j^{(2)}K(x_i,y_j)$。`op_eval(X,Y,L,M)` 接收完整表达。默认实现分别求各有序 pairing，按双线性相加。

1. 两侧各取 `value`、`gradient`、`laplacian` 中的一个分量，共九种有序 pairing。优先使用当前 pairing 的 direct formula。默认 dispatch 对 custom kernel 的单个 pairing 只通过 `op_eval_direct(X,Y,L,M)` 提供专用公式，不查找旧具名方法。该 hook 可选，每次接收两个各含一个分量的 Operator。返回完整 `(n,m)` 贡献，已含两侧全部 coefficients，外层不再次相乘。
2. 公式缺失或明确报告未实现时，对该 pairing 两侧同时按定义展开。含显式 `partials` 的 pairing 直接走此路径。使用 [a](#a) 的 partial derivatives，外层乘对应的逐行、逐列 coefficients。
3. 所有实际需要的交叉项都可算才能使用这次展开。缺项时可短路，丢弃该 pairing 的部分结果，不规定访问顺序。先遇普通异常则立即传播。不同 pairing 可采用不同路径，同一 pairing 不拼凑不完整公式，不自动搜索其他等价表达。
4. Built-in kernel 可在条件成立时使用 symmetry。计算复用见[分块求值](#batch)。Custom kernel 自行决定是否调用反向公式，GreKIC 不替它交换方向补齐缺项。外部定义不得因继承内置实现而被绕过。

例如 `value + laplacian` 与右侧 `gradient` 配对，第一项可直接算，第二项缺 direct formula 时需覆盖其所有活跃 $D_x^{2e_k}D_y^{e_l}K$。若第一项已成功，第二项缺少必要公式，整个请求仍失败。

### WeightedKernel

`WeightedKernel` 随包提供，使用与其他 custom kernel 相同的公开接口。$K_w(x,y)=w(x)K(x,y)w(y)$。实权重保持 positive semidefiniteness。仅当 base kernel 对给定点列有严格正定保证且各 weight 非零时沿用该点列的保证。允许负 weight。常数 weight $c$ 给出 $c^2K$。即使基核恒为 1，$K_w$ 的导数也可能非零。

- `weight(X, alpha)` 接收 `(n,d)` points 与 $d$ 维 multi-index，返回 `(n,)` 有限实数。零阶取函数值，已知导数为零时给出零。缺少必要导数报告具体原因，不能用零替代。乘积 weight 的构造和递归求导由提供者负责。
- `op_eval` 与 `op_cross_diagonal` 各自接收完整 $L,M$，对两侧应用 $T_w(L)u=L(wu)$，再调用 base kernel 的对应方法。保留显式专用结构，例如 $\Delta(wu)=w\Delta u+2\nabla w\cdot\nabla u+(\Delta w)u$。一般 partial 按 [Leibniz rule](MATHEMATICAL_SPEC.md#m9) 计算。每侧每层只应用一次，外部 coefficients 不参与微分。
- 若 $w(x_i)=0$，则 $K_w(x_i,\cdot)=0$。计算第一侧 derivative 时，先用 product rule 再代入零点，得到 $D_a^{(1)}K_w(x_i,z)=D_a w(x_i)K(x_i,z)w(z)$。须保留这一项，derivative 自配对也可能非零。不因 weight 零点放宽已知训练阶数限制。
- 一次 evaluation 内，同一组固定 points、同一 weight、同一 multi-index 的值按需计算并复用。不同输入分别计算。不跨独立 evaluation 缓存。通用 dispatch 不识别 WeightedKernel，不在其他公式失败后附加剥离 weight 的路径。

<a id="batch"></a>

### 单个 block 与多组数据

| Kernel API | 结果 | 默认实现 |
|---|---|---|
| `op_eval(X,Y,L,M)` | $A$，`(n,m)` | 依上文按有序 pairing 计算 |
| `op_cross_diagonal(X,Y,L,M)` | 调用者保证 $n=m$，返回 `(n,)` 的 $A_{ii}$ | 逐对取两侧对应行及 coefficients，调用 `op_eval`。无需计算非同位项 |
| `op_diagonal(X,L)` | `(n,)` 的自配对值 | `op_cross_diagonal(X,X,L,L)` |
| `op_eval_prod(X,Y,c,L,M)` | $Ac$，`(n,)` | `c` 为 `(m,)`，分块调用 `op_eval` 并累加 |

各方法的 docstring 说明参数作用侧、逐行对应关系和 shape。Cross-diagonal 允许为负。内置实现保留专用路径，custom 可按需覆写，未处理时可调用 `super()`。专用路径必须保持数学含义，无额外的 direct hook。

一次求值内，内置 radial kernels 对固定的有序点对按需计算距离、方向投影和 radial factors。批量 derivatives 或不同 pairing 重复需要相同量时须复用，允许融合计算。投影区分作用侧和方向，radial factors 区分 $(n,k)$。独立调用使用当次输入，不复用过期结果。

多组输入由 `collocation/evaluation.py` 的函数组织。按请求只处理实际需要的 blocks。Diagonal 逐组计算，`column(j)` 先用 offsets 定位右侧 global index，再对每个左侧 group 计算该列。Matrix 请求组装完整结果，product 分块相加。重排、切片和重复行须对应原始 positions。单组 cross-diagonal 不要求 GreKIC 提供下游专有的多组 layout。批次公式仅报告整批未实现时，可按[上述规则](#dispatch)回退，无须拆批搜索可算子集。

<a id="errors"></a>

### 失败边界

| 情形 | 处置 |
|---|---|
| 非法输入、已知数学超限 | `ValueError`，指出参数、要求或实际请求。显式公式不能解除已知限制 |
| 数学上允许但缺必要公式 | 合法路径用尽后 `NotImplementedError`，尽可能指出 kernel、作用侧、阶数或 pairing |
| 必要 weight derivative 缺失 | 保留具体原因并停止。即使 `DerivativeUnavailableError` 继承自 `NotImplementedError` 也不得误作普通缺项 |
| 外部计算异常、非有限值、错误 shape | 在实际访问处失败，保留原因，不触发公式切换。单次求值失败不改写已有模型 |

<a id="c"></a>

## c. KernelExpansion

`KernelExpansion(kernel, X, c, L=None)` 的 `kernel`、`X`、`L`、`c` 可直接读取。指定 $n$ 个 kernel columns 和同序的原始尺度 coefficients 即定义有限和。只要求本次所需的 pairings 有定义且可算。Riesz representer 的适用条件见[数学第 10 节](MATHEMATICAL_SPEC.md#m10)。输入非空。允许相同的 points。无需 target values、解 Gram 系统、证明线性无关或持有 solver。无需针对未请求的自配对预检公式。

- Interpolation 省略 `L`，`X` 为 centers，`c` 为形状 `(n,)` 的有限实向量。第 $j$ 列对应 kernel translate $K(x_j,\cdot)$。
- Collocation 的 `L` 为 Operator 或其序列。多组时按[分组约定](#d)传入同序的 `X`、`c` 和 `L`，每组 coefficients 与 points 逐行对应。不得用排序、截短、展平或隐式广播修补错位。
- `expansion.eval(Z)` 返回 $s(Z)$，`expansion.evaluate(Z, M)` 返回 $Ms(Z)$。Evaluation points 在第一侧，展开所用的 points 在第二侧。Interpolation 得到的 expansion 也可执行具备公式的 operator evaluation。单组 $q$ 行返回 `(q,)`。重复行保序，空点值请求返回 `(0,)` 且不请求 pairing。
- 非空请求覆盖全部展开列，$c_j=0$ 不免除对应列所需的公式。这与 [b](#simplify) 中同一 operator 内的零项不同。缺失某次请求的能力不影响其他可用请求。
- 独立构造或从 solver 取得后，原 points、coefficients、逐行 operator 参数以及公开 attributes 返回的数组均不能成为改写数值表示的途径。可拒绝写入，也可提供独立副本。外部定义的数学一致性仍由提供者负责。
- `get_kernel_expansion()` 从 retained model 按需返回独立 solution，默认拟合及 compact reload 后均可用。即使 solver 被释放或调用者复用工作数组，已有 solution 仍按原定义求值。独立 expansion 可用原生 pickle，依赖的自定义对象须可序列化。重载后保持顺序、coefficients 和求值语义。

Newton basis 和 Newton expansion 仅用于递推及核验，不公开独立建基、转换或 `get_newton_expansion()` 接口。

<a id="d"></a>

## d. 输入、分组和尺度

### 同一个固定问题

| Solver | `fit` 签名（省略 self） | Candidates |
|---|---|---|
| `GreKInterpolator` | `fit(X, y, *, preselected_indices=None, step_observer=None)` | `TrainingData(X,y)`，按输入行编号，从 `X.shape` 取得数量与维度 |
| `GreKCollocator` | `fit(X, L, y, *, names=None, preselected_indices=None, step_observer=None)` | `CollocationData`，按 group order 和组内行序拼接 |

每组 `X` 为 `(n,d)`，对应 `y` 为 `(n,)`，每行一个 scalar target value，均按[入口约束](#blocks)检查。至少一组，各组行数可以不同，空间维度相同。只看 `L` 区分 single group（一个 Operator）和 multiple groups（Operator 序列），不靠 `X` 是否为 Python list 判断。多组时 `X`、`L`、`y` 各自是组数相同且语义对应的序列。可选 `names` 省略时用 group index，提供时每组一个名称，去除首尾空白后非空且唯一。

每个 `Group` 只存 `X`、`L`。`CollocationData` 维护 `groups`、`targets`、`offsets`、`names`。`offsets[0]=0`，`offsets[k+1]-offsets[k]` 等于第 $k$ 组长度。相同区间同时索引拼接后的 targets 和 global indices。调用者保证组间及组内的语义对齐。相同 point 可对应多个不同的 functionals，位置不合并。

不提供独立查重、去重或清洗映射。调用者负责不重复等数学前提。输入保留实际行序和 indices，不为判定重复、相容或验秩组装完整矩阵。完整 candidate Gram matrix 奇异不排除可构造的 prefix。

### 送入 Greedy 的数据

记总行数为 $N$，$G_{ij}=\lambda_i^{(1)}\lambda_j^{(2)}K$。Interpolation 中 $\lambda_i=\delta_{x_i}$。只给 kernel 和相应的 points、operators 就能计算矩阵、diagonal 和列。Greedy 的三个数值输入为 `targets`、`diagonal` 和按需取长度 $N$ 的 `column(j)`。固定相同的 candidate 顺序。列函数只在需要相应列时调用。

| 模式 | `targets` | `diagonal` | `column(j)` 的第 $i$ 行 |
|---|---|---|---|
| Interpolation 或未启用 normalization 的 Collocation | $y$ | $G_{ii}$ | $G_{ij}$ |
| `normalize_conditions=True` | $y_i/s_i$ | 精确的 1 | $G_{ij}/(s_i s_j)$ |

仅 Collocation 有 `normalize_conditions`，默认 `False`。开启时由 Collocation 计算固定的 $s_i=\sqrt{G_{ii}}$，必须有限且严格为正。非法时拒绝此次 normalization，不丢行或自动切回原始模式。关闭时合法零 functional 仍保留行号，但不能扩展空间。`_divide_by_scales` 归 Collocation，负责 targets 和交付 coefficients 的除法。所需非零值除后变零或换算结果非有限，明确报告数值范围错误。允许可表示的非零 subnormal。

Condition normalization 作用于整条等式，见[数学第 11 节](MATHEMATICAL_SPEC.md#m11)。开启后，固定 prefix 的函数、absolute residual 和 power 在等式两侧同步非零 scaling 下保持数学不变性。按带符号的 `coefficient` 选模时，改变 condition 的符号可能改变 retained iteration。不作 group balancing。Greedy 只递推一份求解尺度的 state，preselection、selection、stopping、逐步 metrics 和默认 model selection 均按该问题进行。`normalize_selection_only` 不再提供。无逐步 `raw_*` 和 `normalized_*` 副本。核验某一模型可按需换算。

<a id="e"></a>

## e. Greedy construction

### 两个入口与一个 state

`fit_greedy_model` 只供 solver 内部调用。它从 [d](#d) 中的输入建立 `GreedyState`，完成 preselection 和第 0 步判断，调用同一份 greedy loop，之后执行 model selection、back substitution 和必要的 prefix 恢复。`GreedyFitResult` 交付 selection order 的 indices、求解尺度 coefficients、History、stopping reason、保留步、必要的 initial quality 和可选 retained state。无需 scales、原始尺度 targets、solver 类型或 normalization 开关。

```python
def run_greedy_process(
    *, state, column, selection_rule, max_steps,
    power_tol=1e-14, residual_tol=0.0, residual_max_tol=0.0,
    power_max_tol=0.0, stopping_mode="all", step_observer=None,
): ...
```

独立调用者准备 state（含所需的 preselection），负责外层 model selection 和 back substitution。Candidate 数量取自 `state.residual`。`max_steps` 限制本次追加步数。原位更新调用方持有的 state，返回 `GreedyProcessResult(state, history, stop_reason)`。每次调用 History 从 1 编号，`n_selected` 含进入本段时已有的规模。正常返回允许本段零次成功扩展。

设第 $t$ 步成功后累计选中 $n=m+t$ 项，$m$ 为 preselection 数量。$J$ 为实际加入顺序。以下 $G,y$ 和 functionals 均指求解尺度。状态的数学关系为

$$
B_{ik}=\lambda_i(N_k),\quad L=B[J,:n],\quad
LL^\top=G_{J,J},\quad La=y_J,\quad
r=y-Ba,\quad q_i=G_{ii}-\sum_{k=1}^n B_{ik}^2 .
$$

$B$ 为所有 candidates 的 Newton basis values，计算时只使用有效列。`selected_mask` 恰好标记 $J$，保留其独立排列顺序。空集时 $r=y$、$q_i=G_{ii}$。浮点下 $L$ 的实际 diagonal 与构造时的 normalization factors 分别保留其含义。

### Preselection

`preselected_indices` 省略、为 `None` 或空序列时从空集开始。否则按提供的有序整数序列处理，支持一维 integer array，拒绝 `set`、`frozenset`、布尔值、非整数和越界索引。两侧均采用原始 global indices。调用者保证无重复，GreKIC 不检查重复性，不自动去重或按 power 重排。

总 budget $M$ 含 $m$，允许 $M>N$。$m>M$ 报 `ValueError`。依次对每个指定 index 做[下述计算](#step)，要求初始 diagonal、当时的 squared power、实际 Newton diagonal 有限且严格为正。正性分别检查 $G_{jj}$ 和 $q_j$，比值只用于预警。若计算所得 $q_j/G_{jj}\le\varepsilon_{\rm mach}$，包括商舍入为零时，发出 warning 并继续构造，每次 initialization 最多汇总一次。此阶段不使用 `power_tol`。任一项无法完成使整个 initialization 失败，不能选取内部子集。数值失败本身不足以证明 linear dependence。

完整 initial model 对应 $t=0$。Preselection 内部不做 accuracy stopping、model selection、逐步 Diagnostics，不写 History，不逐项调用 observer。非空时只计算已启用的 stopping 和 model selection 所需的初始 metrics，包括 custom rules。空集起步默认省略。不另设 initial diagnostics 选项。

<a id="step"></a>

### 单步计算与失败

两种扩展共享同一计算。Preselection 按输入顺序取 $j$。普通扩展从 [SelectionRule](#f) 取得 $j$，先比较 selected power 与 `power_tol`，只有通过才取列。复用已算出的 $p=P_I(j)$ 作为 normalization factor。按 incremental Gram–Schmidt 递推，设 $g$ 为相应 kernel column，$B$ 取更新前的有效列。

$$
 b=(g-BB_{j,:}^{\top})/p,\qquad
 a_{\mathrm{new}}=r_j/p,\qquad
 r\gets r-a_{\mathrm{new}} b,\qquad q\gets\max(q-b^2,0).
$$

1. 预分配 F-order 的 basis values。优先在下一列 `B[:, n]` 中依次写入 projection、subtraction 和 normalization 的结果。空前缀先复制 $g$。已有列及上游 $g$ 保持不变。
2. 先检查整列有限性，再用实际 $b_j$ 判断本次能否接受。普通扩展的数值停止见 [f](#stops)。不得以 $p$ 覆盖实际 $b_j$。
3. 成功时写入带符号的 Newton coefficient 和 index，原位更新 $r,q$。Overflow 或 invalid operation 使计算失败。仅此次 Newton coefficient 除法允许非零分子因 underflow 得到零。非有限更新不能由 clipping 掩盖。
4. 新增 selected index 的 squared power 精确置零。只按 index 处理，不连带同坐标的其他行。保留未选位置的微小正值及所有行的实际 residual。重建时只对相应 prefix 的已选行置零。
5. 更新成功才增加 `n_selected`，记录成功步。异常时工作数组可能已部分改写，不承诺回滚或从该 state 续算。已有有效 basis columns 保持不变。Solver 的发布与重试另按 [g](#g)。

### 固定问题与下游续算

分段续算须保持同一问题、candidate 顺序、尺度、rule 及其必要状态。无提前停止且执行相同步数时，与连续运行按累计规模比较 selection、basis、coefficients、residual 和 power。重新用 indices 做 preselection 依给定顺序重新计算。重排同一独立集合保持精确算术下最终空间与函数，可能改变 Newton basis 和中间 prefixes。

NGKC 更换 operator 或 targets 后用新问题建立 initial model，即使 points 相同也不能沿用旧递推。可复用仍有效的 kernel blocks。固定 linearization 内，下游可在首次 selection 前准备 workspace，并由 [observer](#h) 与自定义规则共享。新增 $j$ 后，用更新前的 $n$ 列 `state.basis_values[j, :n]`、record 的 normalization factor 与 Newton coefficient、下游的同尺度 column 递推 $N_k(x_i)$ 和 approximation。下游以 nonlinear residual 选 index，GreKIC 仍用当前 linear problem 的 signed residual 计算 coefficient。只继承 points 时可直接用 `fit` 的 preselection。

<a id="f"></a>

## f. Selection、stopping 与 model selection

### SelectionRule

`SelectionRule` 与 `ModelSelectionRule` 分别定义两类策略。SelectionRule 提供 `rule_name`、`select(abs_residual, power, selected_mask)` 和 `to_dict()`。`BetaGreedyPointSelectionRule` 作为 SelectionRule 的内置实现，保留原有构造方式。

#### 评分尺度与定义域

在第 $t$ 步完成后选择下一项。记 $U$ 为当前未选索引集，$A_i$、$P_i$ 分别为传给 SelectionRule 的 absolute residual 和 power。二者取[求解尺度](#d)的 $|r_i|,\sqrt{q_i}$。

内置 `BetaGreedyPointSelectionRule` 接受非负实数 $\beta$，包括 $+\infty$。默认最大化下列评分。

| 参数 | $\eta_i$ | 比较范围 |
| --- | --- | --- |
| $\beta=0$，P-greedy | $P_i$ | $U$ |
| $0<\beta<1$ | $A_i^\beta P_i^{1-\beta}$ | $U$ |
| $\beta=1$，$f$-greedy | $A_i$ | $U$ |
| $1<\beta<\infty$ | $P_i(A_i/P_i)^\beta$ | $i\in U,\ P_i>0$ |
| $\beta=\infty$，$f/P$-greedy | $A_i/P_i$ | $i\in U,\ P_i>0$ |

$\beta=1/2$ 对应 `f_times_p_greedy`，报告 $\sqrt{A_iP_i}$。不能仅因与乘积的排序一致就改变报告的分数。端点直接按表定义，避免 $0^0$。

在相容的 conditions 下若 $A_i\le C P_i$，有限 $\beta>1$ 的评分满足 $0\le\eta_i\le C^\beta P_i$，因而可沿此范围在原点连续延拓为零。$A_i/P_i$ 的极限则可能依赖路径。**两种含除法的规则均只比较实际 power 为正的未选项**，即使合法项全是零分也不补入其他候选。$0\le\beta\le1$ 没有这一额外限制。

#### 下限、并列与评分记录

- **评分下限。** `residual_floor` 与 `power_floor` 默认关闭。显式给定时前者须有限非负，后者须有限且严格为正。P-greedy 和 $f$-greedy 用实际值排序，只在报告分数及其对数时应用对应下限。混合规则和 $f/P$ 用下限调整后的因子比较并报告。下限不改变实际 $P_i$ 的定义域、求解量或停止条件。
- **并列。** 在定义域中按实际用于排序的浮点量确定最高分集合。若其中有实际 $P_i>0$ 的候选，取这些候选中原索引最小者，否则取全部并列者中原索引最小者。正 power 之间不按大小二次排序。$f$-greedy 的唯一最高分即使对应零 power，也先选中，再按[普通扩展的数值检查](#e)处理。`power_tol` 不参与预筛。
- **数值比较。** 对含幂或比值的评分保留由因子直接得到的对数信息。例如有限 $\beta>1$ 的正分可用 $\log P_i+\beta\log(A_i/P_i)$，比值接近 1 时可通过 $\log(1+(A_i-P_i)/P_i)$ 计算。当 $\beta>2$ 且比值接近 1 时，普通分复用上述稳定表达得到的对数分，减小比值舍入后再求高次幂的影响。显式下限生效时用相应调整后的因子。内置规则不做近似并列判定或高精度重排。
- **零分与下溢。** 按上述报告规则计入显式下限后，数学零分记 `score=0`、`log_score=-inf`。正分下溢时仍保留可计算的有限对数分。普通分溢出或下溢不应反向改变已由对数确定的排序。超出可支持范围的胜出对数分不能冒充数学零分。摘要按严格 JSON 导出约定处理非有限数。

#### 用户规则与实际调用

`select(abs_residual, power, selected_mask)` 可独立使用。内置入口要求等长的一维有限非负实向量和布尔掩码。全部已选或含除法规则无合法分母时独立调用报 `ValueError`。拟合循环对这两种路径终点的处理见本节的失败与停止表。

两个 solver 都接受提供 `rule_name`、`select`、`to_dict` 的规则，包括未继承基类的对象。用户可自定比较与并列规则。只在实际执行的确为内置实现时才可共享其优化逻辑。子类覆写及独立对象按传入的公开逻辑执行。比较独立调用与拟合时须对齐候选输入和规则状态。

Selection result（`PointSelectionResult`）必须提供 `candidate_index`、`abs_residual`、`power` 和 `rule_name`。`score`、`log_score` 及 `beta` 可以缺省。路径按实际索引从更新前状态取得评分尺度的 `selected_abs_residual` 和 `selected_power`，另记录规则给出的名称、score 和 log score。规则自报的值或它对临时数组的修改不得改写历史和求解状态。

### Diagnostics 与 accuracy stopping

使用有明确预算的 `for` loop，提前停止采用 `break`。首次 selection 前准备 `abs_residual` 和 `power`。每个需要的 state 各计算一次，更新后的两项同时供本步 Diagnostics 与下一步 Selection 使用。主循环显式列出三项计算。`rms()` 封装稳定的 RMS 计算，避免直接对大数平方导致虚假 overflow。选取 index 和 Diagnostics 的极值各自计算。

```python
# Diagnostics
residual_max = max(abs_residual)
residual_rmse = rms(abs_residual)
power_max = max(power)
```

非空预选在完整初始化后、首次选点前检查一次。空集启动从第一次成功扩展后才检查。之后每次成功扩展都先完成更新并记录，再检查精度。只使用当前前缀在**全部 $N$ 条候选**上的递推量，采用求解尺度。

| 参数 | 比较量 | 历史或初始质量字段 |
| --- | --- | --- |
| `residual_tol` | $\lVert r\rVert_2/\sqrt N$ | `residual_rmse` |
| `residual_max_tol` | $\lVert r\rVert_\infty$ | `residual_max` |
| `power_max_tol` | $\max_i\sqrt{q_i}$ | `power_max` |

`stopping_mode` 只接受 `"all"` 或 `"any"`。三个阈值须有限非负，默认均为 0。正值启用，比较量小于或等于相应阈值时达标。令 $\mathcal A$ 为启用的判据集合，$\mathcal D_t$ 为其中在当前步达标的判据。

- `stopping_mode="any"` 在 $\mathcal D_t\ne\varnothing$ 时停止。
- `stopping_mode="all"` 为默认值，要求 $\mathcal A\ne\varnothing$ 且 $\mathcal D_t=\mathcal A$。不能把不同前缀曾经达到的条件累积起来。
- 全部关闭时两种模式都不触发。只启用一项时两者等价。`power_tol` 检查单个候选，独立于本表。

若同一步也用尽预算或选完候选，先按本次已触发的精度判据记录原因。仅启用 `residual_tol` 时沿用 `residual_too_small`，其他精度停止使用 `accuracy_reached`。浮点消减可能使递推所得的 residual 低估实际 residual。按步核验只读、默认关闭，不重写停止原因或补跑路径。

### 模型选择

设路径正常结束于第 $T$ 步。模型选择只在完整、非空的路径前缀中进行。候选步号为

$$
\mathcal T=
\begin{cases}
\{0,\ldots,T\},&m>0,\\
\{1,\ldots,T\},&m=0,\ T>0,\\
\varnothing,&m=0,\ T=0.
\end{cases}
$$

非空预选时，第 0 步只加入选模候选序列，`iteration=0`、`n_selected=m`。它提供规则所需的 initial metrics，单步选点和 Newton 更新专属字段为 `None`。其后按时间顺序列出每次成功扩展。`GreedyHistory` 仍只有 $T$ 条。候选序列为空时按[发布与重试](#g)处理。

#### 内置规则

| 规则 | 保留步 $t_\ast$ |
| --- | --- |
| `keep_last` | $T$ |
| `best_score` | 对指定字段 $h_t$ 取 $\min\operatorname*{arg\,min}_{t\in\mathcal T} h_t$ |
| `keep_best_rmse` | 最小化 `residual_rmse`，并列取最早步 |
| `keep_best_rmax` | 最小化 `residual_max`，并列取最早步。两个求解器均默认采用 |

**内置规则在单步 selection 取最大值，在跨步 model selection 比较指标时取最小值。** `best_score`（`BestScoreModelSelectionRule`）只比较指定字段的实际记录值，不改变优化方向，不加并列容差，也不自动切换score 和 log score。选点评分来自生成本步前缀的那次更新之前，训练质量则来自更新之后。尺度由[尺度约定](#d)确定。

- 自定义选点结果中的 `score` 和 `log_score` 若非 `None`，须在写入历史前确认是 Python 或 NumPy 的整数或实浮点标量。布尔值、字符串及复数不能先转换为浮点数再进入选模。
- `best_score` 的每个候选都须具备该字段及有效实数值。缺失、`None`、`NaN`、正无穷均无效。唯一允许的非有限值是 `selection_log_score` 表示数学零分的 $-\infty$，它小于所有有限值，多次出现取首次。此时 `score_value` 保持浮点 `-inf`，不从 score 反推 log score。
- 非空预选时，指定 `selection_score`、`selection_log_score` 等第 0 步缺少的单步字段，拟合报 `ValueError`，指明缺失字段与原因。即使预算已满或初始精度达标也须检查，不跳过第 0 步或补造零分。
- 选模不要求所选前缀同时满足停止阈值。`stop_reason_` 解释路径终点，`retained_quality_` 描述实际保留的模型，两者分别核验。

#### 自定义选模

用户规则的 `select(records)` 收到完整的候选模型序列，自行处理缺值。`ModelSelectionResult` 给出的 `retained_iteration` 必须属于 $\mathcal T$，`retained_n_centers` 必须等于 $m+t_\ast$。越界、规模不符或用户规则执行异常均使拟合失败。修改传入的临时记录不能改变原路径或历史。

固定问题、初始状态、选点规则及其状态、预算和停止配置，仅更换有效选模规则时，选点路径、终点、停止原因和完整历史必须保持一致。交付只用保留前缀回代，见[保留模型](#delivery)。

<a id="stops"></a>

### 正常停止与失败

| 情形 | 行为 |
|---|---|
| 已触发 accuracy stopping | 采用上文的原因。触发时的成功步已记录 |
| 用尽预算 | 沿用 `max_centers` 这一 stopping reason，预算和 candidates 同时耗尽按预算处理。Collocation 的 constructor 参数另称 `max_functionals` |
| 还有预算但 candidates 耗尽 | `all_candidates_selected` |
| 仍有未选项，内置含除法规则无合法分母 | `no_eligible_candidate`。独立 `select` 仍报错 |
| 普通扩展选中项的 power 不超过 `power_tol` | `power_too_small`，不取列 |
| 普通扩展有限新列满足 $b_j\le0$ | `nonpositive_newton_diagonal`，同时发出 warning |
| 非法返回值、选中已选项、未处理的规则异常、非有限新列或无效更新 | 计算失败，保留原因，不把失败计为正常停止 |

两种选后保护均不改选候选、不新增 record。数值停止只表明当前选择未通过检查。计算异常即使发生在已有成功步之后也不能自动退回旧 prefix 发布。

<a id="g"></a>

## g. Solver 与交付

### Constructor 与配置

两个 solver 的前三个参数必填，可按位置或名称传入，其余为 keyword-only。输入见 [d](#d)。

| 参数 | 默认值与约束 |
|---|---|
| `kernel` | 两侧均直接接收 kernel instance。只要求本次求解所用的能力，后续请求的额外公式按需检查 |
| `selection_rule` | 使用传入的 rule object。不得根据配置描述重新构造内置规则替代用户实例 |
| `max_centers` 或 `max_functionals` | Interpolation 用前者，Collocation 用后者。正整数，含全部 preselection |
| `model_selection_rule` | 默认 `keep_best_rmax` 对应的 rule object |
| `power_tol` | 有限非负，默认 `1e-14`，只约束普通扩展 |
| `residual_tol`、`residual_max_tol`、`power_max_tol`、`stopping_mode` | 各自默认 `0.0`、`0.0`、`0.0`、`"all"`，语义见 [f](#f) |
| `normalize_conditions` | 仅 Collocation，默认 `False` |
| `retain_fit_state`、`verbose`、`report_every` | 两个开关默认 `False`，报告间隔为正整数，默认 `10` |

构造时检查配置。开始拟合时确认实际生效的可变配置。`fit_config_` 记录 kernel、两类规则、预算、各项 tolerances 和有效默认值。使用独立 dictionary 和原始数值类型，不提前为 JSON 转换。后续修改配置不得改变这份 snapshot 或交付模型。

### 发布与重试

未拟合实例不能读取已拟合结果、预测、求值或保存已拟合模型。每个实例至多成功拟合一次，包括重载实例。成功后再次 `fit` 立即报 `RuntimeError`，保持全部结果和已有 prediction 记录。

成功必须满足 $0\le T\le\min(M-m,N-m)$ 且 $m+T>0$。先判定 [e](#e) 和 [f](#stops) 的失败，再处理正常停止。

| 路径 | Solver 行为 |
|---|---|
| $m=T=0$ | `ValueError` 说明首次扩展未成功的原因。不调用 model selection，不发布空 History 或零模型 |
| $m>0,\ T=0$ | 配置有效时，交付完整第 0 步，History 存在且长度为零 |
| $T>0$ | 按规则选择非空 prefix。包含全部 $m$ 项，且 $0\le t_\ast\le T$ |

`fit` 在模型、完整 History、有效配置、数据概况和必要输出均已准备成功后统一发布并返回自身。`fit_time_sec` 覆盖完整拟合。失败（包括结束输出错误）后仍未拟合，允许修正后重试。不交付部分结果或独立 failure state。保留异常原因、stage、运算、已成功构造的数量以及当时可确定的 iteration 和 index。研究可复现的非空成功 prefix 可缩短总预算，用 `keep_last` 和 `retain_fit_state=True` 重跑。

<a id="delivery"></a>

### Retained model 与系数尺度

取 $n=m+t_\ast$，按加入顺序选取 $J=(i_1,\ldots,i_n)$。`GreedyState.kernel_coefficients()` 按指定 prefix 长度，用 $B$ 的前 $n$ 个有效列和 $J$ 对应的行构成实际 triangular block $L$，解

$$
L^\top \widehat c=a_{1:n},\qquad
c_k=\widehat c_k/d_k,\qquad
d_k=\begin{cases}s_{i_k}&\text{condition normalization},\\1&\text{otherwise}.\end{cases}
$$

常规拟合在选模后只做一次 back substitution，沿用既有浮点运算顺序。只取所需 block，无需恢复整个旧 state。不截取 terminal model 的 kernel coefficients。`GreedyState` 只了解求解尺度，实际的尺度还原由 Collocation 完成一次。$\widehat c$ 仅作中间量。交付的 $c$ 为有限 `float64`。Back substitution 或尺度还原中发现非有限 coefficient 或非零分子除后变零，拟合失败并指出具体运算。允许可表示的非零 subnormal。更早的内积已经 underflow 为零时，后续检查可能无法与真零区分。

| Attributes | 保证 |
|---|---|
| `is_fitted_`、`kernel` | 成功拟合状态、交付模型使用的 kernel |
| `selected_indices_` | 长度 $n$，按 selection order 的原始 global indices，含 preselection |
| `selected_centers_` 或 `selected_points_` | 分别属于 Interpolation 和 Collocation。`(n,d)`，与 indices 逐行对齐。不同 functionals 对应相同坐标时重复出现 |
| `selected_kernel_coefficients_` | 原始尺度 $c$，`(n,)`，与 indices 同序 |
| `n_selected_` | $n$，计数不复制整列数据 |
| `n_selected_terminal_`、`retained_iteration_`、`stop_reason_` | $m+T$、$t_\ast$、路径停止的原因 |
| `retained_quality_`、`fit_time_sec`、`fit_config_` | [h](#h) 的已有 metrics、完整拟合耗时、有效配置 |

以上信息与 `get_kernel_expansion()` 均不要求 `retain_fit_state=True`。不额外公开 `selected_functionals_`、condition scales 或一份求解尺度 coefficients。

Collocation 在拟合交付时按各组原 global index 区间用 boolean mask 一次性提取选中的 points、operator 行和原始尺度 coefficients。组间按输入 group order，组内保持 selection order。`Group` 只持有 `X,L`，coefficients 与组对齐另存。全局 selected attributes 仍按 selection order。`selected_points_` 可按需构造。

例如原 groups 的 global indices 分别为 `[0,1,2]` 和 `[3,4]`，选择 `[4,1,3]`，原始尺度 coefficients 为 `[a,b,c]`。第一组取 local index `[1]` 配 `[b]`，第二组取 `[1,0]` 配 `[a,c]`。展开使用这两组。重载后仍须能读出原有的 `[4,1,3]`、同序 points 与 `[a,b,c]`。

<a id="query"></a>

### Prediction 与 operator evaluation

`predict(X)` 在 `(q,d)` 的新 points 上返回 `(q,)`。检查有限性、实值与空间维度，错误报 `ValueError`。保留重复行与顺序，空点值请求返回 `(0,)`。数学结果与 `get_kernel_expansion().eval(X)` 一致。拟合和常规 prediction 无需创建 expansion object。

- `GreKInterpolator` 使用拟合时的 kernel、selected centers $S$ 和原始 coefficients，直接调用 `kernel.eval_prod(X,S,c)`。自定义覆写须生效。Kernel 负责 chunking 与 memory management。
- `GreKCollocator` 直接用已分组的数据进行 block evaluation，不逐次按 selection positions 重取 coefficients。`evaluate(M,Z)` 在第一侧施加给定的 Operator，第二侧保持交付的 selected functionals。新 points 对应的 operator 数据由外部提供。返回每行的 functional value。
- 用 [KernelExpansion](#c) 独立计算时调用 `evaluate(Z,M)`。Interpolation 的额外 operator evaluation 由此进入。公式、shape 和异常按 [b](#b) 判定。一次求值失败不破坏已有结果。

<a id="h"></a>

## h. History、verification 和保存

### 记录与回调

`solver.history_` 为完整 `GreedyHistory`。`len(history)==T`。每个成功的 greedy step 对应一条 `GreedyStepRecord`，第 $t$ 步对应 `history.records[t-1]`。`get_field_values(name)` 按相同顺序读取字段，`records_to_dicts()` 导出独立记录。拟合后 History 只读。不得因保留较早模型而截断。

| 时点 | 字段 | 语义 |
|---|---|---|
| 更新前 | `selected_candidate_index`、`selection_rule_name`、`selected_abs_residual`、`selected_power`、`selection_score`、`selection_log_score` | 实际选择的 global index，求解尺度的 absolute residual 和 power，rule 给出的 scores。缺省保留 `None` |
| 构造 | `normalizer`、`coefficient` | 构造使用的 normalization factor 与带符号的 Newton coefficient |
| 更新后 | `iteration`、`n_selected`、`residual_rmse`、`residual_max`、`power_max` | $t$、$m+t$ 和全部 $N$ 行上的三项 Diagnostics |

先写 History，再对每个成功步调用一次 `step_observer(record)`，包括最终触发停止的那一步。第 0 步、未接受的选择和更新失败均无 callback。Observer 可读取更新后的 state，例如外部持有的 `state.basis_values[j, :n]` 仍是新增前的 $n$ 列。`verbose` 与 callback 可同时启用。Solver 负责输出，`report_every` 只影响打印频率。Callback 的生命周期为本次调用，不保存到 solver、配置或存档。

`retained_quality_` 返回 dictionary。持有 History 且 $t_\ast>0$ 时取该步的三项 Diagnostics。仅 $t_\ast=0$ 时保留已得到的 initial quality，不补算。$T>0$ 时 terminal quality 取最后一条 record，$T=0$ 时复用 `retained_quality_`。不单独公开 `terminal_quality_`。不为导出而重复持有这些 metrics。Compact reload 按[保存内容](#save)取已提取的结果。

### Summary

`result_summary()` 按需组织下列九个顶层字段。计算结果能从 solver 或 History 直接取得。导出不重选、不补算、不改变模型。

| 字段 | 来源 |
|---|---|
| `solver_type`、`data`、`config` | 类型、数据概况和 `fit_config_` 的有效设置 |
| `fit_time_sec`、`stop_reason` | 完整拟合耗时及实际终点的停止原因 |
| `initial_model` | 仅 `n_selected=m` |
| `terminal_model` | `n_selected` 为 $m+T$，`quality` 取 terminal quality |
| `retained_model` | `iteration` 为 $t_\ast$，`n_selected` 为 $m+t_\ast$，`selected_indices` 和原始尺度的 `kernel_coefficients` 按 selection order 对齐，`quality` 取 retained quality |
| `history` | 全部 $T$ 条 records，$T=0$ 时为 empty list |

Coefficient statistics 由调用者按需计算。`stop_reason` 只解释路径终点的停止原因，三个 model 均不另设 `meets_tolerance`。模型选择使用原始数值，不能以导出后字符串的排序或可编码性判断模型是否合格。

**严格 JSON。** 持有所需记录时，`result_summary()` 返回能通过 `json.dumps(summary, allow_nan=False)` 的独立摘要。配置、数据概况、模型和完整历史统一递归转换。

- 保留可直接表示的数值。缺值 `None` 导出为 `null`，NaN、正负无穷分别用 `"nan"`、`"inf"`、`"-inf"`。超出当前解释器十进制整数编码限制的整数按符号用 `"int_overflow"`、`"-int_overflow"`。
- NumPy 数组及标量按对应的列表或标量处理。Mapping 保留各项，键转为文本时不得覆盖同名项。列表、元组和集合按元素导出为列表，集合不承诺顺序。
- 无法直接表示的值优先保留文本，文本也无法取得时用类型标记。只替代受影响的值或分支，保留其余字段及完整历史。不能无损转成 Python 浮点数的有限长浮点值按此处理。

转换仅用于摘要。模型、历史、实际配置快照及预测记录保持不变。获取原始记录的要求和缺少记录时的行为分别按[发布条件](#g)和下文保存约定执行。

`predict_summary()` 只记录最近一次成功 `predict` 的 `n_points`、`n_selected` 和 `predict_time_sec`。计时为输入检查及求值的 wall time，也可通过 `solver.predict_time_sec` 读取。首次成功 prediction 前请求摘要报 `RuntimeError`。失败的请求、`evaluate` 和 verification 不覆盖记录。不累积 prediction history 或保留 prediction values。

<a id="state"></a>

### Retained state

默认 `retain_fit_state=False`。用完即可释放 initial residual 与 initial squared power，无需另留完整输入。若选择保留，`training_data_` 或 `collocation_data_` 提供原输入 snapshot，`retained_state_` 为 GreedyState。Interpolation 的 initial residual 可与只读的 $y$ 共享存储。In-place update 使用独立工作区。较早的 retained prefix 只有在需要 retained state 时才恢复其 residual 与 squared power。

| 位置 | 内容 |
|---|---|
| 空近似 | `state.initial_residual`、`state.initial_power_candidates_sq` 给出求解尺度的 targets 和 diagonal |
| `state.at_iteration(0)` | 完整 preselection 后的 state。仅在 $m=0$ 时与上一行相同 |
| `state.at_iteration(t)` | 第 $t$ 步，只读 prefix 包含前 $m+t$ 列及对应 indices、Newton coefficients、residual 与 squared power |
| `state.slice_prefix(n_selected)` | 按累计列数截取。回看第 $t$ 步使用 $n_{\rm selected}=m+t$ |

合法步号为整数 $0\le t\le t_\ast$。布尔值、非整数或越界报 `ValueError` 并指出范围。缺少 state 报 `RuntimeError`。重建只能恢复该 prefix 的数学状态，舍入可能不同。即使 History 更长，已释放的 basis columns 也不能通过 scalar records 恢复。可复现时用 `keep_last` 和 `retain_fit_state=True` 重跑。

<a id="verify"></a>

### 显式核验

`grekic.analysis.verify_iteration(solver, t)` 与 [state 访问](#state) 共用范围和前提，只用本次拟合输入。按原 global order 对所有行执行对应的 functional，包括已选行。一次核验独立返回报告，不缓存，不改写 History、停止原因、选模结果、预测记录或模型。`fit` 不自动调用。

1. 递推参照取已有 record。第 0 步仅可引用仍持有的 initial quality，无法取得的字段不比较，不以重建结果或零补造。
2. Newton expansion 使用该 prefix 的 basis values、实际 normalization factors 和 Newton coefficients。
3. Kernel expansion 使用交付的原始尺度 coefficients。更早的非空 prefix 单独回代并还原尺度，不能截取最终系数。空集启动的第 0 步两种求值均为零。

若前缀 back substitution 或尺度还原检出非零分子除后变零，报 `FloatingPointError`，指出步号和运算，本次不返回报告。当前模型仍可用。Retained coefficients 可表示不保证其他 prefix 也可表示。

以 $z_i^{\rm N},z_i^{\rm K}$ 表示两种实际求值。原始尺度下报告带符号的 `newton_residual`、`representer_residual`，分别为 $y-z^{\rm N}$、$y-z^{\rm K}$。Discrepancy 直接算 $z^{\rm N}-z^{\rm K}$，不由两组 residual 相减。每个尺度按全体 $N$ 行聚合，`raw` 表示原始值，开启 normalization 时 `normalized` 对重算值逐行除以 $s_i$ 再聚合。`recorded` 仅与同一求解尺度、同一字段的结果对照，不从聚合量换算另一尺度。

报告包含 `iteration`、`n_selected`、已有的 `recorded` 与重算的 `newton`、`representer` residual metrics，以及 discrepancy 的 `discrepancy_rmse`、`discrepancy_max` 和最大绝对值的 global index `discrepancy_argmax`。不核验 power。浮点下 selected power 与实际 Newton diagonal 可不同，两种 expansion 也可能显著偏离。报告供判断实际影响，不能由一致性单独推出公式正确。

<a id="condition"></a>

### Condition number

`grekic.utils.estimate_cond(A)` 以调用方给出的实对称正定矩阵为输入。由调用者选择矩阵、顺序与尺度。函数不依赖 solver，不组装 Gram matrix，不执行 condition normalization。对该前提下的浮点输入沿用 $(A+A^\top)/2$ 的对称化和 eigenvalue 判据。计算得到的最小 eigenvalue 严格为正时返回最大与最小 eigenvalue 之比。否则发出 numerical warning 并返回 `np.nan`。这只能说明在该精度下估计不可靠，不证明原数学问题奇异。

不提供一般非对称或不定矩阵的 SVD 估计。两个 solver 都不逐步计算 condition number。无 `store_cond`、`condition_number_provider`、`solver.estimate_cond()` 或逐步 condition number 字段。该量不参与内置 selection、停止和选模。

<a id="save"></a>

### Persistence

成功拟合后可 `save(path, mode="compact")`，省略 mode 和原生 pickle 均使用 compact save。`mode="full"` 只影响本次保存。用对应 solver class 的 `load(path)` 从可信文件恢复独立实例。自定义对象须可序列化。重载后仍遵守一次成功拟合的限制。

| 重载后的数据与能力 | compact | full |
|---|---|---|
| Retained model 与 selection order，`predict`、受支持的 evaluation、`get_kernel_expansion()` | 有 | 有 |
| `is_fitted_`、`fit_time_sec`、`stop_reason_`、`n_selected_terminal_`、`retained_iteration_`、`retained_quality_`、`fit_config_` | 保存时提取已有值，不补算 | 有，quality 可按上文取得 |
| 完整 History、fit diagnostics、`result_summary()` | 无 | 有 |
| 上次成功 prediction 的记录 | 无，可重新预测 | 保留已有记录 |
| 完整输入、retained state、按步核验 | 无 | 仅原实例仍持有时可用 |

缺失不等于空。Compact reload 后可以再次 compact save。请求缺失的 History、拟合摘要或 full save 报 `RuntimeError`。未持有完整输入与 retained state 时访问相应数据、state 或按步核验，报 `RuntimeError` 并区分拟合时已释放和 compact save 省略。不能通过事后改开关补回。

Full save 前发出运行时警告。双精度 basis values 就约占 $8N(m+t_\ast)$ 字节。保存不改变原实例，失败须保全已有目标文件，原先无文件时不得留下残缺存档。

<a id="compatibility"></a>

## 兼容性与迁移

以 [Consensus 第 5 节](../CONSENSUS.md#5-继承迁移与验证) 的迁移表和研究范围为准。对照 2027-01-01 的架构审查前工作树（`3895414` 加当时的工作树改动），不把更早版本的全量导出清单当成现行接口。未获批准的行为改变仍按回归处理。明确区分旧文件读取、固定模型求值和重新拟合的证据。

- 按 Consensus §5 统一源码、公开标识符、测试和文档的数学术语。无 targets 的一组 `X,L` 用 `Group`，多组按原顺序组织，不另设旧容器别名。`step_observer` 仍表示回调。
- 取消具名 spatial derivative methods 及其 diagonal 版本，包括完整 gradient、Laplacian 和 directional derivative 的旧入口。按 [a](#a) 和 [b](#b) 直接调用 partial derivatives 或 `op_` 方法。保留 radial profile 自身的导数接口。
- 保留 `grekic.interpolation.interpolator`。`PolynomialKernel` 和 `kernel_type="polynomial"` 不恢复。旧多项式模型由创建它的版本读取。
- 旧 `mode="default"` 迁移到 `"compact"`。核对旧 full save 对 `grekic.greedy.process` 等路径的依赖。新文件往返与 [PU-GK 45 份实际存档](ACCEPTANCE_SPEC.md#archive) 分别验收。
- PU-GK 改从 coefficients 计算所需 norms，通过 `predict_time_sec` 读取计时。按需核对旧 condition number 调用、prefix 核验和依赖默认 registry 的优化判断。PUSM 可直接保留独立 expansion。NGKC 以 [e](#e) 的计算边界接入，GreKIC 本轮不负责其迁移或维持旧入口。
