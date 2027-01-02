# GreKIC · Mathematical Spec

Interpolation 与 collocation 共用 generalized interpolation 的数学框架。以下以精确算术定义数学对象、算法和保证，另列浮点计算的限制。数学推导从 1 编号，公开 indices 从 0 编号。第 0 步表示完成 initialization。

[1. Kernel 与 functionals](#m1) · [2. Generalized interpolation](#m2) · [3. Greedy construction](#m3) · [4. Approximation error 与 residual](#m4)

[5. Regularity](#m5) · [6. Radial kernels](#m6) · [7. Partial derivatives](#m7) · [8. Linear operators](#m8)

[9. Operator pairings 与 WeightedKernel](#m9) · [10. Kernel matrix 与独立求值](#m10) · [11. Condition normalization](#m11)

<a id="m1"></a>

## 1. Kernel 与 functionals

设 $K$ 是 $\Omega\subseteq\mathbb R^d$ 上的实对称 positive semidefinite kernel。对任意有限点列 $(x_i)_{i=1}^m$ 与 $a\in\mathbb R^m$，

$$
\sum_{i,j=1}^m a_i a_j K(x_i,x_j)\ge 0.
$$

记 $\mathcal H_K$ 为对应的 reproducing kernel Hilbert space (RKHS)。给定 $N$ 条数据 $(\lambda_i,y_i)_{i=1}^N$，其中 $\lambda_i\in\mathcal H_K^*$ 为连续 linear functional，$y_i\in\mathbb R$ 为 target value。每条 condition 写成 $\lambda_i(u)=y_i$。保留原始 index，同一 point 上可以有不同的 functionals。

| 问题 | Functional $\lambda_i$ | Functional value $\lambda_i(u)$ | Riesz representer $v_i(x)$ |
|---|---|---|---|
| Interpolation | $\delta_{x_i}$ | $u(x_i)$ | $K(x,x_i)$ |
| Collocation | $\delta_{x_i}\circ L_i$ | $(L_i u)(x_i)$ | $\left.L_i^{(2)}K(x,z)\right\vert_{z=x_i}$ |

$L_i$ 是作用于未知函数的 linear differential operator。两侧上标 $(1),(2)$ 分别指 kernel 的第一、第二个 argument。由 reproducing property，$v_i(x)=\lambda_i[K(x,\cdot)]$，$\lambda_i(u)=\langle u,v_i\rangle_{\mathcal H_K}$。给定 kernel 和 family of functionals 即可确定 Gram matrix

$$
G_{ij}=\lambda_i^{(1)}\lambda_j^{(2)}K
=\lambda_i(v_j)=\langle v_j,v_i\rangle_{\mathcal H_K},\qquad
a^\top G a=\left\|\sum_i a_i v_i\right\|_{\mathcal H_K}^2.
$$

故 $G\succeq 0$，且对非空 index set $I$，$G_{I,I}\succ 0$ 当且仅当 $(v_i)_{i\in I}$ 线性无关。Newton basis 只要求选中的 Riesz representers 线性无关，完整 candidate Gram matrix 可以奇异。给定 coefficients 的独立求值另见[第 10 节](#m10)。

若 $i\ne j$ 且 $\lambda_i=\lambda_j$，则 $v_i=v_j$，从而 $G(e_i-e_j)=0$。两个 target values 相同时 conditions 冗余，不同时不相容。重复行可改变逐行统计的权重。不同 functionals 也可能线性相关，例如同一点的 $\partial_1$、$\partial_2$ 与 $\partial_1+\partial_2$。仅凭坐标不能决定应保留哪些 conditions。

### Kernel 参数与 strict positive definiteness

令 $r=\|x-z\|_2$ 为 Euclidean distance。Gaussian 的 $\gamma$ 具有长度的负二次方量纲，Matérn 的 $\gamma$ 具有长度的负一次方量纲。

| Kernel | $K(x,z)$ | 参数 |
|---|---|---|
| Gaussian | $\exp(-\gamma r^2)$ | $\gamma\ge 0$ |
| Matérn | $p_\nu(\gamma r)\exp(-\gamma r)$ | $\nu\in\{3/2,5/2,7/2,9/2\}$，$\gamma\ge 0$ |

令 $a=\gamma r$，四个 Matérn polynomials 为

$$
\begin{aligned}
p_{3/2}(a)&=1+a,\\
p_{5/2}(a)&=1+a+a^2/3,\\
p_{7/2}(a)&=1+a+2a^2/5+a^3/15,\\
p_{9/2}(a)&=1+a+3a^2/7+2a^3/21+a^4/105.
\end{aligned}
$$

$\gamma>0$ 时，上述 kernels 在 Euclidean space 的互异 points 上 strictly positive definite。其 spectral density 处处为正（Matérn 见[第 5 节](#m5)，Gaussian 的 Fourier transform 仍为 Gaussian）。点值 Gram matrix 的 quadratic form 是 $\left|\sum_i a_i e^{\mathrm i\omega\cdot x_i}\right|^2$ 对该密度的积分。积分为零则连续的指数和恒为零。取使各 $x_i$ 的投影互异的方向，沿此方向在原点求导至 $m-1$ 阶，所得 Vandermonde system 可逆，故 $a=0$。

$\gamma=0$ 合法。此时 $K=1$，RKHS 只含常数函数。任意非空点列的 Gram matrix 为 $\mathbf1\mathbf1^\top$，rank 为 1，仅单点时 positive definite。相容的 conditions 仍满足[第 4 节](#m4)的 residual bound。全局 strict positive definiteness、给定点列上的 positive definiteness 与任意 selected functionals 的线性无关性须分别判断。Custom kernel 覆写公式后须依据实际定义判断这些性质。

<a id="m2"></a>

## 2. Generalized interpolation

令 $V_I=\operatorname{span}\{v_i:i\in I\}$。对满足上述独立性要求的非空 $I$，按同一顺序排列行、列和 target values，解

$$
s_I=\sum_{i\in I}c_i v_i,\qquad G_{I,I}c=y_I.
$$

任意满足同样 conditions 的 $u\in\mathcal H_K$ 都有 $u-s_I\perp V_I$，故 $s_I$ 是满足这些 conditions 的唯一 minimum-norm solution。空集对应 $V_\varnothing=\{0\}$、$s_\varnothing=0$。若存在 $f\in\mathcal H_K$ 使所有 $y_i=\lambda_i(f)$，则 $s_I=\Pi_{V_I}f$。

<a id="m3"></a>

## 3. Greedy construction

### Greedy path 与 preselection

固定一次 linear problem。直至讨论 back substitution，$\lambda_i,v_i,y_i,G$ 和由它们定义的量均采用同一求解尺度，即原始尺度或[第 11 节](#m11)的 normalized scale。给定有序的 preselected indices $J_0=(i_1,\ldots,i_m)$，其元素互异，构成 preselected index set $I_0$。按输入顺序逐项加入，完整构造 $s_{I_0}$ 后才进入第 0 步。$m=0$ 时从空集开始。

令 $j_t$ 是第 $t$ 个成功的 greedy step 选中的 index，$J_t=(i_1,\ldots,i_m,j_1,\ldots,j_t)$ 为 selection order。每步增加一个独立的 Riesz representer，因此

$$
I_t=I_0\cup\{j_1,\ldots,j_t\},\quad
I_t\subseteq I_{t+1},\quad V_{I_t}\subseteq V_{I_{t+1}},\quad
|I_t|=\dim V_{I_t}=m+t.
$$

总 budget $M$ 包括 preselection，故 $m\le M$，terminal iteration 满足 $0\le T\le\min(M-m,N-m)$。$m=M>0$ 时只构造并保留 initial model。独立 greedy loop 从给定 state 开始，budget 只计本次追加的 steps。更换 linearization 后，即使 indices 不变，functionals 和 target values 也可能改变，须按新问题构造 initial model。上述空间包含关系只针对固定问题。

### Residual、power 与 selection rule

对当前 selected index set $I$，定义

$$
r_I(j)=y_j-\lambda_j(s_I),\qquad
P_I(j)=\|v_j-\Pi_{V_I}v_j\|_{\mathcal H_K},\qquad q_j=P_I(j)^2.
$$

Interpolation 中写 $P_I(x_j)$，collocation 中写 $P_I(\lambda_j)$。从空集开始时 $r=y$、$q=\operatorname{diag}G$。加入 $j$ 保持线性无关当且仅当 $P_I(j)>0$。若 $P_I(j)=0$，则 $v_j\in V_I$，所有满足已选 conditions 的函数在 $\lambda_j$ 上取值相同。此时 $r_I(j)=0$ 意味着该 condition 冗余，$r_I(j)\ne0$ 则表示与已选 conditions 矛盾。

令 $U_I=\{1,\ldots,N\}\setminus I$，简记 $a=|r_I(j)|$、$p=P_I(j)$。内置 $\beta$-greedy 默认按下表最大化 score。

| 参数 | Score $\eta_\beta(j)$ | 参与比较的 indices |
|---|---|---|
| $\beta=0$，P-greedy | $p$ | $U_I$ |
| $0<\beta<1$ | $a^\beta p^{1-\beta}$ | $U_I$ |
| $\beta=1$，$f$-greedy | $a$ | $U_I$ |
| $1<\beta<\infty$ | $p(a/p)^\beta$ | $\{j\in U_I:P_I(j)>0\}$ |
| $\beta=\infty$，$f/P$-greedy | $a/p$ | $\{j\in U_I:P_I(j)>0\}$ |

对[第 4 节](#m4)的相容数据，取满足全部 conditions 的 $g$，令 $C_I=\|g-s_I\|_{\mathcal H_K}$，则 $a\le C_I p$。当 $1<\beta<\infty$ 且 $p>0$ 时，$0\le p(a/p)^\beta\le C_I^\beta p$。因此在该界下，有限 $\beta>1$ 的 score 可在原点连续延拓为零。$\beta=\infty$ 时 $a/p$ 有界，但沿 $a=cp$ 趋近原点的极限取决于 $c$。两类含除法的规则均只比较实际 power 为正的 candidates，即使所有合法 score 都为零。无合法分母时无法用该规则继续扩展。

默认不设 floor。显式启用时，相应因子取实际值与 floor 的较大者。P-greedy 和 $f$-greedy 只对报告值应用 floor，其他规则对比较和报告都应用。Floor 不改变定义域、求解量或 stopping。最高分完全并列时优先取正 power，再取最小原始 index。Custom rule 自行规定并列处理。浮点下按实际排序量判断并列。$\log 0=-\infty$ 表示数学零分，正 score 即使 underflow 为零，仍可能由因子得到有限 log score。

### Incremental Gram–Schmidt

Preselection 按给定顺序确定 $j$，greedy extension 由 selection rule 确定 $j$。两者共用下列计算。设已有 $n$ 项，$N_1,\ldots,N_n$ 为 $V_I$ 的 orthonormal Newton basis，$B_{ik}=\lambda_i(N_k)$。若 $P_I(j)>0$，则

$$
\widetilde N_{n+1}
=v_j-\Pi_{V_I}v_j
=v_j-\sum_{k=1}^{n}B_{jk}N_k,\qquad
N_{n+1}=\frac{\widetilde N_{n+1}}{P_I(j)}.
$$

新 Newton basis function 与 $V_I$ 正交且具有单位 norm。对它施加全部 functionals 得到新列

$$
b_i=\lambda_i(N_{n+1})
=\frac{G_{ij}-\sum_{k=1}^n B_{ik}B_{jk}}{P_I(j)}.
$$

已选行满足 $b_i=0$，新行满足 $b_j=P_I(j)>0$，后者确定了符号。令 $I'=I\cup\{j\}$。由新 condition 和 $V_{I'}=V_I\oplus\operatorname{span}\{N_{n+1}\}$ 的正交分解，

$$
\begin{aligned}
a_{n+1}&=\frac{r_I(j)}{P_I(j)},&
s_{I'}&=s_I+a_{n+1}N_{n+1},\\
r_{I'}(i)&=r_I(i)-a_{n+1}b_i,&
P_{I'}(i)^2&=P_I(i)^2-b_i^2.
\end{aligned}
$$

Newton coefficient 使用 signed residual，即使 custom selection rule 采用其他量选择 $j$。对任意支持的 $\mu$，同一 projection 给出 $P_I(j)\mu(N_{n+1})=\mu(v_j)-\sum_{k=1}^n B_{jk}\mu(N_k)$，可在训练行之外增量更新 function values。

### Preselection 与 greedy extension 的数值边界

Preselection 第 $k$ 项取 $j=i_k$、$A=\{i_1,\ldots,i_{k-1}\}$。当 $G_{jj}>0$ 时，relative squared power 为

$$
\rho_k=\frac{P_A(j)^2}{G_{jj}}
=\frac{\lVert v_j-\Pi_{V_A}v_j\rVert_{\mathcal H_K}^2}{\lVert v_j\rVert_{\mathcal H_K}^2}.
$$

精确算术下 $\rho_k\in[0,1]$。$v_j\in V_A$ 时取零，$v_j\perp V_A$ 时取一。固定 $A,j$，对各 Riesz representers 分别作非零 scaling 不改变该比值。改变顺序会改变 $A$，从而可能改变中间 power。

浮点下，递推所得 normalization factor $P_I(j)$ 与实际 Newton diagonal $b_j$ 可以不同。Preselection 要求 $G_{jj}$、剩余 squared power 和实际 Newton diagonal 均有限且为正。对正的 squared power，$\rho_k\le\varepsilon_{\rm mach}$ 仅为 warning，其中 $\varepsilon_{\rm mach}$ 是 1 与下一个更大可表示数的间距。此阶段不使用 `power_tol`，不能完成时不保留部分 preselection。

Greedy extension 在取列前检查 selected power，不超过 `power_tol` 即停止。通过后复用该 power 做 normalization。若所得新列有限但 $b_j\le0$，则 warning 并在更新前停止。两种停止均不改选其他 candidate。非有限新列属于计算失败。数值构造失败或极小的 power 本身不能证明 linear dependence。

更新时先求 $a_{n+1}$，再更新 $r$，最后取 $q_i\gets\max(q_i-b_i^2,0)$。对已选行，精确值因 $v_i\in V_{I'}$ 为零，浮点相减却可能留下正值。因此将新选中的 $q_j$ 明确置零，重建 prefix 时也按相应 indices 保持已选行为零。未选行的微小正值及各行递推的 residual 均保留。计算 Newton coefficient 的除法允许非零分子因 underflow 得到零，此时即使 $r_I(j)\ne0$ 也可能没有相应的 residual 更新。

### 直接求解、prefix 与不变量

固定任一非空 prefix，按其 selection order 记 $J=(i_1,\ldots,i_n)$，对应集合为 $I$。由 $v_{i_k}=\sum_{\ell=1}^k B_{i_k\ell}N_\ell$，取已选行得到正对角的 lower triangular matrix $L=B[J,:n]$。于是

$$
H=G_{J,J}=LL^\top,\qquad
B=G_{:,J}L^{-\top},\qquad a=L^{-1}y_J.
$$

逆表示 triangular solve。递推结果 $s_I\in V_I$ 满足所有已选 conditions，由[第 2 节](#m2)的唯一性及正交投影公式，

$$
Hc=y_J,\quad s_I=\sum_{k=1}^n c_k v_{i_k},\quad
r_I=y-Ba=y-G_{:,J}c,\quad
P_I(i)^2=G_{ii}-\sum_{k=1}^n B_{ik}^2=G_{ii}-G_{i,J}H^{-1}G_{J,i}.
$$

此处 $c$ 对应求解尺度。只需 diagonal 和已选 columns，完整数据可以不相容。上述恒等式也适用于完整的非空 preselection。对固定顺序，逐列构造与直接分解给出相同的 $B,a$。

- **Prefix。** 截取 Newton basis 和 Newton coefficients 与只构造该 prefix 的结果相同。相应的 $c$ 须按该 prefix 求解，通常不能截取更长 expansion 的 coefficients。
- **继续扩展。** 用相同顺序的 prefix 作 preselection，若问题、求解尺度、candidate 顺序、selection rule 及其所需状态和并列规则一致，则共同执行的后续 steps 给出相同的 indices、近似函数、residual 和 power。比较整段路径还须对齐剩余 budget 和 stopping。可供 model selection 的 prefixes 可以不同。
- **重排。** 同步重排同一独立集合及其 conditions 保持 $V_I,s_I,r_I,P_I$ 和按 index 对齐的 $c$ 不变。Newton basis、Newton coefficients 和中间路径可以不同。
- **单调性。** 每步各行 power 单调不增，$\|s_{I'}\|_{\mathcal H_K}^2=\|s_I\|_{\mathcal H_K}^2+|a_{n+1}|^2$。若 $f\in\mathcal H_K$ 且 $y_i=\lambda_i(f)$，则 $\|f-s_{I'}\|_{\mathcal H_K}^2=\|f-s_I\|_{\mathcal H_K}^2-|a_{n+1}|^2$。

即便这些假设成立，单行 absolute residual、RMS residual 和 maximum absolute residual 均可上升。例如 $G_{11}=G_{22}=1$、$G_{12}=G_{21}=1/2$、$y=(1,-1)^\top$ 时，从空集加入第一行后，$r=(0,-3/2)^\top$，RMS residual 从 $1$ 增至 $3/(2\sqrt{2})$。

### Stopping 与 model selection

每个成功的 greedy step 后计算下列 metrics。非空 initial model 只计算 stopping 和 model selection 所需的项。Preselection 的真子集和空集均不参与判断。

| Metric | 定义 | Accuracy stopping |
|---|---|---|
| RMS residual | $\lVert r_I\rVert_2/\sqrt N$ | 不超过 `residual_tol` |
| Maximum absolute residual | $\lVert r_I\rVert_\infty$ | 不超过 `residual_max_tol` |
| Maximum remaining power | $\lVert P_I\rVert_\infty$ | 不超过 `power_max_tol` |

全部 $N$ 行都参与统计。已选行的 power 为零，选完时 maximum remaining power 为零。各 tolerance 有限非负，正值才启用。`all` 要求所有启用项在同一步达标，`any` 要求至少一项达标。全部关闭时均不触发 accuracy stopping。例如 $G$ 为二阶单位矩阵、$y=(1,0)^\top$、$I=\{1\}$ 时，$r_I=0$ 且 $P_I(2)=1$，仍可扩展。Accuracy stopping 先于 budget 检查，budget 用尽优先于 candidates 耗尽。Selected power 的 stability threshold 只检查即将扩展的那一行。

Stopping rule 决定 $T$，model selection rule 从 $\mathcal T=\{t:0\le t\le T,\ m+t>0\}$ 中决定 retained iteration $t_\ast$。$m=T=0$ 时没有可交付的模型，独立 loop 可以零步结束。$m>0$ 时第 0 步可直接停止或在扩展后选回。对有效的 retained model 有 $I_0\subseteq I_{t_\ast}\subseteq I_T$。

| Rule | $t_\ast$ |
|---|---|
| `keep_last` | $T$ |
| `keep_best_rmax`（默认） | 最早达到最小 maximum absolute residual 的步 |
| `keep_best_rmse` | 最早达到最小 RMS residual 的步 |
| `best_score` | $\min\operatorname*{arg\,min}_{t\in\mathcal T}q_t$，$q_t$ 为指定的 scalar metric |

指定字段须在全部候选 prefixes 上有定义且为有限实数，唯一例外是 `selection_log_score` 可取数学零分的 $-\infty$，此时最早的零分胜出。第 0 步没有单步 score。仅改变有效的 model selection rule 不改变 greedy path、terminal iteration 或 History。Accuracy stopping 不筛选可保留的模型，retained model 可能未满足触发停止的 tolerance。

### Condition number

对给定实对称 positive definite matrix $A$，由正交对角化，$\kappa_2(A)=\lambda_{\max}(A)/\lambda_{\min}(A)$。`estimate_cond(A)` 以此为依据，浮点计算所得最小 eigenvalue 非正时无法由该比值可靠估计。固定问题和求解尺度，若 $I_s\subseteq I_t$ 均非空且 $G_{I_t,I_t}\succ0$，由 eigenvalue interlacing，

$$
\kappa_2(G_{I_s,I_s})\le\kappa_2(G_{I_t,I_t}).
$$

因此 retained prefix 的 Gram matrix condition number 给出此前各非空 prefix 相应 condition number 的上界。该界不覆盖后续扩展，浮点估计也可能偏离单调性。

### Back substitution 与等价的 expansions

下文 $\lambda_i,v_i,y_i,G$ 恢复原始尺度。固定 $J=J_t=(i_1,\ldots,i_n)$，$n=m+t>0$。常规交付取 $t=t_\ast$。启用 condition normalization 时 $d_k=s_{i_k}$，否则 $d_k=1$。定义

$$
\widehat v_k=\frac{v_{i_k}}{d_k},\qquad
L_{k\ell}=\frac{\lambda_{i_k}(N_\ell)}{d_k},\qquad
D=\operatorname{diag}(d_1,\ldots,d_n).
$$

由 $\widehat v_k=\sum_{\ell=1}^k L_{k\ell}N_\ell$，同一近似具有 Newton expansion、normalized kernel expansion 和原始尺度的 kernel expansion

$$
s_{I_t}=\sum_{\ell=1}^n a_\ell N_\ell
=\sum_{k=1}^n\widehat c_k\widehat v_k
=\sum_{k=1}^n c_k v_{i_k},\qquad
L^\top\widehat c=a,\qquad c=D^{-1}\widehat c.
$$

按 selection order 用 $L$ 和 $a$ 做 back substitution，再还原一次尺度。$D=I$ 时直接解 $L^\top c=a$。反向恒等式为 $a=L^\top D c$。正对角的 $DL$ 满足 $G_{J,J}=(DL)(DL)^\top$，由 Cholesky factorization 的唯一性，固定顺序时原始尺度与求解尺度给出相同的 Newton basis。

**除法时可检出的 underflow。** 精确算术下的等价性不保证两组系数均能用 binary64 保存。以单点 linear kernel $K(x,z)=xz$、$x=2^{500}$、$y=2^{-100}$ 为例，Newton basis function 为 $N(z)=z$，故 $a=y/x=2^{-600}$，而 $c=a/x=2^{-1100}$ 舍入为零。此时 $aN(x)=y$，将 $c$ 存成零却会得到零函数。除法前 $a\ne0$，商却为零。可检出的错误与以下在内积中已经丢失的信息需要区分。

**回代内积的已知限制。** 以两行回代为例，取 $D=I$、$a_1=0$、$L_{21}=2^{-200}$、$\widehat c_2=2^{-900}$、$L_{11}=2^{-40}$。精确算术下

$$
c_1=\frac{a_1-L_{21}\widehat c_2}{L_{11}}
=\frac{-2^{-1100}}{2^{-40}}=-2^{-1060}.
$$

这个系数可用 binary64 精确表示，但按舍入到最近值计算，乘积 $2^{-1100}$ 已在内积中舍入为零。除法看到的分子和商都是零，因而可能交付零系数。交付检查只利用实际计算出的数值，不保证识别此前丢失的非零项。

### Verification 与 discrepancy

给定 evaluation functionals $(\mu_j)$，令 $Q_{jk}=\mu_j(v_{i_k})$、$U_{j\ell}=\mu_j(N_\ell)$。只要这些作用有定义，对前述 expansion 逐项施加 $\mu_j$ 即得

$$
Q D^{-1}=U L^\top,\qquad L U^\top=D^{-1}Q^\top,\qquad
\bigl(\mu_j(s_{I_t})\bigr)_j=Ua=Qc.
$$

该恒等式也适用于训练集之外。精确算术下，可用 triangular solve 得到 $U$。浮点下实际 Newton diagonal 与构造该列用的 normalization factor 可能不同，两种计算路径可能产生显著差异。

对可核验的 $0\le t\le t_\ast$，取该 prefix 的 Newton 数据。Kernel expansion 在 $t=t_\ast$ 时使用交付的 $c$，更早的非空 prefix 单独做 back substitution 和尺度还原。若两步除法中的任一步检出非零分子除后变零，该 prefix 无法给出有效报告。空集起步的第 0 步两种求值均为零。

按原始 global indices 对全部训练 functionals 求值，分别记实际 Newton expansion 和 kernel expansion 的结果为 $z^{\rm N}_i,z^{\rm R}_i$。定义

$$
r^{\rm N}_i=y_i-z^{\rm N}_i,\qquad
r^{\rm R}_i=y_i-z^{\rm R}_i,\qquad
\delta_i=z^{\rm N}_i-z^{\rm R}_i.
$$

Discrepancy $\delta_i$ 直接用 Newton 减 kernel。先算 residual 再相减可能因共同的大 target value 丢失差异。精确算术下 $\delta_i=0$。在求解尺度上对照两组重算的 residual metrics 和已有记录，启用 normalization 时先逐行除以 $s_i$ 再聚合。对同一尺度的 discrepancy 可取 RMS、最大绝对值及其所在 index。第 0 步没有 History record。相同的 scalar metrics 不能确定逐行 residual，$\delta=0$ 也不能排除两种 expansion 共用错误公式。该比较不核验 power，不给出相对精确解的 error bound。

<a id="m4"></a>

## 4. Approximation error 与 residual

### Approximation error

经典理论假设目标函数 $f\in\mathcal H_K$，且 $y_i=\lambda_i(f)$。此时 $s_I=\Pi_{V_I}f$。对任意 $\lambda\in\mathcal H_K^*$，记其 Riesz representer 为 $v_\lambda$，则由正交性和 Cauchy–Schwarz 不等式得

$$
\begin{aligned}
|\lambda(f-s_I)|
&=|\langle f-s_I,v_\lambda-\Pi_{V_I}v_\lambda\rangle_{\mathcal H_K}|\\
&\le \|f-s_I\|_{\mathcal H_K}\,P_I(\lambda)
\le \|f\|_{\mathcal H_K}\,P_I(\lambda),
\end{aligned}
$$

其中 $P_I(\lambda)=\|v_\lambda-\Pi_{V_I}v_\lambda\|_{\mathcal H_K}$。该结论也适用于候选集之外的连续 linear functional。

### 有限组 conditions 上的 residual

为获得有限 candidate set 上的 residual bound，只需数据相容，即

$$
y\in\operatorname{Range}(G)
\quad\Longleftrightarrow\quad
\exists g\in\mathcal H_K,\ \lambda_i(g)=y_i\quad(1\le i\le N).
$$

若 $Gc=y$，取 $g=\sum_i c_i v_i$ 即可。反过来，将任一相容的 $g$ 正交投影到全体候选 Riesz representer 的张成空间可保持所有 functional values，因此存在这样的 $c$。

对相容数据，$|r_I(j)|\le \|g-s_I\|_{\mathcal H_K}P_I(j)$。即使真实目标 $f$ 不属于 $\mathcal H_K$，这个候选集上的估计仍成立。它不能直接用于估计 $f$ 在其他位置的误差。

### 数值实验与退化诊断

允许输入有限实数 target values 进行实验，无须事先证明目标函数属于 RKHS 或全部 conditions 相容。若从空间外的函数生成数据，所用点值或导数须对该函数有定义。数据不相容时，独立的已选 conditions 上的 minimum-norm solution仍有定义，全体候选上的经典 residual 界失去一般保证。

例如，在 $[-1,1]$ 上取 $K(x,z)=1+xz$、$f(x)=x^2$。选中 $-1,1$ 的点值后，$s_I\equiv1$ 且全域 power 为零。仅含两端点的 conditions 相容，但在 $0$ 处真实误差的绝对值为 $1$。若再将 $0$ 处的真实点值纳入候选数据，三条 conditions 便不相容。

研究者可在同一迭代、同一 functional 和一致的尺度下对照 residual 与 power。浮点数下的低 power 与非零 residual 不足以证明数据不相容，也无法据此判定真实目标函数的 RKHS 归属。

<a id="m5"></a>

## 5. Regularity 与 derivative evaluation

以下讨论欧氏开集内点上的经典 derivative evaluation。边界 normal derivative 另需指定边界点处导数的含义。

### 单侧求导与 symmetric collocation

固定 $x$，令 $\lambda_x(u)=(Lu)(x)$。Symmetric collocation 要求 $\lambda_x\in\mathcal H_K^*$。在导数再生公式成立的条件下，

$$
\|\lambda_x\|_{\mathcal H_K^*}^2
=\left.L_x^{(1)}L_z^{(2)}K(x,z)\right|_{z=x}.
$$

对 $m$ 阶 derivative functional，self-pairing 涉及两侧各 $m$ 阶导数。Kernel 在 diagonal 附近属于 $C^{2m}$ 是常用的充分条件。只知道单侧的 $L_x^{(1)}K(x,z)$ 存在，不能据此断定该 functional 连续。Functional 连续性不保证所选 Riesz representers 线性无关。

### 内置 kernels

对 $\gamma>0$ 的 Matérn kernel，角频率谱密度正比于 $(\gamma^2+\|\omega\|^2)^{-\nu-d/2}$。对非零的 $m$ 阶齐次常系数微分算子，导数求值的 Riesz representer 平方范数对应谱密度乘以算子符号模方的积分。高频部分的收敛性由

$$
\int_1^\infty \rho^{2m-2\nu-1}\,d\rho<\infty
\quad\Longleftrightarrow\quad m<\nu
$$

决定。因此在内点，Matérn 3/2、5/2、7/2、9/2 分别允许最高 1、2、3、4 阶连续点 derivative functional。对含低阶项的 linear combination，先逐点合并同一 multi-index，非零最高阶部分在一组正测度方向上决定高频增长率，故同样按有效阶数判断。$\gamma=0$ 的常数 kernel 上正阶 derivative functional 均为零。

对正尺度 Matérn 的 symmetric collocation，在组装前对每一行分别检查这一上限 $k=\nu-1/2$。独立求值仅要求当前 pairing 对应的 derivative 存在。正尺度 Matérn 的统一 regularity 范围按两侧总阶 $\le 2k$ 判断，因为此范围内相应阶数的 spectral moments 有限。内置通用 mixed partial derivatives 另限每侧至多二阶。例如 Matérn 3/2 可做一阶 directional derivative collocation，亦可独立计算一侧 Laplacian、另一侧点值，却不能由此推出二阶 collocation 可行。已知超出 regularity 与满足 regularity 但缺少公式是两种不同情形。

Gaussian kernel 无限光滑。对于任何 kernel，零 functional 连续，但不能贡献独立的 Riesz representer。

对 $K_w(x,z)=w(x)K(x,z)w(z)$，点值 Gram matrix 为 $WGW$，其中 $W=\operatorname{diag}(w(x_i))$。此合同变换保持 positive semidefiniteness，若 $G\succ0$，则 $WGW\succ0$ 当且仅当每个 $w(x_i)\ne0$。

$K_w$ 上 $m$ 阶 derivative functional 连续的一个充分条件是 base kernel 支持所需的各阶点 derivative functional 且 $w$ 在求值点附近属于 $C^m$。由 product rule，Riesz representer 会涉及 weight 的各阶导数。当 $w(x)=0$ 时，点值 Riesz representer 消失，但若 $\partial_a w(x)\ne0$ 且 $K(x,x)>0$，directional derivative 的 Riesz representer 仍可非零。

**Weight 零点的二阶 derivative functional。** 该充分条件在个别求值点可以放宽。以一维 Matérn 3/2、$\gamma>0$ 及 $w(x)=x$ 为例。Weighted RKHS 中的函数可写成 $s(x)=xu(x)$，base kernel 空间中的 $u$ 有连续的一阶导数。由 $s'(x)=u(x)+xu'(x)$ 得

$$
s''(0)=\lim_{h\to 0}\left(\frac{u(h)-u(0)}{h}+u'(h)\right)=2u'(0).
$$

原点的二阶 derivative functional 由 base kernel 上有界的一阶 derivative functional 给出，推导无需 $u''(0)$ 存在。其 self-pairing 为 $4\,\partial_x\partial_z K(0,0)=4\gamma^2$。若 $w$ 在一维求值点 $x_0$ 附近属于 $C^2$ 且 $w(x_0)=0$，同一差商给出 $(wu)''(x_0)=w''(x_0)u(x_0)+2w'(x_0)u'(x_0)$。多维 Laplacian 可沿各坐标轴分别求和。仅凭 weight 接近零不能使用此降阶公式。

参考 [LTCC Kernel Methods，导数再生公式](https://www.ltcc.ac.uk/media/london-taught-course-centre/LTCC_kernel_notes.pdf#page=19) 与 [Rasmussen 和 Williams，第 4 章式 (4.15)](https://gaussianprocess.org/gpml/chapters/RW4.pdf#page=6)。

<a id="m6"></a>

## 6. Radial kernels 的 mixed partial derivatives

令 $z=x-y$、$r=\|z\|_2$、$s=r^2/2$、$K(x,y)=\phi(s)$，并记 $\eta=\alpha+\beta$、$n=|\eta|$。在 $r>0$ 且所需导数存在时，

$$
D_x^\alpha D_y^\beta K(x,y)
=(-1)^{|\beta|}\sum_{2\kappa\le\eta}
\frac{\eta!}{2^{|\kappa|}\kappa!(\eta-2\kappa)!}
z^{\eta-2\kappa}\phi^{(n-|\kappa|)}(s).
$$

这里的 multi-index 不等式逐分量成立。对 $y$ 的每次微分贡献一个负号。由于 $\partial_i s=z_i$、$\partial_i\partial_j s=\delta_{ij}$ 且更高阶导数为零，链式法则中每个坐标只需计数单次微分与成对微分的组合。$\kappa_i$ 即第 $i$ 个坐标的 pairing 数。

### 点对几何量的一致性

对点列 $X=(x_i)$、$Y=(y_j)$ 及分别与之对齐的方向 $a_i,b_j$，令 $z_{ij}=x_i-y_j$。平方距离及两侧方向投影为

$$
R_{ij}=\|z_{ij}\|_2^2,\qquad A_{ij}=a_i^\top z_{ij},\qquad B_{ij}=b_j^\top z_{ij}.
$$

两个投影使用相同的差向量约定。对第二个变量求导产生的负号由链式法则给出。任取行列索引序列 $I,J$，同步截取点和方向后计算的结果，应等于从 $R,A,B$ 中按 $I,J$ 取出的相应块。单点、单列、分块和重排都是该恒等式的特例。

若 $x_i=y_j$，则距离、平方距离及两侧投影都精确为零，无论 $i,j$ 是否相等。若 $x_i\ne y_j$，则不按容差合并近邻，数学上 $R_{ij}>0$，方向投影仍可能为零。浮点核验还须对照点对定义，避免不同求值路径产生相同的消减误差。

### 点对运算的舍入误差

取转换为 binary64 后的坐标与方向为精确输入。采用舍入到最近值，令 $u=2^{-53}$，$\eta_k=ku/(1-ku)$，其中 $ku<1$。以下界用于无上溢、下溢且基本运算满足相对误差模型的情形，参照值应独立计算。记 $z=x-y$、$R=\sum_{\ell=1}^d z_\ell^2$、$A=a^\top z$。按坐标先相减的直接算法有

$$
\lvert\widehat R-R\rvert\le\eta_{d+2}R,\qquad
\lvert\widehat A-A\rvert\le\eta_{d+1}\sum_{\ell=1}^d |a_\ell z_\ell|.
$$

平方项含两次相同的减法舍入因子和一次乘法舍入，依次求和至多再引入 $d-1$ 次加法舍入。投影每项含一次减法和一次乘法，按绝对项和计误差。另一侧投影同理。若由 $r=\sqrt R$ 计算距离，再计入一次开方舍入可取 $|\widehat r-r|\le\eta_{d+3}r$。这些尺度由实际点差决定，同时平移不应额外引入与坐标原点距离成比例的误差。若平移改变了输入的浮点表示，应以平移后实际存储的坐标另算参照值。

给定存储的 matrix 行 $\widehat q$ 与系数 $c$，若每项 kernel value 已有误差界 $|\widehat q_j-q_j|\le b_j$，则对 $m$ 项直接点积，

$$
\lvert\operatorname{fl}(\widehat q^\top c)-q^\top c\rvert
\le\sum_{j=1}^m b_j |c_j|+\eta_m\sum_{j=1}^m|\widehat q_j c_j|.
$$

分开核对两项可区分 kernel value 误差和求和误差。该界不包含系数构造误差。严重消减时，单凭满足保守上界无法判定原有精度得到保留，还应对同一已保存展开比较各实现相对于高精度参照的实际误差。

### 缩放径向导数因子

对求和中的一项，令 $k=n-|\kappa|$。因 $|\eta-2\kappa|=2k-n$，当 $r>0$ 时可以分离方向与距离。令 $u=z/r$，则

$$
z^{\eta-2\kappa}\phi^{(k)}(s)
=u^{\eta-2\kappa}F_{n,k}(r),\qquad
F_{n,k}(r)=r^{2k-n}\phi^{(k)}(r^2/2),\quad
\lceil n/2\rceil\le k\le n.
$$

下表列出各总阶数可能用到的因子。具体偏导只涉及满足 $2\kappa\le\eta$ 的项。表中 $\phi$ 及其导数均在 $s=r^2/2$ 处取值。

| 空间总阶数 $n$ | 按 $k$ 递增排列的因子 |
|---|---|
| 0 | $\phi$ |
| 1 | $r\phi'$ |
| 2 | $\phi',\ r^2\phi''$ |
| 3 | $r\phi'',\ r^3\phi'''$ |
| 4 | $\phi'',\ r^2\phi''',\ r^4\phi^{(4)}$ |

重合点处 $u$ 没有定义，应直接取原空间导数的解析极限。以 Gaussian 和下述范围内的 Matérn 微分为例，含方向的项趋于零，仅 $\eta=2\kappa$ 的项可能保留。总阶数 $n$ 用于选取径向因子，不能替代[symmetric collocation 的单侧要求](#m5)。

对 Gaussian kernel $K=e^{-\gamma r^2}$，有 $F_{n,k}(r)=r^{2k-n}(-2\gamma)^k e^{-\gamma r^2}$。当 $\gamma=0$ 时 base kernel 恒为 1，所有正阶导数为零。

对 $\gamma>0$，令无量纲半径 $q=\sqrt{\gamma}\,r$，$h_0=q^2$。一、二阶因子可写成

$$
F_{1,1}=-2\sqrt{\gamma}\,q e^{-h_0},\qquad
F_{2,1}=-2\gamma e^{-h_0},\qquad
F_{2,2}=4\gamma h_0 e^{-h_0}.
$$

一维取 $x=0,\ y=h>0$，有 $\partial_x K=-F_{1,1}$，$\Delta_x K=\partial_x^2 K=F_{2,1}+F_{2,2}=\gamma(4h_0-2)e^{-h_0}$。两侧方向均取标量 $h$ 时，$D_h^{(x)}D_h^{(y)}K=-h^2\partial_x^2 K$。因此固定 $\gamma h^2=1$ 时，

$$
\frac{\Delta_x K}{\gamma}=\frac{\partial_x^2 K}{\gamma}
=-D_h^{(x)}D_h^{(y)}K=\frac{2}{e}.
$$

### Matérn 的 radial factors

对 $\gamma>0$，令 $a=\gamma r$，$\phi(s)=e^{-a}Q_0(a)$。由 $d/ds=(\gamma^2/a)d/da$ 得

$$
\phi^{(k)}(s)=\gamma^{2k}e^{-a}Q_k(a),\qquad
Q_{k+1}(a)=\frac{Q_k'(a)-Q_k(a)}{a}.
$$

代入缩放径向导数因子的定义，得到

$$
F_{n,k}(r)=\gamma^n e^{-a}a^{2k-n}Q_k(a).
$$

个别 $Q_k$ 含负幂。对 Matérn 3/2 的 $n\le2$ 及 5/2、7/2、9/2 的 $n\le4$，先合并幂次可以消去这些负幂。$\gamma=0$ 时直接使用常数 kernel 的导数。

例如 Matérn 3/2 在 $r>0$ 时 $\phi''(s)=\gamma^3 e^{-\gamma r}/r$，但 $r^2\phi''(s)=\gamma^3 r e^{-\gamma r}$ 趋于零，故 $\partial_{x_i}\partial_{y_j}K(x,x)=\gamma^2\delta_{ij}$（先分变量求导再令 $y=x$）。

<a id="m7"></a>

## 7. Partial derivatives 与换序

对 $\alpha\in\mathbb N_0^d$，partial derivative functional 为

$$
\lambda_{x,\alpha}(u)=D^\alpha u(x),\qquad |\alpha|=\sum_{j=1}^d\alpha_j.
$$

在第 5 节的连续性条件下，两项 partial derivative functionals 的 pairing 为 $D_x^\alpha D_y^\beta K(x,y)$。对常见 operators，$D^0 u=u$、$D^{e_j}u=\partial_j u$、$D_a u=\sum_j a_j D^{e_j}u$、$\Delta u=\sum_j D^{2e_j}u$。这些等式给出共同适用范围内的数学一致性要求。

在 kernel 支持相应微分阶数时，记 $K_{\alpha,\beta}=D_x^\alpha D_y^\beta K(x,y)$。以 $D^\alpha$ 为行 functional，列 functional 分别为点值、沿 $b$ 的 directional derivative、Laplacian 和偏导时，对应的 pairings 为

$$
K_{\alpha,0},\qquad
\sum_{j=1}^d b_j K_{\alpha,e_j},\qquad
\sum_{j=1}^d K_{\alpha,2e_j},\qquad
K_{\alpha,\beta}.
$$

其中 $b$ 取对应列求值点的方向。对实对称 kernel，若两侧 functional 作用可交换，交换两侧 functional 及其点列得到转置块。例如，相关阶数的混合偏导在邻域内连续时可以换序。同一实 RKHS 上的连续 linear functionals 则由 Riesz representer 内积的对称性得到该结论。独立请求按有向定义先作用列 functional，仅有两个方向的迭代偏导存在还不够。

**换序的边界。** 取 $|t|,|s|<1/2$，在两个不相交的区间上令 $\Phi_n(t)=t|t|(1-|t|)^n$、$\Phi_n(2+s)=s(1-|s|)^n$，其中 $n\ge0$。每个特征向量均平方可和，故 $K(x,y)=\langle\Phi(x),\Phi(y)\rangle$ 实对称 positive semidefinite。几何级数给出

$$
K(t,2+s)=\frac{ts|t|}{|t|+|s|-|t||s|}\quad ((t,s)\ne(0,0)),\qquad K(0,2)=0.
$$

沿 $s=0$ 先对 $s$ 求导得到 $t$，再在 $t=0$ 求导得到 $1$。沿 $t=0$ 先对 $t$ 求导恒为 $0$，再在 $s=0$ 求导仍为 $0$。这两个独立请求不能互相转置替代。该例不满足两侧都是连续 RKHS derivative functionals 的训练前提。

<a id="m8"></a>

## 8. Linear operators 与逐点 coefficients

给定有序点列 $X=(x_i)_{i=1}^N$，第 $i$ 条 functional 为

$$
\lambda_i(u)=\sum_{j=1}^m C_{ij}(L_j u)(x_i).
$$

$L_j$ 只作用于 $u$。常数以 scalar 给出，逐点 coefficients 采用与 $X$ 逐行对齐的数值。若由函数 $c_j$ 生成，则在外部取 $C_{ij}=c_j(x_i)$。取子集和重排时，coefficients 与 directions 随 points 同步移动。在新 points 上求值或重新 linearize 时由外部更新数据，已有模型保留原来的 coefficients。

### Elliptic operator 与 Robin condition

在点 $x_i$ 上，给定扩散与反应系数 $a_i,c_i$，对应的 collocation functional 为

$$
\lambda_i(u)=-a_i\Delta u(x_i)+c_i u(x_i).
$$

当 $a$ 可微时，散度型表达式 $-\nabla\cdot(a\nabla u)$ 还含有 $-\nabla a\cdot\nabla u$。此构造只将 $a_i$ 乘在 Laplacian 上，无须对系数求导。

对 Robin 边界，令 $n_i$ 为传入的第 $i$ 个非零法向量，$\alpha_i,\beta_i$ 为两项系数。对应的 functional 为

$$
\lambda_i(u)=\alpha_i u(x_i)+\beta_i n_i^\top\nabla u(x_i).
$$

任一项的系数为零时，另一项及其系数保持原值。两项均为零时，数学上得到零 functional，Riesz representer 为零，不能扩展近似空间。Robin condition 要求非零法向量、两项 coefficients 不同时为零等问题前提由构造者保证。一般 linear combination 可为零。

<a id="m9"></a>

## 9. Operator pairings 与 WeightedKernel

令行 functional 与列 functional 分别为 $\lambda_i=\sum_p a_{ip}\ell_{ip}$、$\mu_j=\sum_q b_{jq}m_{jq}$。这里 $\ell_{ip},m_{jq}$ 为给定 points 和 directions 等数据的基本 functionals。记 $G^{pq}_{ij}=\ell_{ip}^{(1)}m_{jq}^{(2)}K$。当展开中实际参与的各项均有定义时，由双线性，

$$
G_{ij}=\sum_{p,q}a_{ip}G^{pq}_{ij}b_{jq},\qquad
G=\sum_{p,q}\operatorname{diag}(a_{:p})G^{pq}\operatorname{diag}(b_{:q}).
$$

行系数只缩放行，列系数只缩放列。左右点列可以不同。对实对称 kernel，若两侧 functional 作用可交换，则有 $G_{\lambda,\mu}=G_{\mu,\lambda}^{\mathsf T}$。在[第 1 节](#m1)的前提下，同一 family of functionals 的 Gram matrix 对称且 positive semidefinite。Gram matrix 的 diagonal 也包含不同基本项之间的交叉项。

例如令 $L_i$ 在本例中表示第 $i$ 行的 collocation functional，取 $A_i=L_i+q_i\delta_{x_i}$，记 $V_i=\delta_{x_i}$、$Q=\operatorname{diag}(q)$，则

$$
G_{AA}=G_{LL}+QG_{VL}+G_{LV}Q+QG_{VV}Q.
$$

这些恒等式对整矩阵及其任意元素、行列或子块都成立。若各基本 functionals 与 kernel 不变，仅 $q$ 更新，则四个基本 pairing 块不变。公式不要求实际构造对角矩阵或存储完整 pairing 块。

### Linear differential operators 的统一表示

在固定求值点 $x$，将内置线性微分 functional 写成有限和

$$
L_x u=\sum_{\alpha}c_\alpha(x)\,\partial^\alpha u(x).
$$

以 $e_i$ 表示第 $i$ 个坐标单位向量。点值对应 $\alpha=0$，directional derivative $D_v$ 在 $e_i$ 上的系数为 $v_i$，Laplacian 在每个 $2e_i$ 上的系数均为 $1$。偏导 $\partial^\beta$ 仅在 $\beta$ 上有系数 $1$。线性组合逐点合并同一 multi-index 的系数。系数取求值点处的值，微分作用于 $u$。

按互不重叠的指标分解，令 $R$ 排除 $0,e_j,2e_j$。于是

$$
L=aI+b^\top\nabla+\sum_{j=1}^d q_j\partial_{jj}
  +\sum_{\alpha\in R}r_\alpha\partial^\alpha,\qquad
(a,b_j,q_j,r_\alpha)=(c_0,c_{e_j},c_{2e_j},c_\alpha).
$$

相同 multi-index 的系数只出现一次。$q=c\mathbf{1}$ 表示 $c\Delta$。显式的 $aI+b^\top\nabla+c\Delta$ 保留给定 direction 的长度。`partials` 以 multi-index 给出额外项，数学上等价的写法不要求走相同的求值路径。

先在光滑函数上合并系数，再判断所得算子在目标空间上是否有连续延拓。对非零 functional，令 $m(x)=\max\{|\alpha|:c_\alpha(x)\ne0\}$。Symmetric collocation 按各点的 $m(x)$ 检查微分阶数。零算子不需要导数，其零 self-pairing 不能提供有效的新方向。

例如 $I+\Delta-\Delta=I$，一维还有 $I+\Delta-\partial_{11}=I$。它们在正尺度 Matérn 3/2 上的合并结果是连续的点值 functional。这一结论只需点值的连续性。若允许合并抵消项，可直接按点值求值。按原式求值时仍需各活跃基本 pairing 有定义且可算，判阶通过不保证求值成功。若留下 $\varepsilon\Delta$ 且 $\varepsilon\ne0$，无论系数多小，仍要求二阶 functional。[第 5 节](#m5) 中 weight 零点处的降阶依赖额外的数学条件。

**按实际输入判阶。** 一维取 `Operator(value=1, laplacian=1, partials={(2,): b})`。二阶系数是 $1+b$。取 $b=-1$ 时精确抵消。取 $b=-1+2^{-53}$ 时，binary64 可精确表示 $b$ 和合并结果 $2^{-53}$。后者仍为二阶，正尺度 Matérn 3/2 的 symmetric collocation 不允许使用。判阶不以容差抹去小量。

若另一侧 functional $M_y$ 的系数为 $d_\beta(y)$，在所需 pairing 存在时，

$$
L_x M_y K(x,y)
=\sum_{\alpha,\beta} c_\alpha(x)d_\beta(y)
  \partial_x^\alpha\partial_y^\beta K(x,y).
$$

该式给出内置 pairing 的数学参照。合并后的阶数用于数学适用性检查。判阶时的合并不改写求值输入。内置 kernel 可合并重叠贡献，custom kernel 默认按显式表达求值。两者都可跳过原本为零的项。

两侧的 value、gradient、Laplacian 组成九种有序 pairings。每个 direct formula 包含两侧全部 coefficients，缺失时可将该 pairing 两侧完整展开为 partial derivatives。只有所有活跃项都有定义且可算，展开才给出该 pairing 的值。显式 `partials` 按给定 multi-index 求值。

例如在二维，$M\Delta-M\partial_{11}+(1-M)\partial_{22}=\partial_{22}$。取 $K(x,y)=\exp(-\|x-y\|^2)$ 和两点 $(0,0),(1,0)$。两侧均施加这一 functional 时，因第二坐标差为零，$\partial_{x_2}^2\partial_{y_2}^2 K=12K$。self-pairing 为 $12$，交叉 pairing 为 $12/e$，均与 $M$ 无关。

### 等价的一阶 functional

在同一求值点，令 $e_j$ 为第 $j$ 个坐标单位向量。由 $D_v u=v\cdot\nabla u$，

$$
\sum_p \alpha_p D_{v_p}u+\sum_j \beta_j\partial_j u
=\left(\sum_p \alpha_p v_p+\sum_j \beta_j e_j\right)\cdot\nabla u.
$$

例如 $M=2^{26}$ 时，$M(D_{(1,1/M)}-\partial_1)=\partial_2$。对 $K(x,y)=\exp(-\|x-y\|^2)$ 和两点 $(0,0),(1,0)$，两侧均施加该 functional，因 $\partial_{x_2}\partial_{y_2}K=(2-4(x_2-y_2)^2)K$，self-pairing 为 $2$，交叉 pairing 为 $2/e$。

对上例，若基本 pairing 值分别带有误差 $\delta_{pq}$，则即使外层求和精确，逐项 pairing 仍引入 $\sum_{p,q}a_p b_q\delta_{pq}$ 的误差。两侧系数的绝对值均为 $M$，相应误差项可能被放大 $M^2$ 倍。先合并梯度系数时，$M=2^{26}$ 和 $1/M$ 在 binary64 中均可精确表示，$M(1,1/M)-M(1,0)=(0,1)$ 也可精确算出。这一化简消除了该放大因素。

若同一行还含 $\tfrac14\partial_{11}$，则一阶部分仍等于 $\partial_2$。两点均施加 $L=\partial_2+\tfrac14\partial_{11}$ 时，第二坐标差为零，含单次 $\partial_2$ 的交叉项消失。$\partial_{x_1}^2\partial_{y_1}^2 K$ 在重合点为 $12$，在上述异点为 $-20/e$。因此 $G_{11}=G_{22}=2+12/16=11/4$，$G_{12}=G_{21}=(2-20/16)/e=3/(4e)$。

该恒等式也适用于直接定义的 feature kernel。令 $\Phi(x)=(1,x_1,5x_2/4)$，$K(x,y)=\Phi(x)^\top\Phi(y)$。原点处 $\partial_2\Phi=(0,0,5/4)$，self-pairing 为 $25/16$。单个 target value 为 $1$ 时系数为 $16/25$，所得函数就是 $x_2$。可用单独的 $\partial_2$ 求值检查斜率，避免训练与核验共享同一个 pairing 错误。再令 $w(x)=1+x_2$，则 $\partial_2(w\Phi)(0)=(1,0,5/4)$，self-pairing 为 $41/16$，对已化简的 $\partial_2$ 无需 $\partial_1w$。

### Radial kernel 的纯二阶 pairing

记 $Q_q=\sum_i q_i\partial_{ii}$，两侧系数 $q,p$ 分别固定在行、列求值点。对 radial kernel $K(x,y)=\phi(\|x-y\|^2/2)$，在所需导数存在时，用[缩放径向导数因子](#m6)计算。令 $u=(x-y)/\|x-y\|$，$S_q=\sum_i q_i$，$T_q=\sum_i q_i u_i^2$，$\odot$ 表示逐分量乘法。对异点有

$$
\begin{aligned}
Q_q^x K &= S_q F_{2,1}+T_q F_{2,2},\\
Q_q^x Q_p^y K
&=(S_q S_p+2q^\top p)F_{4,2}\\
&\quad+(S_q T_p+S_p T_q+4T_{q\odot p})F_{4,3}
 +T_q T_p F_{4,4}.
\end{aligned}
$$

两式分别由二阶和四阶空间偏导逐项收缩得到，每个点对的坐标求和量随维度线性增长。重合点直接用解析极限。取 $q=p=\mathbf 1$，双侧公式化为 $d(d+2)F_{4,2}+2(d+2)F_{4,3}+F_{4,4}$。取 $q=e_i,p=e_j$，则为 $\partial_{x_i}^2\partial_{y_j}^2 K$。

### WeightedKernel 的 product rule

令 $K_w(x,y)=w(x)K(x,y)w(y)$。对于两侧已定义的线性微分 functional，记 $\lambda^w(u)=\lambda(wu)$、$\mu^w(u)=\mu(wu)$，则

$$
\lambda^{(1)}\mu^{(2)}K_w=(\lambda^w)^{(1)}(\mu^w)^{(2)}K.
$$

WeightedKernel 分别对两侧应用 $T_w(L)u=L(wu)$，保留显式 operator 结构，再在 base kernel 上计算相应的 pairing。$D^0w=w$，每个 $D^\alpha w$ 与该侧 points 逐行对应。对 multi-index $\alpha$，在所需导数存在时，

$$
D^\alpha(wu)=\sum_{\rho\le\alpha}\binom{\alpha}{\rho}
(D^{\alpha-\rho}w)D^\rho u.
$$

将 product rule 代入本节的统一表示，得到作用在 base kernel 一侧的新系数

$$
L(wu)=\sum_\beta\widetilde c_\beta\,\partial^\beta u,\qquad
\widetilde c_\beta(x)=\sum_{\alpha\ge\beta}c_\alpha(x)
  \binom{\alpha}{\beta}\partial^{\alpha-\beta}w(x).
$$

其中 $\alpha\ge\beta$ 按分量比较。为确定合并后的系数，仍须取得计算该系数所需的 weight 导数。只有已知某项系数为零时，才能省去该项后续不再需要的运算。已知 derivative 为零与缺少该 derivative 的公式含义不同。

对 $L=aI+b^\top\nabla+Q_q$，变换后的系数仍具有相同结构

$$
\widetilde a=aw+b^\top\nabla w+\sum_i q_i\partial_{ii}w,\qquad
\widetilde b=wb+2q\odot\nabla w,\qquad
\widetilde q=wq .
$$

若另有混合二阶或高阶项，将它们按上面的 multi-index 公式展开，再合并到对应系数。例如 $r_{(1,1)}\partial_{12}(wu)$ 对点值的贡献为 $r_{(1,1)}\partial_{12}w$，对两个一阶系数的贡献分别为 $r_{(1,1)}\partial_2 w$ 和 $r_{(1,1)}\partial_1 w$，混合二阶系数为 $w r_{(1,1)}$。

对已有 functional 组合 $Lu=a u+b\cdot\nabla u+c\Delta u$，取 $q=c\mathbf{1}$ 即得

$$
L(wu)=\underbrace{(aw+b\cdot\nabla w+c\Delta w)}_{\tilde a}u
+\underbrace{(wb+2c\nabla w)}_{\tilde b}\cdot\nabla u
+\underbrace{cw}_{\tilde c}\Delta u.
$$

例如 $L=I-\Delta$ 时，$(\tilde a,\tilde b,\tilde c)=(w-\Delta w,-2\nabla w,-w)$。两侧各有点值、directional derivative、Laplacian 至多三项，两侧 pairing 至多九项。$\tilde b$ 保留长度，允许为零。公式不涉及除以 $w$，因此在 $w=0$ 的边界点仍须保留相应的 weight 导数项。

一维取 $w(x)=x$、$t=2^{-30}$ 和 $L_t f=t^{-2}f(t)-t^{-1}f'(t)$，则 $L_t(wu)=-u'(t)$。对 base kernel $K(x,y)=\exp(-(x-y)^2)$，该 functional 在 $K_w$ 上的 self-pairing 为 $\partial_x\partial_y K(t,t)=2$。同一块内另一行只取点值时，这一恒等式仍成立。

一维取 $w(x)=1+x$，$L=\partial_x$，则 $L(wu)(0)=u(0)+u'(0)$。取 base kernel $K(x,y)=1+(1+|x-y|)e^{-|x-y|}$，原点的 $K=2$、$K_x=K_y=0$、$K_{xy}=1$。因此 weighted kernel 的原点混合导数为 $2+1=3$。若去掉 base kernel 的常数项，正阶导数不变，混合 pairing 值降为 $2$。两例可检验正阶 functional 中所用的零阶 kernel value 是否正确。

以上恒等式仅要求用到的项有定义。例如 $L=D_{e_1}$ 仅需 $w$ 和 $\partial_1 w$，不要求其他坐标的 weight 偏导。记 $T_w(L)u=L(wu)$。在所需导数存在时，$T_1(L)=L$，$T_{w_2}(T_{w_1}(L))u=L(w_1w_2u)$。例如 $w(x)=1+x_1$、$L=\partial_{12}-\partial_2$，在原点有 $T_w(L)=\partial_{12}$，因为两项产生的 $\partial_2$ 恰好抵消。常数 weight $1$ 下，两侧同取一阶偏导时仅需 base kernel 相应的混合偏导。

<a id="m10"></a>

## 10. Kernel matrix 与独立求值

以第 9 节的 $G\in\mathbb R^{N\times M}$ 为共同定义。完整矩阵、blocks、指定列和 diagonal 都应在相同的行列顺序和逐点 coefficients 下与对应的矩阵元素一致。零阶 derivative $D_x^0D_y^0K(x,y)=K(x,y)$ 在所有路径上均取实际定义的 kernel value。覆写点值后，正阶 derivatives 须另有数学依据。下列分项和式沿用第 9 节的前提，实际采用的逐项 pairing 均须有定义。

**Cross diagonal** 取 $N=M$，允许行、列点列及两侧的 functionals 不同。逐点 pairing 给出

$$
d_i=G_{ii}=\sum_{p,q}a_{ip}G^{pq}_{ii}b_{iq}.
$$

当两侧 functional 在同一 RKHS 中均有 Riesz representer 时，$d_i$ 是两个 Riesz representers 的内积。相同 functional 给出 squared norm，不同 functional 的内积可以为负。独立求值仅要求实际 pairing 有定义，不能仅凭可求值就认定存在两个 Riesz representers。Condition normalization 只使用训练 functionals 的正 self-pairings。

**Matrix-vector product。** 对 $v\in\mathbb R^M$，结果 $u\in\mathbb R^N$ 满足

$$
u_i=\sum_{j=1}^M G_{ij}v_j
=\sum_{p,q}a_{ip}\sum_{j=1}^M G^{pq}_{ij}(b_{jq}v_j).
$$

分块求值时，行系数随行 functional 取用，列系数及向量分量随列 functional 取用。分块方式不改变上述数学定义。

### 独立的 kernel expansion

给定 kernel、points $(x_k)_{k=1}^n$、对应的 operators $L_k$ 和原始尺度的 kernel coefficients $c_k$。取 $\lambda_k=\delta_{x_k}\circ L_k$，省略 operator 时取 $L_k=I$。定义

$$
v_k(z)=\lambda_k^{(2)}K(z,\cdot),\qquad
s(z)=\sum_{k=1}^n c_k v_k(z),\qquad
\mu_i(s)=\sum_{k=1}^n c_k\,\mu_i^{(1)}\lambda_k^{(2)}K,
\quad \mu_i=\delta_{z_i}\circ M_i.
$$

Evaluation points 在第一侧，expansion 所用 points 在第二侧。$M_i=I$ 时得到 function values。若两侧均有 Riesz representers，同一 family 以相同顺序配对得到 Gram matrix，两侧分别给定时得到 cross-Gram matrix，无论矩阵是否为方阵。仅为计算有限和，只要求本次所需的 pairings 有定义，无须 target values、Gram solve 或线性无关性。此时 $v_k$ 表示相应的列函数，只有满足[第 1 节](#m1)的前提才称为 Riesz representer。非空请求覆盖全部列，包括 $c_k=0$ 的列。空的点值请求不需要 pairing。

多组时按 group order 和组内行序拼接得到 global indices。同一 permutation 同步作用于 points、operators 与 coefficients 保持有限和不变。Solver 可将 selection order 按原 group order 分组，组内保持 selection order。对 retained model，interpolation 的 prediction 为 $K(Z,X_J)c$，collocation 的 prediction 为上述 $M_i=I$ 的分组求和。两者分别与独立的 kernel expansion 等价。

<a id="m11"></a>

## 11. Condition normalization

仅 collocation 提供 condition normalization，默认关闭时直接使用原始数据。开启时要求所有 normalization factors $s_i=\sqrt{G_{ii}}=\|\lambda_i\|_{\mathcal H_K^*}$ 有限且严格为正。令 $S=\operatorname{diag}(s_i)$，将每条 condition 两侧同时除以 $s_i$，得到

$$
\widehat\lambda_i=\lambda_i/s_i,\qquad
\widehat y=S^{-1}y,\qquad
\widehat G=S^{-1}GS^{-1},\qquad
\widehat G_{ii}=1.
$$

$s_i$ 固定，Gram–Schmidt 所用的 power 随 $I$ 变化。Preselection、selection、递推、stopping 和 model selection 全部使用同一求解尺度。交付时按[第 3 节](#m3)将 $\widehat c_k$ 还原为原始尺度的 kernel coefficient $c_k=\widehat c_k/s_{i_k}$。

### 固定 prefix 下的关系

在精确算术下，固定相同的独立 selected functionals 和顺序。正比例 scaling 保持空间和 conditions 的解集不变，故 $s_I$ 不变。由 residual 与 power 的定义，

$$
\widehat r_I(i)=r_I(i)/s_i,\qquad \widehat P_I(i)=P_I(i)/s_i.
$$

Orthogonalization 后的 Riesz representer 与其 norm 同除以 $s_i$，故 Newton basis functions 和 Newton coefficients 不变，$B$ 的第 $i$ 行除以 $s_i$。无 floor 时，在定义域内有限 $\beta$ 的 score 除以 $s_i$，$f/P$ 的 score 不变。启用 floor 后须在实际求解尺度上应用。开启和关闭 normalization 可以产生不同的 greedy path、terminal iteration 和 retained model。

对任意非零实数 $\alpha_i$，将原 condition 两侧同乘 $\alpha_i$，则 $s_i'=|\alpha_i|s_i$。开启 normalization 后，$\widehat\lambda_i,\widehat y_i$ 同乘 $\operatorname{sign}(\alpha_i)$。因此在同一 prefix 上，近似函数、absolute residual 和 power 不变。若 selection 和 model selection 仅依赖这些不变量及固定的并列规则，则由逐步归纳得到相同的选择与停止结果。若第 $k$ 个 selected functional 改变符号，相应 Newton basis function 和 Newton coefficient 同时变号，乘积不变。无论是按 `coefficient` 比较的 `best_score` 还是读取带符号数据的 custom rule，选择结果都可能改变。浮点下舍入、极端尺度和近并列均可能影响实际路径。

### Metrics 的尺度

对给定求解尺度，三项 metrics 为

$$
H(r,P)=\left(\frac{\|r\|_2}{\sqrt N},\ \|r\|_\infty,\ \|P\|_\infty\right).
$$

空集时原始尺度的输入为 $r_\varnothing=y$、$P_\varnothing(i)=\sqrt{G_{ii}}$，normalized scale 的输入为 $S^{-1}y,\mathbf1$。零近似可以作为分析起点。每个成功的 greedy step 只记录求解尺度的 metrics。若另行分析某个模型，须先逐行换算再聚合，两种尺度下最大值可能来自不同的行。可按组分别考察 PDE residual 和 boundary residual。Condition normalization 不根据各组 residual 自适应设定权重。
