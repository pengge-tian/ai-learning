# -*- coding: utf-8 -*-
"""
R3：LASSO 与稀疏性（阶段 1 · 第 3 周）

R2 的岭回归把系数"压小"，但永远压不到 0。
回去看 R2 那张表：λ=1000 时 ‖w‖ 已经降到 0.154，可九个系数一个都不是 0。

这次换成 L1 惩罚：

    L(w) = ‖Xb·w − y‖² + λ·‖w‖₁        ‖w‖₁ = Σⱼ|wⱼ|

只多了一个绝对值，却带来两件根本不同的事：

  ① 绝对值在 0 处没有导数 —— 正规方程立刻失效，梯度下降也卡在次梯度上
  ② 它的等值线是菱形（带尖角）—— 最优解很容易恰好落在角上，
     也就是某些坐标正好等于 0

第 ② 点是 L2 做不到的事，也是 LASSO 能用来**自动选特征**的原因。

=== 怎么解：坐标下降 ===

闭式解没有，但有个巧办法：一次只调一个系数，其余九个冻住。
此时问题退化成一维：

    L(wⱼ) = ‖rⱼ − Xbⱼ·wⱼ‖² + λ·|wⱼ| + 常数

（rⱼ 叫"部分残差"：用其余九个系数算出来的残差，不含第 j 列的贡献）

一维问题能精确求解，答案是软阈值（soft-thresholding）：

    wⱼ = soft(ρⱼ, λ/2) / cⱼ

其中   cⱼ = ‖Xbⱼ‖²        这一列的平方长度
       ρⱼ = Xbⱼᵀ·rⱼ        这一列与部分残差的内积

而 soft 是：

    soft(z, γ) = sign(z) · max(|z| − γ, 0)

形状就是"把 |z| 往零的方向推 γ，推过头就停在 0"。
那个 max(..., 0) 就是"恰好等于 0"的全部来源。

★ 截距不惩罚（和 R2 一样的规矩）：第 d 列（那列 1）的 γ 取 0。

你要写两个函数：
    soft_threshold(z, gamma)      三行
    fit_lasso(X, y, lam)          坐标下降主循环

=== 验收（main 里已给定） ===
    ① nnz 随 λ 单调不增，且最大 λ 时能掉到 1
    ② 被压掉的系数是"恰好 0"，不是"很小"
    ③ 同样的 λ 下 L2 的 nnz 恒为 9 —— 一个都压不掉
    ④ 与 sklearn 的 Lasso 一致

注：损失用平方和，和 R2 一致。sklearn 的 Lasso 最小化
    (1/2n)‖·‖² + alpha‖w‖₁，两边乘 2n 得 alpha = λ/(2n)。
"""
import numpy as np


# ============================================================
# 0. 数据（给定）
# ============================================================
def make_data(n_train=20, n_test=200, noise=0.3, seed=0):
    """同 R2：真实规律 sin(x)，特征用 x 的 1~9 次幂构造。

    返回 (Xtr, ytr, Xte, yte)，X 是未标准化的 9 列。
    """
    rng = np.random.default_rng(seed)
    x_tr = rng.uniform(-3.0, 3.0, n_train)
    x_te = rng.uniform(-3.0, 3.0, n_test)

    def feats(x):
        return np.vander(x, 10, increasing=True)[:, 1:]

    y_tr = np.sin(x_tr) + rng.normal(scale=noise, size=n_train)
    y_te = np.sin(x_te) + rng.normal(scale=noise, size=n_test)
    return feats(x_tr), y_tr, feats(x_te), y_te


def standardize(Xtr, Xte):
    """按训练集的均值/标准差标准化。

    测试集必须用**训练集算出来的** mu/sd，不能自己再算一遍 ——
    否则就是把测试集的信息泄漏进训练过程了。这是最常见的低级错误之一。
    """
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def add_bias(X):
    return np.hstack([X, np.ones((X.shape[0], 1))])


# ============================================================
# 1. 软阈值  <<< 你要写 >>>
# ============================================================
def soft_threshold(z, gamma):
    """
    z     : 标量
    gamma : 标量，>= 0
    返回  : 标量

    soft(z, γ) = sign(z) · max(|z| − γ, 0)

    三点要求：
      - |z| <= γ 时返回 0（这是稀疏性的源头）
      - z > γ 时返回 z − γ
      - z < −γ 时返回 z + γ

    别写成 if/else 三个分支也行，但用 np.sign + np.maximum 两行更短。
    """
    a=np.sign(z)
    b=a*np.maximum(np.abs(z)-gamma,0)
    return b


# ============================================================
# 2. 坐标下降  <<< 你要写 >>>
# ============================================================
def fit_lasso(X, y, lam, sweeps=2000):
    """
    X : (n, 9)     已经标准化过，不含偏置列
    y : (n,)
    lam : float    正则化强度，>= 0
    sweeps : int   扫多少轮，每轮把 10 个坐标各更新一次
    返回 w : (10,) [w1, ..., w9, b]

    结构：

        Xb = add_bias(X)                 # (n,10)
        d  = Xb.shape[1]
        w  = np.zeros(d)
        c  = (Xb ** 2).sum(axis=0)       # (10,) 每列的平方长度，循环外算一次
        r  = y - Xb @ w                  # (n,)  当前残差，初始就是 y

        for sweep in range(sweeps):
            for j in range(d):
                # ① 把第 j 列"之前贡献的"加回残差，得到部分残差
                rho = Xb[:, j] @ r + c[j] * w[j]
                # ② 软阈值，再除以列长
                gamma = lam / 2 if j < d - 1 else 0.0     # 截距不惩罚
                new = soft_threshold(rho, gamma) / c[j]
                # ③ 把 w[j] 的变化同步到残差
                r = r + Xb[:, j] * (w[j] - new)
                w[j] = new

        return w

    想清楚三件事再下手：
      - 为什么要"加回 c[j]*w[j]"再算 rho？（提示：r 里已经减掉了第 j 列的贡献）
      - 为什么 gamma 不用乘 c[j]？（提示：看上面 wⱼ 的式子）
      - 第 ③ 步为什么是 (w[j] - new) 而不是 (new - w[j])？（符号错了残差会越跑越歪）
    """
    Xb = add_bias(X)                 # (n,10)
    d  = Xb.shape[1]
    w  = np.zeros(d)
    c  = (Xb ** 2).sum(axis=0)       # (10,) 每列的平方长度，循环外算一次
    r  = y - Xb @ w                  # (n,)  当前残差，初始就是 y

    for sweep in range(sweeps):
        for j in range(d):
                # ① 把第 j 列"之前贡献的"加回残差，得到部分残差
            rho = Xb[:, j] @ r + c[j] * w[j]
                # ② 软阈值，再除以列长
            gamma = lam / 2 if j < d - 1 else 0.0     # 截距不惩罚
            new = soft_threshold(rho, gamma) / c[j]
                # ③ 把 w[j] 的变化同步到残差
            r = r + Xb[:, j] * (w[j] - new)
            w[j] = new

    return w    


# ============================================================
# 3. 岭回归（你在 R2 已经写过，这里封装成同接口用于对比）
# ============================================================
def fit_ridge(X, y, lam):
    Xb = add_bias(X)
    P = np.eye(Xb.shape[1]) * lam
    P[-1, -1] = 0.0
    return np.linalg.solve(Xb.T @ Xb + P, Xb.T @ y)


# ============================================================
# 4. 评估（给定）
# ============================================================
def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def check(name, cond, detail=""):
    print(("PASS | " if cond else "FAIL | ") + name + (f"    {detail}" if detail else ""))
    return cond


# ============================================================
# 5. 主程序（给定）
# ============================================================
LAMS = [0.1, 0.2, 0.5, 1, 2, 5, 10]


def main():
    Xtr, ytr, Xte, yte = make_data()
    Ztr, Zte = standardize(Xtr, Xte)
    Atr, Ate = add_bias(Ztr), add_bias(Zte)

    print(f"训练 {Xtr.shape[0]} / 测试 {Xte.shape[0]}，{Xtr.shape[1]} 个特征")
    print(f"特征 = x, x², ..., x⁹，已按训练集标准化；真实规律 = sin(x) + 噪声\n")

    # ---------- L1 ----------
    print(f"{'λ':>6}  {'nnz':>4}  {'训练 MSE':>9}  {'测试 MSE':>9}     非零位置")
    print("-" * 62)
    try:
        w1_list = []
        for lam in LAMS:
            w = fit_lasso(Ztr, ytr, lam)
            w1_list.append(w)
            nz = np.abs(w[:9]) > 1e-12
            pos = ",".join(str(i + 1) for i in np.where(nz)[0])
            print(f"{lam:>6g}  {nz.sum():>4}  "
                  f"{mse(ytr, Atr @ w):>9.5f}  {mse(yte, Ate @ w):>9.5f}     [{pos}]")
    except NotImplementedError as e:
        print(f"  {e}")
        return

    # ---------- L2 对照 ----------
    print(f"\n同一份数据，换成 L2 惩罚：")
    print(f"{'λ':>6}  {'nnz':>4}  {'训练 MSE':>9}  {'测试 MSE':>9}")
    print("-" * 40)
    w2_list = []
    for lam in LAMS:
        w = fit_ridge(Ztr, ytr, lam)
        w2_list.append(w)
        print(f"{lam:>6g}  {(np.abs(w[:9]) > 1e-12).sum():>4}  "
              f"{mse(ytr, Atr @ w):>9.5f}  {mse(yte, Ate @ w):>9.5f}")

    print()

    # ---------- 验收 ----------
    ok = []
    nnz = [(np.abs(w[:9]) > 1e-12).sum() for w in w1_list]

    mono = all(nnz[i] >= nnz[i + 1] for i in range(len(nnz) - 1))
    ok.append(check("① nnz 随 λ 单调不增", mono, "  ".join(map(str, nnz))))
    ok.append(check("   最大 λ 时 nnz 掉到 1", nnz[-1] == 1, f"λ={LAMS[-1]:g} 时 nnz={nnz[-1]}"))

    w_big = w1_list[-1]
    zeros = np.abs(w_big[:9])[np.abs(w_big[:9]) <= 1e-12]
    ok.append(check("② 被压掉的确实是 0（不是很小）", len(zeros) > 0 and zeros.max() < 1e-12,
                    f"{len(zeros)} 个系数的绝对值最大只有 {zeros.max() if len(zeros) else float('nan'):.1e}"))

    l2_nnz = [(np.abs(w[:9]) > 1e-12).sum() for w in w2_list]
    ok.append(check("③ L2 的 nnz 恒为 9", all(v == 9 for v in l2_nnz),
                    "  ".join(map(str, l2_nnz))))

    try:
        from sklearn.linear_model import Lasso
        lam = 1.0
        sk = Lasso(alpha=lam / (2 * Xtr.shape[0]), fit_intercept=True,
                   max_iter=200000, tol=1e-14).fit(Ztr, ytr)
        w_sk = np.r_[sk.coef_, sk.intercept_]
        ok.append(check("④ 与 sklearn Lasso 一致",
                        np.allclose(fit_lasso(Ztr, ytr, lam), w_sk, atol=1e-5),
                        f"λ={lam:g}，alpha={lam / (2 * Xtr.shape[0]):g}"))
    except ImportError:
        print("跳过 sklearn 对照（未安装）")

    # ---------- 结论 ----------
    if all(ok):
        i_best1 = int(np.argmin([mse(yte, Ate @ w) for w in w1_list]))
        i_best2 = int(np.argmin([mse(yte, Ate @ w) for w in w2_list]))
        print("\n" + "-" * 62)
        print(f"L1 最好：λ={LAMS[i_best1]:g}，测试 MSE = "
              f"{mse(yte, Ate @ w1_list[i_best1]):.4f}，用了 {nnz[i_best1]} 个特征")
        print(f"L2 最好：λ={LAMS[i_best2]:g}，测试 MSE = "
              f"{mse(yte, Ate @ w2_list[i_best2]):.4f}，用了 9 个特征")
        print(f"\nλ={LAMS[-1]:g} 时的系数对照（前 9 个）：")
        print(f"  L1 = {np.round(w_big[:9], 4)}")
        print(f"  L2 = {np.round(w2_list[-1][:9], 4)}")
        print("\nL2 的每个系数都被压小了，但没有一个变成 0 —— 特征一个都没被扔掉。")
        print("L1 的系数成片地变成 0 —— 它不是'缩小'模型，而是'挑'模型。")
        print("\n这是 R2 做不到的事：绝对值那个尖角把系数直接顶到了坐标轴上。")
        print("\nR3 完成。")
    else:
        print("\n还没全过，看上面哪一项 FAIL。")


if __name__ == "__main__":
    main()
