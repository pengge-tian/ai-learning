# -*- coding: utf-8 -*-
"""
R2：岭回归与偏差-方差（阶段 1 · 第 3 周）

R1 里是 2 个特征、200 个样本，模型怎么都不至于过拟合。
这次倒过来：**9 个特征，只有 20 个训练样本**。

    特征 = x, x², x³, ..., x⁹     （由 1 个自变量 x 造出来的 9 个）
    真实规律 = sin(x) + 噪声

9 个参数去拟合 20 个点，普通最小二乘会把噪声一起记下来：
训练误差小得好看，测试误差大得离谱。这就是过拟合。

正则化就是往损失里加一项"惩罚大系数"：

    岭回归(L2)：L(w) = ‖Xb·w − y‖² + λ‖w‖²

多出来的 λ‖w‖² 让"系数很大"这件事本身变贵，于是解被往原点拽。
正规方程只多一个 λI：

    (XbᵀXb + λI)·w = Xbᵀy

★ 但截距不惩罚。
  那列 1 对应的对角元必须置 0，否则模型为了躲惩罚会把截距也压小，
  整体拟合就系统性偏低。这是岭回归最常见的实现错误。

你要写：fit_ridge(X, y, lam)

验收四条（main 里已给定）：
    ① lam=0 时退化成 R1 的 fit_normal
    ② ‖w‖ 随 lam 单调不增
    ③ 测试误差的最小值出现在 lam > 0
    ④ 与 sklearn 的 Ridge 结果一致

注：这里损失用的是"平方和"而不是"平均"，跟 sklearn 的定义对齐，
    所以 sklearn 的 alpha 直接等于这里的 lam，不用换算。
    （R1 用平均是为了让梯度大小与 n 无关、学习率可复用；这里不做梯度下降，
      用平方和更省事。）
"""
import numpy as np


# ============================================================
# 0. 数据（给定）
# ============================================================
def add_bias(X):
    """(n,d) -> (n,d+1)，最后一列拼 1"""
    return np.hstack([X, np.ones((X.shape[0], 1))])


def make_data(n_train=20, n_test=200, noise=0.3, seed=0):
    """真实规律 sin(x)，特征用 x 的 1~9 次幂构造。

    返回 (Xtr, ytr, Xte, yte)，X 已经是"无偏置"的 9 列版本。
    """
    rng = np.random.default_rng(seed)
    x_tr = rng.uniform(-3.0, 3.0, n_train)
    x_te = rng.uniform(-3.0, 3.0, n_test)

    def feats(x):
        # vander(x, 10) 生成 [1, x, x², ..., x⁹]，把第 0 列（全 1）去掉
        return np.vander(x, 10, increasing=True)[:, 1:]

    y_tr = np.sin(x_tr) + rng.normal(scale=noise, size=n_train)
    y_te = np.sin(x_te) + rng.normal(scale=noise, size=n_test)
    return feats(x_tr), y_tr, feats(x_te), y_te


# ============================================================
# 1. 岭回归闭式解  <<< 你要写 >>>
# ============================================================
def fit_ridge(X, y, lam):
    """
    X : (n, 9)     不含偏置列
    y : (n,)
    lam : float    正则化强度，>= 0
    返回 w : (10,) [w1, ..., w9, b]

    要点：
      - 先 Xb = add_bias(X)，形状 (n, 10)
      - 方程： (XbᵀXb + P)·w = Xbᵀy
      - P 是 10×10 的对角矩阵：
            P[j, j] = lam     (j = 0..8，九个特征)
            P[9, 9] = 0       ← 截距不惩罚
      - 还是用 np.linalg.solve，别用 inv

    形状自查：(10,10) 解 (10,) → (10,)

    lam=0 时 P 全是 0，方程退化成 R1 的正规方程，必须先过这一关。
    """
    Xb = add_bias(X)
    P=np.diag([lam,lam,lam,lam,lam,lam,lam,lam,lam,0])
    w=np.linalg.solve(Xb.T @ Xb + P,Xb.T @ y)
    return w
    


# ============================================================
# 2. 评估（给定）
# ============================================================
def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def check(name, cond, detail=""):
    print(("PASS | " if cond else "FAIL | ") + name + (f"    {detail}" if detail else ""))
    return cond


# ============================================================
# 3. 主程序（给定）
# ============================================================
LAMS = [0, 0.01, 0.1, 1, 10, 100, 1000]


def main():
    Xtr, ytr, Xte, yte = make_data()
    print(f"训练 {Xtr.shape[0]} 个样本 / 测试 {Xte.shape[0]} 个样本，{Xtr.shape[1]} 个特征")
    print(f"特征 = x, x², ..., x⁹ ;  真实规律 = sin(x) + 噪声(σ=0.3)\n")

    Xb = add_bias(Xtr)
    print(f"cond(XbᵀXb) = {np.linalg.cond(Xb.T @ Xb):.2e}"
          f"    （列尺度从 3 跨到 {np.abs(Xtr[:, -1]).max():.0f}，所以很病态）\n")

    # ---------- λ 扫描 ----------
    print(f"{'λ':>7}  {'‖w‖':>7}  {'训练 MSE':>10}  {'测试 MSE':>10}")
    print("-" * 44)
    ws, tr_mses, te_mses = [], [], []
    try:
        for lam in LAMS:
            w = fit_ridge(Xtr, ytr, lam)
            ws.append(w)
            tr_mses.append(mse(ytr, add_bias(Xtr) @ w))
            te_mses.append(mse(yte, add_bias(Xte) @ w))
    except NotImplementedError as e:
        print(f"  {e}")
        return

    best = int(np.argmin(te_mses))
    for i, lam in enumerate(LAMS):
        mark = "   ← 最好" if i == best else ""
        print(f"{lam:>7g}  {np.linalg.norm(ws[i]):>7.3f}  "
              f"{tr_mses[i]:>10.5f}  {te_mses[i]:>10.5f}{mark}")

    print()

    # ---------- 验收 ----------
    ok = []

    # ① lam=0 必须等于最小二乘
    w_ols, *_ = np.linalg.lstsq(add_bias(Xtr), ytr, rcond=None)
    ok.append(check("λ=0 退化为最小二乘", np.allclose(ws[0], w_ols, atol=1e-6),
                    f"最大差 {np.abs(ws[0] - w_ols).max():.2e}"))

    # ② ‖w‖ 单调不增
    norms = [np.linalg.norm(w) for w in ws]
    mono = all(norms[i] >= norms[i + 1] - 1e-12 for i in range(len(norms) - 1))
    ok.append(check("‖w‖ 随 λ 单调不增", mono, "  ".join(f"{v:.3f}" for v in norms)))

    # ③ 测试误差的最小值不在 λ=0
    best = int(np.argmin(te_mses))
    ok.append(check("测试误差最小值在 λ>0", best > 0,
                    f"λ={LAMS[best]:g} 时 {te_mses[best]:.5f}，λ=0 时 {te_mses[0]:.5f}"))

    # ④ 与 sklearn 对照
    try:
        from sklearn.linear_model import Ridge
        lam = 10.0
        r = Ridge(alpha=lam, fit_intercept=True).fit(Xtr, ytr)
        w_sk = np.r_[r.coef_, r.intercept_]
        ok.append(check("与 sklearn Ridge 一致", np.allclose(fit_ridge(Xtr, ytr, lam), w_sk, atol=1e-10),
                        f"λ={lam:g}，alpha={lam:g}"))
    except ImportError:
        print("跳过 sklearn 对照（未安装）")

    if all(ok):
        print("\n" + "-" * 44)
        print(f"训练 MSE：{tr_mses[0]:.5f} → {tr_mses[best]:.5f}"
              f"   变差 {tr_mses[best] / tr_mses[0]:.1f} 倍")
        print(f"测试 MSE：{te_mses[0]:.5f} → {te_mses[best]:.5f}"
              f"   变好 {te_mses[0] / te_mses[best]:.1f} 倍")
        print("\n训练误差变差是付出的代价（偏差变大），")
        print("测试误差变好是换来的收益（方差变小）——这就是偏差-方差权衡。")
        print("\nR2 完成。")
    else:
        print("\n还没全过，看上面哪一项 FAIL。")


if __name__ == "__main__":
    main()
