# -*- coding: utf-8 -*-
"""
R4：逻辑回归 —— 从概率到分类（阶段 1 · 第 4 周）

前三题都是回归：输出一个实数。
这一题开始做分类：输出 0 还是 1。

关键的一步是"把线性输出变成概率"：

    z = Xb·w          线性分数（可以是任意实数）
    p = sigmoid(z)    压到 (0,1)，读作"属于正类的概率"

    sigmoid(z) = 1 / (1 + exp(−z))

然后损失不再是平方误差，而是交叉熵：

    L(w) = −(1/n)·Σᵢ [ yᵢ·log pᵢ + (1−yᵢ)·log(1−pᵢ) ]

★ 这个式子在 R1 的推导里你已经见过一次了。
  它就是"伯努利分布的负对数似然"——
  昨天你推的是"高斯分布的负对数似然 = 最小二乘"，
  今天换个分布，同一个动作再做一遍，损失就换了个名字：交叉熵。

梯度长得意外地干净：

    ∂L/∂w = (1/n)·Xbᵀ·(p − y)          形状 (3,)

和 R1 的 `(2/n)·Xbᵀ·(pred − y)` 几乎一模一样，只差那个 2。
不是巧合：线性回归是"高斯版的广义线性模型"，逻辑回归是"伯努利版的"，
梯度同形是这套数学结构决定的。

差别在于：**逻辑回归没有闭式解**。sigmoid 是非线性的，
正规方程那一套彻底失效，只剩梯度下降这一条路。
（这正是 R1 那道题结尾留的话：神经网络就只有这一条路。）

你要写四个函数：
    sigmoid(z)                     两行
    cross_entropy(p, y)            两行（含一个必须做的 clip）
    grad_logreg(Xb, y, w)          两行
    fit_logreg(X, y, lr, epochs)   主循环

=== 验收（main 里已给定） ===
    ① sigmoid 的三条性质
    ② 交叉熵与 sklearn 的 log_loss 完全一致
    ③ 手推梯度与数值差分一致（这是最能说明你推对了一条的检验）
    ④ 与 sklearn 的 LogisticRegression 系数一致
    ⑤ 测试准确率达到贝叶斯上限附近

注：数据里的 y 是"按概率抽"出来的（yᵢ ~ Bernoulli(pᵢ)），不是 pᵢ > 0.5 判的。
    所以就算把真参数告诉你，也不可能 100% 分对——数据自带不可消除的噪声。
    这个上限 main 里会算出来，你对比一下就知道自己的模型有没有到位。
"""
import numpy as np


# ============================================================
# 0. 数据（给定）
# ============================================================
def make_data(n=600, seed=0):
    """按真参数生成二分类数据，再随机划分训练/测试。

    返回 (Xtr, ytr, Xte, yte, p_te)
    p_te 是测试集样本的"真实正类概率"，用来算贝叶斯上限。
    """
    rng = np.random.default_rng(seed)
    w_true = np.array([3.0, -5.0, 0.5])

    X = rng.normal(size=(n, 2))
    Xb = np.hstack([X, np.ones((n, 1))])
    p = 1.0 / (1.0 + np.exp(-Xb @ w_true))
    y = (rng.random(n) < p).astype(int)

    idx = rng.permutation(n)
    k = int(n * 2 / 3)
    tr, te = idx[:k], idx[k:]
    return X[tr], y[tr], X[te], y[te], p[te]


def add_bias(X):
    return np.hstack([X, np.ones((X.shape[0], 1))])


# ============================================================
# 1. sigmoid  <<< 你要写 >>>
# ============================================================
def sigmoid(z):
    """
    z : 标量或任意形状的数组
    返回同形状，公式 1 / (1 + exp(−z))

    三条性质（main 里会逐条验）：
      - z = 0 时等于 0.5
      - 值域严格在 (0, 1) 内（在 z = ±20 这种极端值上也不越界）
      - 对称性：sigmoid(−z) = 1 − sigmoid(z)

    写法就一行：1.0 / (1.0 + np.exp(-z))
    （np.exp 对数组自动逐元素，不用写循环）

    两个数值边界，知道就行、不用处理：
      - |z| 超过约 745 时 np.exp(-z) 溢出成 inf，sigmoid 返回 0.0
      - |z| 超过约 37 时 1+exp(-z) 舍入成 1.0，sigmoid 返回恰好 1.0
        （double 只有 16 位有效数字，1 + 1e-17 就是 1）
    数学上值域是开区间 (0,1)，浮点上会在两端"贴死"。
    """
    return 1.0 / (1.0 + np.exp(-z))


# ============================================================
# 2. 交叉熵  <<< 你要写 >>>
# ============================================================
def cross_entropy(p, y):
    """
    p : (n,)  预测的正类概率，每个都在 (0,1)
    y : (n,)  真实标签，只有 0 和 1
    返回 : float，平均交叉熵

    L = −(1/n)·Σ[ yᵢ·log(pᵢ) + (1−yᵢ)·log(1−pᵢ) ]

    ★ 必须做的一件事：clip
      sigmoid 饱和时（|z| 很大）会给出恰好 1.0 或恰好 0.0。
      这时 log(0) = −inf，整个损失变成 inf 或 nan，训练直接废掉。
      所以在取 log 之前把 p 压到 [1e-12, 1−1e-12]：

          p = np.clip(p, 1e-12, 1 - 1e-12)

      这不是"为了好看"，是工程上必须做的。真实项目里忘了这一行，
      表现就是"训练跑了几百轮突然 nan"，而且极难定位。

    想清楚：为什么这个式子只"看"了对应那一项？
    （yᵢ=1 时后一项系数为 0，yᵢ=0 时前一项系数为 0 —— 它每次只惩罚"错的那一边"）
    """
    p = np.clip(p, 1e-12, 1 - 1e-12)  
    n = y.shape[0]
    L=-(1/n)*(y @ np.log(p)+(1-y) @ np.log(1-p))
    return L


# ============================================================
# 3. 梯度  <<< 你要写 >>>
# ============================================================
def grad_logreg(Xb, y, w):
    """
    Xb : (n, 3)  已经拼好 bias 列（注意：不是 X）
    y  : (n,)
    w  : (3,)
    返回 : (3,)  平均梯度

        ∂L/∂w = (1/n)·Xbᵀ·(p − y)      其中 p = sigmoid(Xb·w)

    两行就能写完：
        先算 p，再算 (1/n)·Xbᵀ·(p − y)

    这个式子自己推一遍（链式法则 + sigmoid 的导数 σ'(z) = σ(z)(1−σ(z))，
    那个 σ(1−σ) 恰好把分母里的 p(1−p) 约掉，所以结果才这么干净）。

    推不出来也没关系，main 里会用数值差分帮你验——
    差分给的是"真实答案"，你的解析梯度对不上就说明推错了。
    """
    p=sigmoid(Xb @ w)
    n=len(y)
    a= (1/n)*Xb.T @ (p-y)
    return a


# ============================================================
# 4. 梯度下降  <<< 你要写 >>>
# ============================================================
def fit_logreg(X, y, lr=0.5, epochs=5000, verbose=False):
    """
    X : (n, 2)  不含 bias 列
    y : (n,)
    lr : float
    epochs : int
    返回 w : (3,)  [w1, w2, b]

    结构和 R1 的 fit_gd 一模一样：

        Xb = add_bias(X)          # 循环外
        w  = np.zeros(3)          # 循环外
        for epoch in range(epochs):
            g = grad_logreg(Xb, y, w)
            w = w - lr * g
            # verbose 时每 1000 轮打印一次交叉熵
        return w

    唯一的区别：R1 里梯度是手写展开的，这里调你上面写的 grad_logreg。

    想清楚：为什么这里不能像 R1 一样一步算出闭式解？
    （不是"不好算"，是方程 p = sigmoid(Xb·w) 对 w 非线性，
      整理不出 XbᵀXb·w = Xbᵀy 那种形式）
    """
    Xb = add_bias(X)          
    w  = np.zeros(3)         
    for epoch in range(epochs):
        g = grad_logreg(Xb, y, w)
        w = w - lr * g
            
    return w
    


# ============================================================
# 5. 评估（给定）
# ============================================================
def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion(y_true, y_pred):
    """返回 (TP, FP, FN, TN) —— 只针对"正类=1"这一类"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    return tp, fp, fn, tn


def prf1(tp, fp, fn):
    """精确率、召回率、F1"""
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def num_grad(Xb, y, w, eps=1e-6):
    """中心差分，用来给手推梯度当标准答案（给定）"""
    g = np.zeros_like(w, dtype=float)
    for j in range(len(w)):
        wp, wm = w.astype(float).copy(), w.astype(float).copy()
        wp[j] += eps
        wm[j] -= eps
        g[j] = (cross_entropy(sigmoid(Xb @ wp), y)
                - cross_entropy(sigmoid(Xb @ wm), y)) / (2 * eps)
    return g


def check(name, cond, detail=""):
    print(("PASS | " if cond else "FAIL | ") + name + (f"    {detail}" if detail else ""))
    return cond


# ============================================================
# 6. 主程序（给定）
# ============================================================
def main():
    Xtr, ytr, Xte, yte, p_te = make_data()
    Atr, Ate = add_bias(Xtr), add_bias(Xte)
    print(f"训练 {len(ytr)} / 测试 {len(yte)}，2 个特征，二分类")
    print(f"真实参数 w = [3, -5, 0.5]（截距）；测试集正例比例 {yte.mean():.3f}\n")

    ok = []

    # ---------- ① sigmoid ----------
    try:
        z = np.array([-20.0, -5.0, -0.0, 0.0, 5.0, 20.0])
        s = sigmoid(z)
        e1 = abs(float(sigmoid(0.0)) - 0.5) < 1e-12
        e2 = bool(np.all((s > 0) & (s < 1)))
        e3 = bool(np.allclose(sigmoid(-z), 1 - s, atol=1e-12))
        ok.append(check("① sigmoid(0)=0.5", e1))
        ok.append(check("   值域在 (0,1) 内（含 z=±20）", e2))
        ok.append(check("   对称性 sigmoid(−z)=1−sigmoid(z)", e3))
    except NotImplementedError as ex:
        print(f"  {ex}")
        return

    # ---------- 交叉熵 ----------
    try:
        p_hat = sigmoid(Ate @ np.array([3.0, -5.0, 0.5]))
        ce = cross_entropy(p_hat, yte)
        try:
            from sklearn.metrics import log_loss
            ce_sk = log_loss(yte, p_hat)
            ok.append(check("② 交叉熵与 sklearn log_loss 一致",
                            abs(ce - ce_sk) < 1e-10, f"{ce:.6f} vs {ce_sk:.6f}"))
        except ImportError:
            ok.append(check("② 交叉熵是个有限正数", np.isfinite(ce) and ce > 0, f"{ce:.6f}"))

        # 把 p 逼到边界上，检验 clip 到底有没有做
        ce_extreme = cross_entropy(np.array([0.0, 1.0]), np.array([1, 0]))
        ok.append(check("   极端输入 p=0/1 不产生 inf/nan",
                        bool(np.isfinite(ce_extreme)), f"L = {ce_extreme:.4f}"))
    except NotImplementedError as ex:
        print(f"  {ex}")
        return

    # ---------- ③ 梯度校验 ----------
    try:
        rng = np.random.default_rng(1)
        w_test = rng.normal(size=3)
        g_hand = grad_logreg(Atr, ytr, w_test)
        g_num = num_grad(Atr, ytr, w_test)
        err = float(np.abs(g_hand - g_num).max())
        rel = err / max(1e-12, float(np.abs(g_num).max()))
        ok.append(check("③ 手推梯度与数值差分一致", rel < 1e-6,
                        f"最大绝对差 {err:.2e}，相对 {rel:.2e}"))
    except NotImplementedError as ex:
        print(f"  {ex}")
        return

    # ---------- 训练 ----------
    print()
    try:
        w = fit_logreg(Xtr, ytr, verbose=True)
    except NotImplementedError as ex:
        print(f"  {ex}")
        return
    print(f"\n拟合参数 w = {np.round(w, 4)}")

    # ---------- ④ 与 sklearn 对照 ----------
    try:
        from sklearn.linear_model import LogisticRegression
        sk = LogisticRegression(C=1e6, max_iter=50000).fit(Xtr, ytr)
        w_sk = np.r_[sk.coef_[0], sk.intercept_[0]]
        ok.append(check("④ 与 sklearn LogisticRegression 一致",
                        np.allclose(w, w_sk, atol=2e-3),
                        f"最大差 {np.abs(w - w_sk).max():.2e}（C=1e6 关掉正则）"))
    except ImportError:
        print("跳过 sklearn 对照（未安装）")

    # ---------- ⑤ 准确率 ----------
    pred_tr = (sigmoid(Atr @ w) > 0.5).astype(int)
    pred_te = (sigmoid(Ate @ w) > 0.5).astype(int)
    acc_tr, acc_te = accuracy(ytr, pred_tr), accuracy(yte, pred_te)
    bayes = float(np.mean(np.maximum(p_te, 1 - p_te)))

    ok.append(check("⑤ 测试准确率 >= 0.88", acc_te >= 0.88, f"{acc_te:.4f}"))

    # ---------- 结论 ----------
    if all(ok):
        tp, fp, fn, tn = confusion(yte, pred_te)
        prec, rec, f1 = prf1(tp, fp, fn)
        print("\n" + "-" * 58)
        print(f"训练准确率 {acc_tr:.4f}   测试准确率 {acc_te:.4f}")
        print(f"这份数据的天花板（贝叶斯上限） = {bayes:.4f}")
        print(f"  —— y 是按概率抽出来的，即使知道真参数也有约 "
              f"{(1 - bayes) * 100:.0f}% 的样本无法分对")
        print(f"\n测试集混淆矩阵（正类 = 1）")
        print(f"  TP={tp:>3}  FP={fp:>3}")
        print(f"  FN={fn:>3}  TN={tn:>3}")
        print(f"  精确率 {prec:.3f}   召回率 {rec:.3f}   F1 {f1:.3f}")
        print("\n注意准确率已经贴着天花板了 —— 剩下的错不是模型不够好，")
        print("而是那些样本本身就是掷硬币掷出来的。")
        print("\nR4 完成。")
    else:
        print("\n还没全过，看上面哪一项 FAIL。")


if __name__ == "__main__":
    main()
