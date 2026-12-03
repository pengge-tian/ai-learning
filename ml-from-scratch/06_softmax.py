# -*- coding: utf-8 -*-
"""
R5：softmax 与多分类（阶段 1 · 第 4 周）

R4 做二分类：sigmoid 把一个分数变成"正类的概率"。
三分类怎么办？我们需要 K 个概率，而且它们加起来必须等于 1。

softmax 就是干这个的：

    Z = Xb·W            W 是 (3, K)，每一列是一个类别的打分
    P = softmax(Z)      K 个分数 → K 个概率，每行和为 1

    softmax(z)ₖ = exp(zₖ) / Σⱼ exp(zⱼ)

★ sigmoid 是它的特例。取 K=2、把第二个分数固定成 0：

    softmax([z, 0]) = [ exp(z)/(exp(z)+1),  1/(exp(z)+1) ]
                    = [ sigmoid(z),         1 − sigmoid(z) ]

  main 里会验这一条。所以你学的不是两个东西，是同一个东西的两种大小。
  （这也是为什么二分类不需要单独发明一套理论。）

损失还是交叉熵，只是从"两项里挑一项"变成"K 项里挑一项"：

    L = −(1/n)·Σᵢ log pᵢ(yᵢ)        pᵢ(yᵢ) = 第 i 个样本在"真实类别"上的概率

梯度还是那个形状：

    ∂L/∂W = (1/n)·Xbᵀ·(P − Y)       Y 是 one-hot 矩阵

**第三次见到它了**（线性回归 → 逻辑回归 → softmax 回归）。
形状不变，变的只是 P 怎么算出来的。这就是广义线性模型的统一结构。

=== 一个必须处理的数值问题 ===

exp 增长极快：exp(1000) = inf。只要某个 z 很大，Σexp 就溢出，softmax 变 nan。

标准解法——先减掉每行的最大值：

    Z = Z − Z.max(axis=1, keepdims=True)     最大值变成 0，exp ≤ 1，永不溢出

为什么结果不变？因为 softmax 对"整体平移"免疫：分子分母同时乘 e^(−c)，约掉。
（main 里会验这条平移不变性，你也会明白为什么减 max 是"最安全"的那种平移。）

你要写四个函数：
    softmax(Z)                      三行（含减 max）
    cross_entropy(P, y)             两行（含 clip）
    grad_softmax(Xb, Y, W)          两行
    fit_softmax(X, y, K, lr, epochs) 主循环

=== 验收（main 里已给定） ===
    ① softmax 每行和为 1，值域 (0,1)
    ② 平移不变性 softmax(z + c) == softmax(z)
    ③ 极端输入 z=[1000,1001,1002] 不溢出（这条强制你减 max）
    ④ sigmoid 就是 K=2 的 softmax
    ⑤ 手推梯度与数值差分一致
    ⑥ 与 sklearn 的预测完全一致
"""
import numpy as np


# ============================================================
# 0. 数据（给定）
# ============================================================
def make_data(n_per_class=200, seed=0):
    """三个高斯团，二维，线性可分但不完全可分。

    返回 (Xtr, ytr, Xte, yte)，y 是 0/1/2 的整数标签。
    """
    rng = np.random.default_rng(seed)
    centers = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    X = np.vstack([rng.normal(size=(n_per_class, 2)) + c for c in centers])
    y = np.repeat([0, 1, 2], n_per_class)

    idx = rng.permutation(len(y))
    k = int(len(y) * 2 / 3)
    tr, te = idx[:k], idx[k:]
    return X[tr], y[tr], X[te], y[te]


def add_bias(X):
    return np.hstack([X, np.ones((X.shape[0], 1))])


def one_hot(y, K):
    """整数标签 → one-hot 矩阵，(n,) -> (n,K)
    例：y=[0,2,1], K=3 → [[1,0,0],[0,0,1],[0,1,0]]"""
    return np.eye(K)[y]


# ============================================================
# 1. softmax  <<< 你要写 >>>
# ============================================================
def softmax(Z):
    """
    Z : (n, K)  每个样本对 K 个类别的原始打分
    返回 : (n, K)  每行是一个概率分布（和为 1）

    softmax(z)ₖ = exp(zₖ) / Σⱼ exp(zⱼ)

    三行：
        Z = Z - Z.max(axis=1, keepdims=True)   # 减 max，防溢出
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    注意 keepdims=True 不能省 —— 否则 (n,K) 减去的是 (n,)，
    numpy 会按最后一维广播，减错了轴，结果悄悄是错的（不报错！）。

    想清楚：如果忘了减 max，什么样的输入会让它变成 nan？
    （main 的第 ③ 条就是用这种输入逼你处理的）
    """
    Z = Z - Z.max(axis=1, keepdims=True)   # 减 max，防溢出
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


# ============================================================
# 2. 交叉熵  <<< 你要写 >>>
# ============================================================
def cross_entropy(P, y):
    """
    P : (n, K)  每行一个概率分布（softmax 的输出）
    y : (n,)    整数标签 0..K-1
    返回 : float，平均交叉熵

    L = −(1/n)·Σᵢ log P[i, yᵢ]

    关键在 P[i, yᵢ] —— 这叫"花式索引"（fancy indexing）：
    取出每一行中"真实类别那一列"的概率，得到一个 (n,) 数组。

        P[np.arange(len(y)), y]        → (n,)  每个样本在真实类上的概率

    然后 -np.mean(np.log(...))。

    和 R4 一样，必须 clip：某个样本可能给真实类 0 概率，
    log(0) = −inf，整个损失报废。clip 到 1e-12。

    想清楚：为什么二分类时这个式子会退化成
    −[y·log p + (1−y)·log(1−p)]？
    （K=2 时 one-hot 的"另一项"被 argmax 丢掉了，
      而二分类版是把两项都写出来加权 —— 数学上等价）
    """
    n=len(y)
    i=0
    total=0
    while i<n:
        p=np.clip(P[i, y[i]], 1e-12, None)
        total=total+np.log(p)
        i=i+1
    L=-(1/n)*total
    return L




# ============================================================
# 3. 梯度  <<< 你要写 >>>
# ============================================================
def grad_softmax(Xb, Y, W):
    """
    Xb : (n, 3)  已拼 bias 列
    Y  : (n, K)  one-hot 标签
    W  : (3, K)  参数
    返回 : (3, K) 平均梯度

        ∂L/∂W = (1/n)·Xbᵀ·(P − Y)     P = softmax(Xb·W)

    两行：先算 P，再算 Xbᵀ(P−Y)/n。

    这就是 R4 那个公式的矩阵版：二分类时 Y 是 (n,1)、P 是 (n,1)，
    现在是 (n,K)。形式完全没变。

    注意形状：(3,n) @ (n,K) → (3,K)，和 W 同形，才能直接相减。
    """
    n=Xb.shape[0]
    P = softmax(Xb @ W)
    return (1/n)*Xb.T @ (P-Y)


# ============================================================
# 4. 梯度下降  <<< 你要写 >>>
# ============================================================
def fit_softmax(X, y, K, lr=0.5, epochs=5000, verbose=False):
    """
    X : (n, 2)  不含 bias 列
    y : (n,)    整数标签
    K : int     类别数
    返回 W : (3, K)

    结构（和 R4 的 fit_logreg 几乎一样）：

        Xb = add_bias(X)          # (n,3)
        Y  = one_hot(y, K)        # (n,K)
        W  = np.zeros((Xb.shape[1], K))
        for epoch in range(epochs):
            W = W - lr * grad_softmax(Xb, Y, W)
            # verbose 时每 1000 轮打印一次交叉熵
        return W

    预测时：np.argmax(softmax(Xb @ W), axis=1) —— 取概率最大的那一类。
    """
    Xb = add_bias(X)          # (n,3)
    Y  = one_hot(y, K)        # (n,K)
    W  = np.zeros((Xb.shape[1], K))
    for epoch in range(epochs):
        W = W - lr * grad_softmax(Xb, Y, W)
            # verbose 时每 1000 轮打印一次交叉熵
    return W    


# ============================================================
# 5. 评估（给定）
# ============================================================
def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred, K):
    """(K,K) 矩阵，C[i,j] = 真实是 i、被判成 j 的个数（行=真实，列=预测）"""
    C = np.zeros((K, K), dtype=int)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        C[t, p] += 1
    return C


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def num_grad(Xb, Y, W, eps=1e-6):
    """中心差分，给手推梯度当标准答案（给定）"""
    g = np.zeros_like(W, dtype=float)
    for i in range(W.shape[0]):
        for k in range(W.shape[1]):
            Wp = W.astype(float).copy()
            Wm = W.astype(float).copy()
            Wp[i, k] += eps
            Wm[i, k] -= eps
            g[i, k] = (cross_entropy(softmax(Xb @ Wp), Y.argmax(axis=1))
                       - cross_entropy(softmax(Xb @ Wm), Y.argmax(axis=1))) / (2 * eps)
    return g


def check(name, cond, detail=""):
    print(("PASS | " if cond else "FAIL | ") + name + (f"    {detail}" if detail else ""))
    return cond


# ============================================================
# 6. 主程序（给定）
# ============================================================
def main():
    Xtr, ytr, Xte, yte = make_data()
    K = 3
    Atr, Ate = add_bias(Xtr), add_bias(Xte)
    print(f"训练 {len(ytr)} / 测试 {len(yte)}，2 个特征，{K} 分类")
    print(f"每类样本数：训练 {np.bincount(ytr).tolist()}，"
          f"测试 {np.bincount(yte).tolist()}\n")

    ok = []

    # ---------- ① 基本性质 ----------
    try:
        Z = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-5.0, 0.0, 5.0]])
        P = softmax(Z)
        ok.append(check("① 每行和为 1", np.allclose(P.sum(axis=1), 1.0),
                        f"最大偏差 {np.abs(P.sum(axis=1) - 1).max():.2e}"))
        ok.append(check("   值域在 (0,1) 内", bool(np.all((P > 0) & (P < 1)))))

        # ---------- ② 平移不变性 ----------
        c = 7.5
        ok.append(check("② 平移不变 softmax(z+c)=softmax(z)",
                        np.allclose(softmax(Z + c), P),
                        "这正是'减 max'合法的原因"))

        # ---------- ③ 极端输入 ----------
        Z_big = np.array([[1000.0, 1001.0, 1002.0]])
        P_big = softmax(Z_big)
        finite = bool(np.all(np.isfinite(P_big)))
        ok.append(check("③ 极端输入 z=[1000,1001,1002] 不溢出", finite,
                        f"{np.round(P_big[0], 6) if finite else 'nan'}"))
        ok.append(check("   且结果等于 softmax([0,1,2])",
                        finite and np.allclose(P_big, softmax(np.array([[0.0, 1.0, 2.0]])))))

        # ---------- ④ sigmoid 是 K=2 的 softmax ----------
        z = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
        Z2 = np.column_stack([z, np.zeros_like(z)])
        ok.append(check("④ sigmoid(z) == softmax([z,0]) 的第一列",
                        np.allclose(softmax(Z2)[:, 0], sigmoid(z)),
                        f"最大差 {np.abs(softmax(Z2)[:, 0] - sigmoid(z)).max():.2e}"))
    except NotImplementedError as ex:
        print(f"  {ex}")
        return

    # ---------- 交叉熵 ----------
    try:
        Yte = one_hot(yte, K)
        P_te = softmax(Ate @ np.array([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 0.5]]))
        ce = cross_entropy(P_te, yte)
        ok.append(check("   交叉熵是个有限正数", np.isfinite(ce) and ce > 0, f"{ce:.6f}"))

        ce_extreme = cross_entropy(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0, 1]))
        ok.append(check("   极端输入 P=0/1 不产生 inf/nan",
                        bool(np.isfinite(ce_extreme)), f"L = {ce_extreme:.4f}"))
    except NotImplementedError as ex:
        print(f"  {ex}")
        return

    # ---------- ⑤ 梯度校验 ----------
    try:
        rng = np.random.default_rng(2)
        W_test = rng.normal(size=(3, K))
        g_hand = grad_softmax(Atr, one_hot(ytr, K), W_test)
        g_num = num_grad(Atr, one_hot(ytr, K), W_test)
        err = float(np.abs(g_hand - g_num).max())
        rel = err / max(1e-12, float(np.abs(g_num).max()))
        ok.append(check("⑤ 手推梯度与数值差分一致", rel < 1e-6,
                        f"最大绝对差 {err:.2e}，相对 {rel:.2e}"))
    except NotImplementedError as ex:
        print(f"  {ex}")
        return

    # ---------- 训练 ----------
    print()
    try:
        W = fit_softmax(Xtr, ytr, K, verbose=True)
    except NotImplementedError as ex:
        print(f"  {ex}")
        return

    pred_tr = np.argmax(softmax(Atr @ W), axis=1)
    pred_te = np.argmax(softmax(Ate @ W), axis=1)
    acc_tr, acc_te = accuracy(ytr, pred_tr), accuracy(yte, pred_te)

    # ---------- ⑥ 与 sklearn 对照 ----------
    try:
        from sklearn.linear_model import LogisticRegression
        sk = LogisticRegression(C=1e6, max_iter=50000).fit(Xtr, ytr)
        agree = accuracy(sk.predict(Xte), pred_te)
        ok.append(check("⑥ 与 sklearn 预测完全一致", agree == 1.0,
                        f"测试集 {len(yte)} 个样本，一致率 {agree:.4f}"))
    except ImportError:
        print("跳过 sklearn 对照（未安装）")

    # ---------- 结论 ----------
    if all(ok):
        C = confusion_matrix(yte, pred_te, K)
        print("\n" + "-" * 56)
        print(f"训练准确率 {acc_tr:.4f}   测试准确率 {acc_te:.4f}\n")
        print("测试集混淆矩阵（行 = 真实，列 = 预测）")
        print("        pred0  pred1  pred2")
        for i in range(K):
            print(f"  true{i} " + "".join(f"{C[i, j]:>7}" for j in range(K)))
        print(f"\n对角线之和 {np.trace(C)} / {C.sum()} = 准确率 {(np.trace(C) / C.sum()):.4f}")

        # 每个类别的精确率/召回率
        print("\n各类别指标：")
        for i in range(K):
            tp = C[i, i]
            prec = tp / C[:, i].sum() if C[:, i].sum() else 0.0
            rec = tp / C[i, :].sum() if C[i, :].sum() else 0.0
            print(f"  类别 {i}: 精确率 {prec:.3f}   召回率 {rec:.3f}   样本数 {C[i, :].sum()}")

        print("\n注意：宏平均准确率掩盖了类别差异 —— 三个类的召回率并不相同。")
        print("这正是多分类比二分类麻烦的地方：一个数字不够用了。")
        print("\nR5 完成。")
    else:
        print("\n还没全过，看上面哪一项 FAIL。")


if __name__ == "__main__":
    main()
