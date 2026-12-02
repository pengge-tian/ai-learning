# -*- coding: utf-8 -*-
"""
R1：线性回归 —— 两种解法都要手写（阶段 1 · 第 3 周）

数据：y = 3*x1 - 2*x2 + 5 + 高斯噪声，2 个特征，200 个样本。

同一件事的两种解法：

  ① 正规方程（闭式解）
       一步算出，不需要调参。但要求 XᵀX 可逆。代价是 O(n·d² + d³)
       （n 样本、d 特征）：搭 XᵀX 要 n·d²，解方程要 d³。
       注意别记成 O(n³)——n 大而 d 小时它其实很快，真正撑不住的是
       d 大：d×d 矩阵内存先爆，而且 XᵀX 容易病态/不可逆。

  ② 梯度下降（迭代）
       一点点逼近，要调学习率、要跑很多轮。但能扩展到大数据、
       也能用在"没有闭式解"的模型上（神经网络就只有这一条路）。

M1 里你已经手推过梯度下降，这次把它用在最简单的问题上，
看清它到底在优化什么。

你要填两个函数：fit_normal() 和 fit_gd()。
两者都应该和 numpy 的最小二乘参考解对得上。

注：参考解用 np.linalg.lstsq，不是 sklearn——这不是环境限制（本机 sklearn
    1.9.1 实测可正常导入，Smart App Control 已是关闭状态），而是因为 lstsq
    就是最小二乘本身；LinearRegression 只是在这之上多包了一层，拿 lstsq 当
    标准答案更干净、也更直接。
"""
import numpy as np


# ============================================================
# 0. 数据（给定）
# ============================================================
def make_data(n=200, noise=1.0, seed=0):
    """生成 y = 3*x1 - 2*x2 + 5 + 噪声"""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    true_w = np.array([3.0, -2.0])
    true_b = 5.0
    y = X @ true_w + true_b + rng.normal(scale=noise, size=n)
    return X, y, true_w, true_b


def add_bias(X):
    """在最后一列拼一列 1，把偏置 b 也变成权重的一部分。
    (n,2) -> (n,3)，这样一个公式就能同时算出 w1、w2、b。"""
    return np.hstack([X, np.ones((X.shape[0], 1))])


# ============================================================
# 1. 正规方程  <<< 你要写 >>>
# ============================================================
def fit_normal(X, y):
    """
    X : (n, 2)
    y : (n,)
    返回 w : (3,)    [w1, w2, b]

    要点：
      - 先 Xb = add_bias(X)，形状 (n,3)
      - 闭式解：w = (XᵀX)⁻¹ Xᵀy
      - 推荐 np.linalg.solve(A, b) 而不是显式 np.linalg.inv(A) @ b
        两者数学等价，但 solve 数值更稳、也更快
      - 形状自查：(3,3) 求逆 × (3,n) × (n,) → (3,)

    写完后可以先在脑子里估一下：w1 应该接近 3，w2 接近 -2，b 接近 5。
    """
    Xb = add_bias(X)
    a=(Xb.T @ Xb)
    w=np.linalg.solve(a, Xb.T @ y)
    return w



# ============================================================
# 2. 梯度下降  <<< 你要写 >>>
# ============================================================
def fit_gd(X, y, lr=0.5, epochs=2000, verbose=False):
    """
    X : (n, 2)
    y : (n,)
    返回 w : (3,)    [w1, w2, b]

    损失：L = (1/n) * ||Xb·w - y||²
    梯度：dL/dw = (2/n) * Xbᵀ · (Xb·w - y)      形状 (3,)

    每轮就三行：
        pred = Xb @ w
        grad = (2/n) * Xb.T @ (pred - y)
        w    = w - lr * grad

    从 w = np.zeros(3) 开始。
    verbose=True 时每 200 轮打印一次当前损失，方便看收敛。

    提示：这里的 2 来自平方求导，别丢；除以 n 是因为损失用了平均。

    """
    Xb = add_bias(X)
    n  = len(y)               # 200，这才是分母
    w  = np.zeros(3)          # 起点在循环外
    for epoch in range(epochs):
        pred = Xb @ w
        grad = (2/n) * Xb.T @ (pred - y)
        w    = w - lr * grad
        if verbose and epoch % 200 == 0:
            print(f"  epoch {epoch:4d}  loss {np.mean((Xb @ w - y) ** 2):.6e}")
    return w
        
    


# ============================================================
# 3. 评估（给定）
# ============================================================
def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


# ============================================================
# 4. 验收（给定）：拿 numpy 的最小二乘当标准答案
# ============================================================
def check(name, cond, detail=""):
    print(("PASS | " if cond else "FAIL | ") + name + (f"    {detail}" if detail else ""))
    return cond


def main():
    X, y, true_w, true_b = make_data()
    n = len(y)
    print(f"数据: {n} 个样本, 2 个特征")
    print(f"真实参数: w = {true_w}, b = {true_b}\n")

    # 参考解：numpy 的最小二乘，等价于 sklearn 的 LinearRegression
    Xb = add_bias(X)
    w_ref, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    print(f"最小二乘参考解: {np.round(w_ref, 4)}\n")

    print("[1] 正规方程")
    try:
        w1 = fit_normal(X, y)
    except NotImplementedError as e:
        print(f"  {e}")
        return
    ok1 = check("与参考解一致", np.allclose(w1, w_ref, atol=1e-8),
                f"最大差 {np.abs(w1 - w_ref).max():.2e}")

    print("\n[2] 梯度下降")
    try:
        w2 = fit_gd(X, y, verbose=True)
    except NotImplementedError as e:
        print(f"  {e}")
        return
    ok2 = check("逼近参考解", np.allclose(w2, w_ref, atol=1e-2),
                f"最大差 {np.abs(w2 - w_ref).max():.2e}")

    print("\n[3] 三方对比")
    print(f"  正规方程 = {np.round(w1, 4)}")
    print(f"  梯度下降 = {np.round(w2, 4)}")
    print(f"  参考解   = {np.round(w_ref, 4)}")
    print(f"  真实参数 = {np.r_[true_w, true_b]}")

    if ok1 and ok2:
        pred = add_bias(X) @ w1
        print(f"\n  MSE = {mse(y, pred):.4f}   （噪声方差是 1，MSE 应该接近 1）")
        print("\nR1 完成。")
    else:
        print("\n还没全过，看上面哪一项 FAIL。")


if __name__ == "__main__":
    main()
