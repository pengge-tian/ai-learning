# -*- coding: utf-8 -*-
"""
M1：纯 numpy 两层 MLP + 手写反向传播

运行：python ml-from-scratch\01_mlp_numpy.py

数据：sklearn 内置 digits，1797 张 8x8 手写数字，10 类。
      （等价于路线规划里的"MNIST 前 2000 张"，但不用下载。）

结构：
    X(64) --W1,b1--> z1 --ReLU--> a1(32) --W2,b2--> z2 --softmax--> probs(10)

你要填三个函数：forward() / cross_entropy() / backward()
其余全部给好，包括一个拿 PyTorch autograd 当标准答案的验收器。

验收分三阶段，每阶段过了才进下一阶段：
    阶段 1  前向结果和 torch 一致
    阶段 2  四个梯度全部和 autograd 一致
    阶段 3  训练能收敛
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# ============================================================
# 0. 数据（给定）
# ============================================================
def load_data():
    d = load_digits()
    X = d.data.astype(np.float64) / 16.0     # 像素 0~16 归一化到 0~1
    y = d.target.astype(np.int64)
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# ============================================================
# 1. 参数初始化（给定，He 初始化，配合 ReLU）
# ============================================================
def init_params(n_in=64, n_hidden=32, n_out=10, seed=0):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_hidden))
    b1 = np.zeros(n_hidden)
    W2 = rng.normal(0, np.sqrt(2.0 / n_hidden), (n_hidden, n_out))
    b2 = np.zeros(n_out)
    return W1, b1, W2, b2


# ============================================================
# 2. softmax（给定）
#     数值稳定性是独立话题，这次不要求你写。
#     注意那个减 max 的写法：直接 exp 大数会溢出成 inf。
# ============================================================
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ============================================================
# 3. 前向  <<< 你要写 >>>
# ============================================================
def forward(X, params):
    """
    X      : (B, 64)
    params : (W1, b1, W2, b2) = ((64,32), (32,), (32,10), (10,))

    返回   : probs (B, 10), cache

    cache 是给 backward 用的中间量，backward 里需要 z1、a1、z2、probs。
    按上面的结构图一步步算，三行矩阵运算 + 一次 softmax。
    """
    W1, b1, W2, b2 = params
    z1=X @ W1+b1
    a1=np.maximum(z1,0)
    z2=a1 @ W2+b2
    probs=softmax(z2)
    cache=(z1,a1,z2,probs)
    return (probs,cache)
    


# ============================================================
# 4. 交叉熵损失  <<< 你要写 >>>
# ============================================================
def cross_entropy(probs, y):
    """
    probs : (B, 10)  每个样本的 10 类概率
    y     : (B,)     真实标签
    返回   : 标量，batch 内平均

    提示：只取每个样本"正确类别那一格"的概率，取 -log，再平均。
          probs[np.arange(B), y] 能一次把所有正确类别的概率取出来。
    """
    B = probs.shape[0]
    correct = probs[np.arange(B), y]        # 花式索引，一次取出 (B,) 个正确概率
    return -np.log(correct).mean()          # 取对数、变负、平均



# ============================================================
# 5. 反向传播  <<< 你要写，今天的核心 >>>
# ============================================================
def backward(X, cache, y, params):
    """
    返回 dict: {'W1':(64,32), 'b1':(32,), 'W2':(32,10), 'b2':(10,)}
    形状必须和各参数完全一致——用这个反过来验你的公式。

    七步链条，每步只用"上一步的结果 + 前向存下的某个量"：

       #  要求的量   形状      手头可用的量
       1  dL/dz2    (B,10)    probs, y        softmax+CE 的结论，见下方提示
       2  dW2       (32,10)   a1, dL/dz2
       3  db2       (10,)     dL/dz2
       4  da1       (B,32)    dL/dz2, W2
       5  dz1       (B,32)    da1, z1         ReLU 的导数是 0/1 掩码
       6  dW1       (64,32)   X, dz1
       7  db1       (32,)     dz1

    每个矩阵乘都靠"形状反推"决定谁要转置、放左边还是右边——
    第 2 步和第 6 步就是昨天你学会的那个 xᵀ @ dy。

    第 1 步的 onehot 不用真构造矩阵，用索引直接减更快：
        dz2 = probs.copy()
        dz2[np.arange(B), y] -= 1
    减完记得除以 B（损失是 batch 平均）。
    """
    W1, b1, W2, b2 = params
    z1, a1, z2, probs = cache
    B = X.shape[0]

    # 1. dL/dz2 = (probs - onehot(y)) / B
    dz2 = probs.copy()
    dz2[np.arange(B), y] -= 1
    dz2 /= B

    # 2. dW2 (32,10) = (32,B) @ (B,10)
    dW2 = a1.T @ dz2

    # 3. db2 (10,) = (B,10) 沿 batch 求和
    db2 = dz2.sum(axis=0)

    # 4. da1 (B,32) = (B,10) @ (10,32)
    da1 = dz2 @ W2.T

    # 5. dz1 (B,32) = da1 乘 ReLU 掩码
    dz1 = da1 * (z1 > 0)

    # 6. dW1 (64,32) = (64,B) @ (B,32)
    dW1 = X.T @ dz1

    # 7. db1 (32,) = (B,32) 沿 batch 求和
    db1 = dz1.sum(axis=0)

    return {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}


# ============================================================
# 6. 训练循环（给定）
# ============================================================
def train(X, y, params, lr=0.5, epochs=60, batch_size=32, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    for ep in range(epochs):
        idx = rng.permutation(n)
        total = 0.0
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            xb, yb = X[b], y[b]
            probs, cache = forward(xb, params)
            total += cross_entropy(probs, yb) * len(b)
            g = backward(xb, cache, yb, params)
            params = (
                params[0] - lr * g['W1'],
                params[1] - lr * g['b1'],
                params[2] - lr * g['W2'],
                params[3] - lr * g['b2'],
            )
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:3d}   loss {total / n:.4f}")
    return params


def accuracy(params, X, y):
    probs, _ = forward(X, params)
    return (probs.argmax(axis=1) == y).mean()


# ============================================================
# 7. 验收器（给定）：拿 PyTorch autograd 当标准答案
# ============================================================
def check_forward(X, params):
    import torch
    probs_mine, _ = forward(X, params)

    W1, b1, W2, b2 = [torch.tensor(p) for p in params]
    Xt = torch.tensor(X)
    z2 = torch.relu(Xt @ W1 + b1) @ W2 + b2
    probs_ref = torch.softmax(z2, dim=1).numpy()

    diff = np.abs(probs_mine - probs_ref).max()
    ok = diff < 1e-9
    print(f"  {'PASS' if ok else 'FAIL'} | 前向输出与 torch 一致（最大差 {diff:.2e}）")
    if not ok:
        print(f"        你的第一个样本: {np.round(probs_mine[0], 4)}")
        print(f"        torch 的        : {np.round(probs_ref[0], 4)}")
    return ok


def check_grads(X, y, params):
    import torch

    probs, cache = forward(X, params)
    loss_mine = cross_entropy(probs, y)
    g = backward(X, cache, y, params)

    W1, b1, W2, b2 = [torch.tensor(p, requires_grad=True) for p in params]
    z2 = torch.relu(torch.tensor(X) @ W1 + b1) @ W2 + b2
    loss_ref = torch.nn.functional.cross_entropy(z2, torch.tensor(y))
    loss_ref.backward()

    ok = True
    for name, mine, ref in (('W1', g['W1'], W1.grad), ('b1', g['b1'], b1.grad),
                            ('W2', g['W2'], W2.grad), ('b2', g['b2'], b2.grad)):
        r = ref.detach().numpy()
        same = mine.shape == r.shape and np.abs(mine - r).max() < 1e-9
        ok &= same
        note = "" if mine.shape == r.shape else f"  形状应为 {r.shape}"
        print(f"  {'PASS' if same else 'FAIL'} | d{name}  {mine.shape}  "
              f"最大差 {np.abs(mine - r).max() if mine.shape == r.shape else float('nan'):.2e}{note}")

    loss_ok = abs(loss_mine - loss_ref.item()) < 1e-9
    ok &= loss_ok
    print(f"  {'PASS' if loss_ok else 'FAIL'} | 损失值 numpy {loss_mine:.8f} "
          f"vs torch {loss_ref.item():.8f}")
    return ok


# ============================================================
# 8. 主流程
# ============================================================
def main():
    X_train, X_test, y_train, y_test = load_data()
    print(f"训练集 {X_train.shape}   测试集 {X_test.shape}\n")

    params = init_params()

    print("[阶段 1] 前向")
    if not check_forward(X_train[:16], params):
        print("\n前向没过，先别管别的，把 forward() 对上。")
        return

    print("\n[阶段 2] 梯度")
    if not check_grads(X_train[:16], y_train[:16], params):
        print("\n梯度没过。看是哪一项 dW1/db1/dW2/db2 不一致，")
        print("问题基本就在那个参数对应的那一步链式法则上。")
        return

    print("\n[阶段 3] 训练")
    params = train(X_train, y_train, params)
    print(f"\n  训练集精度 {accuracy(params, X_train, y_train):.4f}")
    print(f"  测试集精度 {accuracy(params, X_test, y_test):.4f}")
    print("\nM1 完成。")


if __name__ == "__main__":
    main()
