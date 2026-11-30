# -*- coding: utf-8 -*-
"""
练习 01：PyTorch 张量热身（阶段 0 · 第 1 周）

运行方式：双击仓库根目录 activate-ai.bat，然后执行
    python exercises\01_hello_torch.py

规则：
- 只在 TODO 处写代码，一行能写完的不要写三行
- 卡住超过 30 分钟才准查资料/问 AI
- 全部 PASS 后：git add -A && git commit -m "week1: hello torch"
"""
import torch


_FAILED = []


def check(name, cond):
    print(("PASS | " if cond else "FAIL | ") + name)
    if not cond:
        _FAILED.append(name)


# ---------- 1. 创建张量 ----------
# TODO: 创建一个 3x4 的全 1 矩阵（float32 类型），赋给 a
a = torch.ones(3,4,dtype=torch.float32)
check("1. 全 1 矩阵", a is not None and a.shape == (3, 4) and a.dtype == torch.float32)

# ---------- 2. 广播（broadcasting） ----------
b = torch.arange(4, dtype=torch.float32)          # [0, 1, 2, 3]
# TODO: 利用广播把 b 加到 a 的每一行上，得到 c（形状 3x4），一行代码
c = a+b
check("2. 广播加法", c is not None and c.shape == (3, 4) and torch.equal(c[1], torch.tensor([1.0, 2, 3, 4])))

# ---------- 3. 索引与切片 ----------
d = torch.arange(12, dtype=torch.float32).reshape(3, 4)
# TODO 3a: 取出 d 的第 2 行（下标从 0 数），赋给 row2
row2 = d[1]
check("3a. 取第 2 行", row2 is not None and torch.equal(row2, torch.tensor([4.0, 5, 6, 7])))

# TODO 3b: 把 d 的最后一列原地改成 -1（提示：d[:, -1] = ...）
d[:,-1]=-1
check("3b. 改最后一列", torch.equal(d[:, -1], torch.tensor([-1.0, -1, -1])))

# ---------- 4. 矩阵乘法 ----------
m1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)   # 2x3
m2 = torch.arange(6, dtype=torch.float32).reshape(3, 2)   # 3x2
# TODO: 计算 m1 @ m2，赋给 mm（注意区分 element-wise 乘 和矩阵乘）
mm = m1 @ m2
check("4. 矩阵乘法", mm is not None and mm.shape == (2, 2)
      and mm[0, 0].item() == 10.0 and mm[1, 1].item() == 40.0)

# ---------- 5. 自动求导（autograd 初体验） ----------
# x 是标量 3.0，要求梯度
x = torch.tensor(3.0, requires_grad=True)
# TODO: 计算 y = x 的平方，然后调用 y.backward()
y = x * x
y.backward()
# 提示：dy/dx = 2x，x=3 时梯度应为 6
check("5. autograd 求导", x.grad is not None and abs(x.grad.item() - 6.0) < 1e-6)

# ---------- 6. GPU ----------
# TODO: 把 m1 移到 GPU 上（.to 或 .cuda 均可），做一次 GPU 上的矩阵乘法
if torch.cuda.is_available():
    m1_gpu = m1.to("cuda")         # TODO: 移到 GPU
    result_gpu = m1_gpu @ m2.to("cuda")          # TODO: 在 GPU 上算 m1_gpu @ m2
    check("6. GPU 计算",
          m1_gpu is not None and result_gpu is not None
          and m1_gpu.is_cuda and result_gpu.device.type == "cuda"
          and torch.equal(result_gpu.cpu(), mm))
else:
    print("SKIP | 6. GPU 计算（torch.cuda.is_available() 为 False，检查是不是装了 CPU 版）")

print()
if _FAILED:
    print(f"还有 {len(_FAILED)} 题没过：" + "、".join(_FAILED))
else:
    print("全部通过！收工前记得: git add -A && git commit -m \"week1: hello torch\"")
