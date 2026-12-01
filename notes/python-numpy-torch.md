# Python / numpy / PyTorch 速查

> 配合 ai-learning 使用。忘了就翻，不用背。
> 最后更新：2026-12-01

---

## 一、Python 基础

### 元组与解包

```python
t = (1, 2, 3)          # 元组，不可变
a, b, c = t            # 解包：一次赋给多个变量
a, b = b, a            # 交换，不需要中间变量
x, *rest = [1, 2, 3]   # 星号收集剩余：x=1, rest=[2,3]

# 函数返回多个值 = 返回元组，调用方解包
def f():
    return 1, 2        # 等价于 return (1, 2)

p, q = f()
```

数量不匹配会报 `ValueError: too many/not enough values to unpack`。

### 切片

```python
a = [0, 1, 2, 3, 4, 5]
a[1:4]      # [1, 2, 3]      含头不含尾
a[:3]       # [0, 1, 2]      省略起点 = 从头
a[3:]       # [3, 4, 5]      省略终点 = 到尾
a[::2]      # [0, 2, 4]      步长 2
a[::-1]     # [5,4,3,2,1,0]  反转
a[-1]       # 5              倒数第一个
```

### 常用容器操作

```python
lst = [3, 1, 2]
lst.append(4)          # 尾部追加
lst.sort()             # 原地排序
sorted(lst)            # 返回新列表

d = {'a': 1}
d['b'] = 2             # 增/改
d.get('c', 0)          # 取不到返回默认值，不报错
for k, v in d.items():
    ...
```

### 列表推导

```python
[x * 2 for x in range(5)]           # [0,2,4,6,8]
[x for x in range(10) if x % 2]     # 奇数
[(i, j) for i in range(2) for j in range(2)]
```

### 条件表达式（三元）

```python
"PASS" if cond else "FAIL"     # C 的 cond ? a : b
```

### f-string

```python
f"精度 {acc:.4f}，样本数 {len(X)}"
# :.4f 是格式说明符；{} 里可以放任意表达式
```

### 判断 None

```python
if x is None:      # 用 is，不用 ==
    ...
```

### 函数

```python
def f(a, b=1, *args, **kwargs):   # 默认参数必须在位置参数之后
    ...

def g(x: int) -> int:             # 类型注解，不影响运行
    return x + 1
```

---

## 二、numpy

### 创建

```python
import numpy as np

np.array([1, 2, 3])
np.zeros((3, 4))          # 全 0
np.ones((3, 4))
np.full((2, 2), 7)        # 全 7
np.eye(3)                 # 单位矩阵
np.arange(5)              # [0 1 2 3 4]        array + range
np.arange(2, 10, 3)       # [2 5 8]
np.linspace(0, 1, 5)      # [0, 0.25, 0.5, 0.75, 1]  等间隔，含终点
np.random.randn(3, 4)     # 标准正态
```

### 属性

```python
a.shape        # (3, 4)   各维度长度，是个元组，不加括号
a.shape[0]     # 3        行数
a.dtype        # float64
a.ndim         # 2        维度数
a.size         # 12       元素总数
len(a)         # 3        等于 shape[0]
```

### 索引：三种层次

```python
a = np.arange(12).reshape(3, 4)
# [[ 0  1  2  3]
#  [ 4  5  6  7]
#  [ 8  9 10 11]]

a[1]           # [4 5 6 7]        第 1 行（单个整数 = 取整行）
a[1, 2]        # 6                第 1 行第 2 列（逗号前管行，后管列）
a[0:2]         # 前两行
a[:, 1]        # [1 5 9]          所有行的第 1 列
a[:, -1]       # [3 7 11]         所有行的最后一列
a[1, :]        # 等于 a[1]
```

**规则：逗号前面是行，后面是列。只写一个索引，只指定了行，列默认全要。**

### 花式索引（fancy indexing）

用数组做索引，返回的是**新数组**（不是视图）。

```python
a[[0, 2]]              # 第 0 行和第 2 行
a[[0, 2], [1, 3]]      # 配对取：(0,1) 和 (2,3) 两个元素 → 一维
a[:, [0, 2]]           # 所有行的第 0、2 列 → (3,2)
```

两个索引数组**按位置配对**，不是交叉组合：

```python
probs = np.array([[0.1, 0.2, 0.7],
                  [0.8, 0.1, 0.1]])
y = np.array([2, 0])

probs[np.arange(2), y]     # [0.7, 0.8]   第0行第2列、第1行第0列
probs[:, y]                # (2,2)        列方向的交叉组合，不是配对
```

`probs[np.arange(B), y]` 等价于：

```python
out = [probs[i, y[i]] for i in range(B)]
```

### 布尔索引

```python
a = np.array([1, -2, 3, -4])
a > 0                  # [True False True False]
a[a > 0]               # [1 3]        取满足条件的元素

# 布尔数组参与运算时自动当 0/1
mask = a > 0           # True 当 1，False 当 0
a * mask               # [1 0 3 0]
```

### axis：沿哪个维度压缩

**`axis=k` 表示"把第 k 维消掉"。**

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])       # shape (2,3)

a.sum()             # 21        全部相加，得到标量
a.sum(axis=0)       # [5 7 9]   消掉第 0 维 → (3,)   沿列方向（每列求和）
a.sum(axis=1)       # [6 15]    消掉第 1 维 → (2,)   沿行方向（每行求和）
a.max(axis=0)       # [4 5 6]
a.mean(axis=1)      # [2. 5.]
```

记忆：**axis=0 竖着压（跨行相加，结果长度 = 列数）**，**axis=1 横着压（跨列相加，结果长度 = 行数）**。

`keepdims=True` 保持维度不塌缩，便于广播：

```python
a.sum(axis=1)                 # (2,)
a.sum(axis=1, keepdims=True)  # (2,1)   <- 能广播回去
```

### 广播（broadcasting）

形状不同的数组做运算时，numpy 会**从最后一维往前**逐维比较：

- 相等 → 可以
- 其中一个是 1 → 自动复制伸展
- 缺失维度 → 自动补 1
- 其他 → 报错

```python
a = np.ones((3, 4))
b = np.arange(4)          # (4,)

a + b                     # b 沿第 0 维复制 3 份 → (3,4)

x = np.ones((3, 1))
x + b                     # (3,1) + (4,) → (3,4)
```

### 变形

```python
a.reshape(2, 6)        # 改变形状，元素总数必须不变
a.reshape(-1, 4)       # -1 表示"这一维自动推断"
a.T                    # 转置
a.flatten()            # 拉平成一维（返回拷贝）
a.ravel()              # 拉平（尽量返回视图）
```

### 数学与聚合

```python
np.exp(a)   np.log(a)   np.sqrt(a)   np.abs(a)
a.mean()    a.std()     a.sum()      a.max()   a.argmax()
a.argmax()             # 最大值的下标
```

### 矩阵乘

```python
a @ b                  # 矩阵乘（推荐）
a.dot(b)               # 同上
a * b                  # 逐元素乘，形状必须相同（或可广播）
```

---

## 三、PyTorch

### 创建与属性

```python
import torch

torch.tensor([1, 2, 3])              # 从列表创建，dtype 自动推断
torch.zeros(3, 4)
torch.randn(3, 4)
torch.arange(5, dtype=torch.float32)

t.shape        # torch.Size([3, 4])，和 numpy 的 shape 一样用
t.dtype        # torch.float32
t.device       # cpu / cuda:0
t.item()       # 单元素张量 → Python 数字
```

### 与 numpy 互转

```python
t = torch.from_numpy(a)      # numpy → torch，共享内存
a = t.numpy()                # torch → numpy，共享内存
a = t.cpu().numpy()          # GPU 上的张量必须先回 CPU
```

### 设备

```python
t.to("cuda")           # 返回新的 GPU 张量，原张量不动
t.cuda()               # 等价
t.to("cpu")

torch.cuda.is_available()
```

**参与运算的张量必须同一设备**，否则 `RuntimeError: Expected all tensors to be on the same device`。

### autograd

```python
x = torch.tensor(3.0, requires_grad=True)   # 标记需要记录
y = x * x
y.backward()                                # 此刻才真正算梯度
x.grad                                      # tensor(6.)
```

`requires_grad` 只负责**记录**计算图，梯度在 `backward()` 时才算。

### 常用运算

```python
torch.matmul(a, b)     # 同 a @ b
torch.relu(t)
torch.softmax(t, dim=1)          # 注意必须指定 dim
torch.nn.functional.cross_entropy(logits, target)   # 内部含 log_softmax，更稳
t.sum(dim=0)                     # torch 用 dim，numpy 用 axis
t.mean(dim=1, keepdim=True)      # torch 是 keepdim（无 s）
```

**numpy 和 torch 的命名差异**：`axis` → `dim`，`keepdims` → `keepdim`。

---

## 四、sklearn 的 API 风格

所有模型都遵循同一套接口：

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)      # 训练
pred = model.predict(X_test)     # 预测标签
prob = model.predict_proba(X_test)   # 预测概率
score = model.score(X_test, y_test)  # 准确率
```

**记住 `fit` / `predict` / `transform` 三个词，切换任何模型都一样。**

数据划分：

```python
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
```

`random_state` 固定后每次划分相同，便于复现。
