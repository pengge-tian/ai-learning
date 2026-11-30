# ai-learning

个人 AI 学习仓库，配合《AI学习路线规划.md》（位于 `D:\尝试\AI学习计划\`）使用。

## 目录说明

| 目录 | 用途 | 对应阶段 |
|---|---|---|
| `exercises/` | 阶段 0~1 的热身与手写算法练习 | 0、1 |
| `ml-from-scratch/` | 手写经典 ML 算法（线性回归、决策树…） | 1 |
| `d2l-exercises/` | 《动手学深度学习》章节代码与练习 | 2 |
| `nano-gpt/` | Karpathy Zero to Hero 跟做 | 3 |
| `projects/` | Kaggle/比赛/部署项目 | 4 |
| `notes/` | 每周学习笔记与日志 | 全程 |

## 每天怎么开始

1. 双击根目录的 `activate-ai.bat`（自动激活 conda `ai` 环境并进入本目录）
2. 写代码、跑实验
3. 收工前提交 git：
   ```
   git add -A
   git commit -m "week1: hello torch 练习"
   ```

## 环境信息（本机）

- conda：`D:\miniconda3`，环境 `ai`（Python 3.11）
- PyTorch：cu126 版（RTX 4070 Laptop 8GB 本地训练）
- pip 缓存 / 大文件下载均放 D 盘，勿占用 C 盘

## 规则（抄自路线规划·七条执行原则）

- 键盘时间 > 视频时间
- 代码全部自己敲，不许复制粘贴教程代码
- 每周一篇笔记，放进 `notes/`
- 卡壳 30 分钟再问 AI，但推导必须自己手推
- 每个里程碑用"闭卷手写"验收
