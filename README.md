# BipedalWalkerHardcore-v3 Reinforcement Learning Project

纯 PyTorch 实现的 `BipedalWalker-v3 (hardcore=True)` 连续控制强化学习完整工程，包含：
- **核心训练源码**：单文件截断分位数评论家 **TQC** (`train.py`)、物理引导木桩专家与防遗忘蒸馏 (`stump_expert.py` / `supervised_stump_finetune.py` / `train_super_champion.py`)、路线 1 **CVaR 风险门控集成** (`build_route1_cvar_ensemble.py`) 与路线 4 **3-MLP 不确定性感知世界模型前瞻 `UAG-MBPO-FORK`** (`train_uag_mbpo_fork.py`)；
- **精选 8 个跨平台纯 CPU 模型权重**：覆盖官方 Hardcore 总冠军、8 档全地貌总冠军、22 连桩专精冠军及各阶段演化/前沿原型；
- **零 Web 框架依赖本地可视化与多地貌评测平台**：实时 MJPEG 视频流、4 关节力矩条、世界模型安全遥测条、8 档预设难度 + 自定义地形、支持外部独立模型自动适配对比。

---

## 一、核心盲测成果总览（100% 官方原始物理与计分）

所有验证与盲测均在**未修改的官方原始环境**下执行，严格隔离训练集 (`10000..19999`)、开发集 (`3000..3199`)、600 局双协议盲测 (`1000..1149 + 2000..2149`) 与 1,000 局全新空白压力盲测 (`20000..20999`)：

| 模型文件 | 体积 | 定位说明 | PDF `[1,3,5,7,9]` | 600 局双协议盲测 | 1,000 局全新空白 | 1,600 局总计 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`tqc.model`** | 295 KB | **Stage-9B 5 快照 Soup（官方 Hardcore 总冠军）** | **5/5 (314.88)** | **569/600 = 94.83% (302.4)** | 912/1000 = 91.20% (293.0) | **1,481/1,600 = 92.56%** |
| `tqc_soup.model` | 295 KB | Stage-6 Model Soup 原冠军 | 5/5 (315.85) | 547/600 = 91.17% (293.5) | **917/1000 = 91.70% (295.1)** | 1,464/1,600 = 91.50% |
| `tqc_allterrain.model` | 295 KB | **8 档全地貌总冠军** (`81.3%`, L5 极限 `50%`) | 5/5 (316.20) | 独立 HC150: `90.7%` | 8 档全地貌 **65/80 = 81.3%** | — |
| `tqc_cruise_distill.model` | 295 KB | **22 连桩 & PDF 最高分** (`318.4`, 22 桩 `55%`) | **5/5 (318.40)** | 独立 HC150: `89.3%` | 22 连桩独立 **11/20 = 55.0%** | — |
| `tqc_stump_pro.model` | 295 KB | **22 连桩零摔倒专精** (官方 `20/20` 全过线) | 5/5 (317.40) | 官方 HC150: `90.0%` | 22 连桩 **20/20 物理过线** | — |
| `tqc_stage1.model` | 295 KB | Stage-1 早期基线 (1.2M 步，平台对比对照) | 3/5 (185.26) | HC50: `40.0% (155.5)` | — | — |
| `tqc_route1_cvar.model` | 2.70 MB | 路线 1：4 模型 CVaR 风险门控集成基线 | 5/5 (314.88) | 568/600 = 94.67% (302.0) | 909/1000 = 90.90% (292.3) | 1,477/1,600 = 92.31% |
| `tqc_uag_mbpo_fork.model` | 3.19 MB | 路线 4：`UAG-MBPO-FORK` 3-MLP 世界模型原型 (1.45M) | 3/5 (207.5) | 独立 HC150: `82.67%` (+护盾) | 650K Dev200 `84.5%` · 10步预警 `AUROC=1.0` | 3.3× 样本效率原型 |

---

## 二、在其他 Windows 电脑上快速部署（3 步零踩坑）

全新 Windows 电脑最容易踩的坑是 `pip install gymnasium[box2d]` 缺少 Visual C++ 编译器导致 `box2d-py` 编译失败，以及系统 `PATH` 命中微软商店假 `python.exe`。本仓库已针对性提供**一键零编译脚本**：

### 1. 克隆仓库
```powershell
git clone https://github.com/BearJunior222/RL_project.git
cd RL_project
```

### 2. 一键安装依赖（二选一）
- **方式 A（强烈推荐 · 双击或命令行一键安装，自动优先走 Conda `conda-forge::pybox2d` 零编译）**：
  ```bat
  REM 仅用于评测、演示平台与 CPU 推理（轻量 CPU PyTorch，约 180 MB，极速安装）
  setup_windows.bat

  REM 如需在带 NVIDIA 显卡的电脑上重新训练模型（自动安装 CUDA 12.1 PyTorch）
  setup_windows.bat --cuda
  ```
- **方式 B（手动 Conda 环境文件）**：
  ```powershell
  conda env create -f environment.yml
  conda activate rl_project
  ```
- 安装完成后会自动运行自检：加载 `tqc.model` 并在官方 `BipedalWalker-v3 (hardcore=True)` 中执行一步推理验证通过。

### 3. 启动本地可视化与批量评测平台
- **Windows**：直接双击 `start_platform.bat`（或激活环境后执行 `python platform_app.py --port 8765`）；
- **macOS / Linux**：执行 `bash start_platform.sh` 或 `python3 platform_app.py --port 8765`；
- 浏览器打开 **`http://127.0.0.1:8765`** 即可实时对比 8 个模型、切换 8 档难度、查看 `UAG-MBPO-FORK` 的 10 步危险可供性 $\hat{c}_t$ / 认知不确定性 $u_{\text{epi}}$ 实时遥测条，或拖入其他同学的独立模型进行横向批量评测（详见 [README_PLATFORM.md](README_PLATFORM.md)）。

### 常见 Windows 部署排错
1. **没有安装 Conda 且 `Box2D` 编译失败**：请安装轻量 [Miniconda](https://docs.conda.io/en/latest/miniconda.html)（推荐 Python 3.10），然后直接重新运行 `setup_windows.bat` 即可 30 秒通过 `conda-forge` 装好预编译 `pybox2d`。
2. **PyTorch 2.6+ 报错 `Weights only load failed`**：PyTorch 2.6 起 `torch.load` 默认 `weights_only=True`。仓库内所有脚本与 `eval.ipynb` 均已内置 `weights_only=False` 自动回退；外部脚本调用只需写 `torch.load('tqc.model', map_location='cpu', weights_only=False)` 或安装 `torch<2.6`。
3. **中文路径下乱码**：`start_platform.bat` 与 `setup_windows.bat` 已强制开启 `PYTHONUTF8=1` 并采用纯 ASCII 编写，支持任意中文目录运行。

---

## 三、命令行评测与训练复现指南

### 官方接口与批量基准评测
```bash
# 1. 官方 Jupyter 评测（PDF 示例种子 [1,3,5,7,9] + 任意自定义种子）
jupyter notebook eval.ipynb

# 2. 快速单模型评估与 GIF 录制
python evaluate.py --model tqc.model

# 3. 135 局标准多地貌基准（PDF 5 + Hardcore 50 + 8 档地貌 80 局）
python benchmark_all.py --model tqc.model --tag stage9b
```

### 核心训练复现命令（建议 NVIDIA GPU）
```bash
# 1. 主线 TQC 从零训练（纯官方 Hardcore）
python train.py --total-steps 1200000 --fall-penalty -5.0 --top-quantiles-to-drop-per-net 2 --save-path tqc_stage1.model

# 2. Stage-9B 难例挖掘 + 非对称防前栽精调（使用 results/hardcore_hard_seeds.json）
python train.py --total-steps 3800000 --hardcore-hard-seeds results/hardcore_hard_seeds.json --forward-faceplant-coef 0.18 --nosedive-coef 0.04 --anchor-model tqc_soup.model --anchor-coef 0.08 --fresh-eval

# 3. 物理木桩专家 + 热启动精确蒸馏
python stump_expert.py
python train_super_champion.py

# 4. 路线 1：CVaR 风险门控集成基线（~25 分钟）
python build_route1_cvar_ensemble.py --collect-steps 240000 --critic-updates 100000

# 5. 路线 4：UAG-MBPO-FORK（3-MLP 物理分解概率世界模型 + Reliable MBPO + 2-Step CVaR-FORK）
python train_uag_mbpo_fork.py --total-steps 3000000 --batch-size 256 --updates-per-step 2 --policy-delay 2 --wm-update-freq 2
```

---

## 四、仓库结构一览

```text
RL_project/
├── train.py                         # 单文件核心 TQC + SimBa / 3-MLP 世界模型 / CVaR 集成类定义
├── train_uag_mbpo_fork.py           # 路线 4 UAG-MBPO-FORK 训练引擎
├── build_route1_cvar_ensemble.py    # 路线 1 CVaR 风险门控集成构建与 1,600 局盲测
├── stump_expert.py                  # CEM 物理木桩专家
├── supervised_stump_finetune.py     # 多地形防遗忘 BC + DAgger 蒸馏
├── train_super_champion.py          # 跨障满力矩热启动精确蒸馏
├── terrain_env.py                   # 8 档预设 + 自定义 Box2D 地形引擎
├── platform_app.py / platform_ui.html # 零框架本地可视化与批量评测平台（含 SB3 适配器）
├── eval.ipynb / evaluate.py / benchmark_all.py / ablation_and_diagnostics.py
├── tqc.model (+ 7 curated .model)   # 8 个纯 CPU 无状态模型权重（总计 ~7.9 MB）
├── results/                         # 展示动画 showcase_success.gif + 难例库与盲测 JSON
├── setup_windows.bat                # Windows 一键安装与自检脚本（CPU / --cuda）
├── start_platform.bat / .sh         # 跨电脑一键启动评测平台
├── environment.yml / requirements.txt
├── README.md / README_PLATFORM.md / WORKLOG.md
```
