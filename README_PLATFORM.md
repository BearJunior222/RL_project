# BipedalWalker 本地评测与可视化平台使用说明（跨电脑便携版）

本平台零额外 Web 框架依赖，可直接拷贝到任意队友或助教电脑（Windows / macOS / Linux，有无 GPU 均可）运行，支持**各自独立训练的模型**统一对比评测。

## 1. 需要拷贝的文件
将以下文件放在同一个文件夹中即可：
- 平台核心：`terrain_env.py`、`platform_app.py`、`platform_ui.html`
- 启动脚本与依赖：`requirements.txt`、`start_platform.bat`（Windows）、`start_platform.sh`（macOS/Linux）
- 预设满分动画（可选）：`results/showcase_success.gif`
- 模型文件：例如 `train.py` + `tqc.model`，以及各队友的模型文件夹

## 2. 安装依赖（只需执行一次）
建议使用 Python 3.9–3.11 或 Conda 环境：
```bash
pip install --prefer-binary -r requirements.txt
```

## 3. 放入独立训练的模型（重要）
因为课程采用 `torch.save(agent, 'xxx.model')` 整对象序列化，每个独立训练的模型需要把**模型文件与训练它的代码 `.py` 放在同一个子目录**中，例如：
```text
期末pre/
├── platform_app.py
├── terrain_env.py
├── platform_ui.html
├── train.py               # 成员 A 的代码
├── tqc.model              # 成员 A 的模型
└── models/
    ├── teammate_ppo/
    │   ├── train.py       # 成员 B 的代码（含 Agent.select_action(state, eval)）
    │   └── ppo.model      # 成员 B 的模型
    └── teammate_sac/
        ├── sac.py         # 成员 C 的代码
        └── sac.model      # 成员 C 的模型
```
- 平台会自动扫描子目录、按需加载同目录下的 `.py` 类定义（不互相冲突），并自动在无 CUDA 电脑上执行 `map_location='cpu'` 兼容转换。
- 唯一接口要求：遵循课程规范，提供 `Agent.select_action(state, eval=True)` 返回范围 `[-1, 1]`、形状 `(4,)` 的动作。

## 4. 启动方式
- **Windows**：激活 Python/Conda 环境后运行 `python platform_app.py`，或直接双击 `start_platform.bat`；
- **macOS / Linux**：运行 `bash start_platform.sh` 或 `python3 platform_app.py`；
- 浏览器会自动打开 `http://127.0.0.1:8765`。
