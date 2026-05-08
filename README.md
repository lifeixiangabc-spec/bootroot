# LeRobot SO101 机器人学习平台 - 完整指南

> 从零开始，让机械臂听懂你的话、学会你的动作
>
> 本文档面向完全新手，每一步都可以直接复制粘贴执行

---

## 目录

1. [从零开始安装](#1-从零开始安装)
2. [硬件标定](#2-硬件标定)
3. [遥操作控制](#3-遥操作控制)
4. [数据录制](#4-数据录制)
5. [数据存储结构](#5-数据存储结构)
6. [模型训练](#6-模型训练)
7. [模型评估](#7-模型评估)
8. [预训练模型](#8-预训练模型)
9. [语音控制机械臂](#9-语音控制机械臂)
10. [强化学习](#10-强化学习)
11. [VLA视觉语言模型](#11-vla视觉语言模型)
12. [完整工作流](#12-完整工作流)
13. [常见问题](#13-常见问题)

---

## 1. 从零开始安装

### 1.1 安装 Miniconda

如果你还没有 Conda，先安装 Miniconda：

1. 打开浏览器访问 https://docs.anaconda.com/miniconda/install/#quick-command-line-install
2. 下载 Windows 版本并安装
3. 安装时勾选 "Add to PATH" 选项
4. 安装完成后，打开 **Anaconda PowerShell Prompt**（不是 cmd！不是 PowerShell！是开始菜单里的 Anaconda PowerShell Prompt）

> **为什么要用 Anaconda PowerShell？** 普通 PowerShell 和 cmd 在处理 Python 环境、conda 命令时会有各种问题，Anaconda PowerShell 是专门配置好的。

### 1.2 创建虚拟环境

```powershell
conda create -n lerobot python=3.10
conda activate lerobot
```

> 每次打开新终端都要执行 `conda activate lerobot` 来激活环境

### 1.3 克隆项目

```powershell
# 先切换到你想要的安装目录
cd D:\

# 克隆 LeRobot 仓库（如果网络不好，看下面的镜像方法）
git clone https://github.com/huggingface/lerobot.git

# 进入项目目录
cd lerobot
```

如果 GitHub 克隆很慢，可以用镜像：

```powershell
# 方法1: 使用 GitHub 镜像
git clone https://ghproxy.com/https://github.com/huggingface/lerobot.git

# 方法2: 如果你开了梯子，设置 git 代理
git config --global http.proxy http://127.0.0.1:7897
git config --global https.proxy http://127.0.0.1:7897
git clone https://github.com/huggingface/lerobot.git
```

### 1.4 安装 LeRobot 核心依赖

```powershell
# 确保在项目目录下
cd D:\lerobot

# 安装 LeRobot（开发模式，这样修改代码立即生效）
pip install -e .
```

> 如果 pip 下载很慢，先配置国内镜像：
> ```powershell
> pip config set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
> ```

### 1.5 安装飞特舵机驱动（SO101 机械臂必须）

```powershell
pip install -e ".[feetech]"
```

### 1.6 安装 ffmpeg（录制视频必须）

```powershell
conda install -c conda-forge ffmpeg
```

如果 ffmpeg 安装报 gdk-pixbuf 错误：

```powershell
chcp 65001
conda install -c conda-forge gdk-pixbuf=2.44.5
conda install -c conda-forge ffmpeg
```

### 1.7 安装语音模块依赖（可选，仅语音控制功能需要）

```powershell
pip install openai-whisper sounddevice numpy
```

### 1.8 配置 Hugging Face 下载源

国内下载 HuggingFace 上的模型和数据集需要配置源，**二选一**：

```powershell
# 方法1: 使用国内镜像（不需要梯子，推荐）
$env:HF_ENDPOINT = "https://hf-mirror.com"

# 方法2: 使用梯子代理（需要你开了 Clash 等梯子）
$env:HTTP_PROXY = "http://127.0.0.1:7897"
$env:HTTPS_PROXY = "http://127.0.0.1:7897"
```

> **注意**：这些环境变量只在当前终端窗口生效，关掉就没了。每次打开新终端都要重新设置。

### 1.9 验证安装

```powershell
# 检查 LeRobot 版本
python -c "import lerobot; print(lerobot.__version__)"

# 检查飞特驱动
python -c "from lerobot.motors.feetech import FeetechMotorsBus; print('Feetech OK')"

# 检查 ffmpeg
ffmpeg -version
```

如果以上都没有报错，安装完成！

---

## 2. 硬件标定

标定 = 告诉系统每个电机的运动范围。**每次换了新机械臂都必须标定一次**，标定结果会保存到文件，以后不用重复标定。

### 2.1 查找 COM 端口

把两根 USB 线分别插到电脑上，然后：

```powershell
lerobot-find-port
```

会显示类似 `COM3`、`COM27`、`COM28` 这样的端口。记住哪个端口对应哪个臂。

> **提示**：如果不确定哪个端口对应哪个臂，可以拔掉一个再运行 `lerobot-find-port`，消失的那个就是拔掉的。

### 2.2 标定 Follower（执行臂）

Follower 是会跟着动的那个机械臂。

```powershell
lerobot-calibrate --robot.type=so101_follower --robot.port=COM28 --robot.id=R12252801
```

**标定过程（按照屏幕提示操作）：**

1. 屏幕提示 "Move to middle of range" → 用手把机械臂每个关节移到**中间位置**，按 `Enter`
2. 屏幕提示 "Recording positions" → 缓慢地把每个关节从一端转到另一端（全范围运动），完成后按 `Enter`
3. 看到 "Calibration saved to ..." → 标定完成

### 2.3 标定 Leader（操作臂）

Leader 是你手动操作的那个机械臂。

```powershell
lerobot-calibrate --teleop.type=so101_leader --teleop.port=COM27 --teleop.id=L07252801
```

操作步骤同上。

### 2.4 标定文件保存在哪

```
C:\Users\你的用户名\.cache\huggingface\lerobot\calibration\
├── robots\so101_follower\
│   └── R12252801.json     ← Follower 标定数据
└── teleoperators\so101_leader\
    └── L07252801.json     ← Leader 标定数据
```

> **重要**：标定文件的文件名就是你的 `--robot.id` 或 `--teleop.id`，所以每次运行命令时 id 要一致，否则会找不到标定文件！

### 2.5 重新标定

如果你觉得标定结果不对，想重新标定，直接再运行一次标定命令就行，会覆盖旧文件。

---

## 3. 遥操作控制

遥操作 = 你移动 Leader 臂，Follower 臂跟着动。

### 3.1 启动遥操作

```powershell
lerobot-teleoperate `
    --robot.type=so101_follower `
    --robot.port=COM28 `
    --robot.id=R12252801 `
    --teleop.type=so101_leader `
    --teleop.port=COM27 `
    --teleop.id=L07252801
```

> **注意**：`--robot.id` 和 `--teleop.id` 必须和标定时用的 id 一致！

启动后，你移动 Leader 臂，Follower 臂就会跟着动。按 `Ctrl+C` 停止。

### 3.2 使用快捷脚本（更方便）

项目里有一个快捷脚本，不用每次输入那么长的命令：

```powershell
# 直接运行脚本
.\teleoperate_so101.ps1
```

如果你的 COM 端口或 ID 不同，用文本编辑器打开 `teleoperate_so101.ps1` 修改里面的配置。

### 3.3 带摄像头的遥操作

如果你接了摄像头，可以在遥操作时同时录制视频：

```powershell
lerobot-teleoperate `
    --robot.type=so101_follower `
    --robot.port=COM28 `
    --robot.id=R12252801 `
    --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" `
    --teleop.type=so101_leader `
    --teleop.port=COM27 `
    --teleop.id=L07252801 `
    --display_data=true
```

### 3.4 工作原理

```
你手动移动 Leader 臂 (COM27)
        ↓
读取 Leader 6个关节角度
        ↓
发送给 Follower 臂 (COM28)
        ↓
Follower 臂跟随移动到相同角度
```

---

## 4. 数据录制

录制 = 把你操作机械臂的动作记录下来，用来训练模型。

### 4.1 录制命令

```powershell
lerobot-record `
    --robot.type=so101_follower `
    --robot.port=COM28 `
    --robot.id=R12252801 `
    --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" `
    --teleop.type=so101_leader `
    --teleop.port=COM27 `
    --teleop.id=L07252801 `
    --dataset.repo_id=你的用户名/任务名称 `
    --dataset.num_episodes=50 `
    --dataset.single_task="抓取红色方块放到左边"
```

> 把 `你的用户名` 换成你的 HuggingFace 用户名或任意名称，`任务名称` 换成你要做的任务描述

### 4.2 录制过程

```
按 Enter 开始录制
    ↓
[回合 1] 你操作 Leader 臂完成一次任务 → 按 → 右箭头结束这个回合
[回合 2] 回到起始位置，再操作一次 → 按 → 右箭头结束
  ...
[回合 50] 完成最后一个回合 → 自动保存
```

**键盘控制：**

| 按键 | 功能 |
|------|------|
| `→ 右箭头` | 结束当前回合，开始下一个 |
| `← 左箭头` | 删掉当前回合，重新录制 |
| `ESC` | 停止录制，保存已有数据 |

### 4.3 每一帧录制了什么

| 数据 | 来源 | 格式 | 说明 |
|------|------|------|------|
| `observation.state` | Follower 电机 | float32[6] | 6个关节当前角度 |
| `observation.images.front` | 摄像头 | video (mp4) | 前置摄像头画面 |
| `action` | Leader 电机 | float32[6] | 你操作的6个关节角度 |
| `episode_index` | 自动 | int64 | 第几个回合 |
| `frame_index` | 自动 | int64 | 回合内第几帧 |
| `timestamp` | 自动 | float32 | 时间戳 |

### 4.4 录制多少数据够用

| 任务难度 | 建议回合数 | 每回合时长 | 总录制时间 |
|----------|-----------|-----------|-----------|
| 简单 (推/拉) | 20-30 | 10-20秒 | ~5分钟 |
| 中等 (抓取放置) | 50-100 | 15-30秒 | ~30分钟 |
| 困难 (双臂协作) | 100-200 | 20-40秒 | ~2小时 |

> **经验法则**：数据越多越好。50回合是最低起步线，100回合以上模型才能学得比较稳。

---

## 5. 数据存储结构

### 5.1 存储位置

录制的数据默认保存在 HuggingFace 缓存目录：

```
C:\Users\你的用户名\.cache\huggingface\lerobot\你的用户名\任务名称\
├── meta\
│   ├── info.json             ← 数据集配置 (fps, 特征, 机器人类型)
│   ├── stats.json            ← 统计信息 (均值/标准差/最小/最大)
│   ├── tasks.jsonl           ← 任务描述
│   └── episodes\
│       └── episodes_000000.parquet  ← 回合索引
├── data\
│   └── file-000000.parquet   ← 所有帧数据 (关节角度、动作)
└── videos\
    └── file-000000.mp4       ← 摄像头视频
```

### 5.2 info.json 内容示例

```json
{
    "codebase_version": "v3.0",
    "fps": 30,
    "robot_type": "so101_follower",
    "features": {
        "observation.state": {
            "dtype": "float32",
            "shape": [6],
            "names": {"motors": ["shoulder_pan", "shoulder_lift", "elbow_flex",
                                  "wrist_flex", "wrist_roll", "gripper"]}
        },
        "observation.images.front": {
            "dtype": "video",
            "shape": [480, 640, 3]
        },
        "action": {
            "dtype": "float32",
            "shape": [6]
        }
    }
}
```

### 5.3 数据管理命令

```powershell
# 可视化数据集（查看录制的效果）
lerobot-dataset-viz --repo-id=你的用户名/任务名称 --episode-index=0

# 删除录制不好的回合
lerobot-edit-dataset --repo_id=你的用户名/任务名称 --operation.type=delete_episodes --operation.episode_indices="[0, 2, 5]"

# 回放数据（让机械臂重放录制的动作）
lerobot-replay --robot.type=so101_follower --robot.port=COM28 --robot.id=R12252801 --dataset.repo_id=你的用户名/任务名称 --dataset.episode=0
```

---

## 6. 模型训练

### 6.1 训练 ACT 策略（推荐）

ACT (Action Chunking with Transformers) 是最常用的模仿学习策略：

```powershell
lerobot-train `
    --dataset.repo_id=你的用户名/任务名称 `
    --policy.type=act `
    --policy.device=cuda `
    --output_dir=outputs/train/act_任务名称 `
    --steps=100000 `
    --save_freq=20000 `
    --wandb.enable=false
```

> **没有 GPU？** 把 `--policy.device=cuda` 改成 `--policy.device=cpu`，但训练会非常慢。

### 6.2 训练 Diffusion 策略（备选）

```powershell
lerobot-train `
    --dataset.repo_id=你的用户名/任务名称 `
    --policy.type=diffusion `
    --policy.device=cuda `
    --output_dir=outputs/train/diffusion_任务名称 `
    --steps=100000 `
    --save_freq=20000 `
    --wandb.enable=false
```

### 6.3 重要训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--steps` | 100000 | 训练步数，越多模型学得越好但越慢 |
| `--batch_size` | 8 | 批量大小，显存不够就改小 |
| `--save_freq` | 20000 | 每N步保存一个检查点 |
| `--policy.device` | cuda | 用 GPU 训练，没有 GPU 用 cpu |
| `--wandb.enable` | false | 关闭 wandb 日志（避免弹网页） |

### 6.4 训练输出

训练完成后，输出目录结构如下：

```
outputs/train/act_任务名称/
├── checkpoints/
│   ├── 020000/pretrained_model/   ← 第20000步的模型
│   ├── 040000/pretrained_model/   ← 第40000步的模型
│   └── last/pretrained_model/     ← 最新（最终）的模型
└── train_config.json              ← 训练配置（可用于恢复训练）
```

### 6.5 恢复训练

如果训练中途断了，可以恢复：

```powershell
lerobot-train --config_path=outputs/train/act_任务名称/train_config.json --resume=true
```

### 6.6 显存不足怎么办

```powershell
# 减小批量大小
--batch_size=2

# 减小图像分辨率
--policy.image_size=64
```

---

## 7. 模型评估

训练完模型后，让机械臂自己执行任务，看看学得怎么样：

```powershell
lerobot-record `
    --robot.type=so101_follower `
    --robot.port=COM28 `
    --robot.id=R12252801 `
    --robot.cameras="{front: {type: opencv, index_or_path: 0}}" `
    --dataset.repo_id=你的用户名/eval_任务名称 `
    --dataset.num_episodes=10 `
    --policy.path=outputs/train/act_任务名称/checkpoints/last/pretrained_model
```

> **和训练时录制数据的区别**：加了 `--policy.path`，这样机械臂不再等你操作，而是用训练好的模型自己控制。`num_episodes=10` 是评估10个回合。

---

## 8. 预训练模型

LeRobot 提供了一些在仿真环境上预训练好的模型，可以用来了解模型架构和推理流程。

### 8.1 已下载的模型

| 模型 | 大小 | 输入 | 输出 | CPU推理速度 |
|------|------|------|------|------------|
| `lerobot/act_aloha_sim_transfer_cube_human` | 207MB | 图像+14维状态 | 14维动作 | 0.086秒/帧 |
| `lerobot/diffusion_pusht` | 1.05GB | 图像+2维状态 | 2维动作 | 10秒/帧 |

### 8.2 运行预训练模型（离线演示）

```powershell
conda activate lerobot
cd D:\lerobot

# ACT 模型演示
python -X utf8 voice_robot\run_pretrained.py --model act

# Diffusion 模型演示
python -X utf8 voice_robot\run_pretrained.py --model diffusion
```

> `-X utf8` 是解决 Windows 中文乱码问题，必须加。

### 8.3 下载更多预训练模型（需要网络）

```powershell
# 先设置代理（二选一）
$env:HF_ENDPOINT = "https://hf-mirror.com"
# 或
$env:HTTP_PROXY = "http://127.0.0.1:7897"
$env:HTTPS_PROXY = "http://127.0.0.1:7897"

# 下载 ACT 模型
python -c "from lerobot.policies.act.modeling_act import ACTPolicy; ACTPolicy.from_pretrained('lerobot/act_aloha_sim_transfer_cube_human')"

# 下载 Diffusion 模型
python -c "from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy; DiffusionPolicy.from_pretrained('lerobot/diffusion_pusht')"
```

> **下载后离线使用**：模型下载到本地缓存后，不需要再开梯子。

### 8.4 模型缓存位置

```
C:\Users\你的用户名\.cache\huggingface\hub\
├── models--lerobot--act_aloha_sim_transfer_cube_human\
└── models--lerobot--diffusion_pusht\
```

### 8.5 预训练模型能直接控制 SO101 吗

**不能**。这些预训练模型是在仿真环境或其他机器人上训练的，输入输出维度和 SO101 不匹配。你需要：
1. 用 SO101 录制自己的数据
2. 训练自己的模型
3. 用自己训练的模型控制 SO101

---

## 9. 语音控制机械臂

本项目包含一个语音控制模块，可以让你用说话来指挥机械臂。

### 9.1 安装语音模块

```powershell
pip install openai-whisper sounddevice numpy
```

> Whisper 模型首次运行会自动下载（约 150MB），需要网络。

### 9.2 三种运行模式

```powershell
conda activate lerobot
cd D:\lerobot

# 模式1: 文字命令模式（无需任何硬件，纯键盘输入命令）
python -X utf8 voice_robot\main.py --mode text

# 模式2: 仿真+语音模式（需要麦克风，不需要机械臂）
python -X utf8 voice_robot\main.py --mode sim

# 模式3: 真实机器人模式（需要麦克风+机械臂）
python -X utf8 voice_robot\main.py --mode real --robot_port COM28 --robot_id R12252801
```

### 9.3 支持的语音命令

| 中文 | 英文 | 动作 |
|------|------|------|
| 抓/拿/捡 | grab | 闭合夹爪 |
| 放/松/开 | release/place | 打开夹爪 |
| 推 | push | 向前推 |
| 左 | left | 向左移动 |
| 右 | right | 向右移动 |
| 上 | up | 向上移动 |
| 下 | down | 向下移动 |
| 停/停止 | stop | 停止运行 |
| 复位/回 | home | 回初始位置 |
| 跳舞 | dance | 舞蹈动作 |
| 挥手 | wave | 挥手动作 |

### 9.4 使用训练好的模型控制

训练好自己的策略模型后，可以让语音控制模块使用你的模型：

```powershell
python -X utf8 voice_robot\main.py --mode real --robot_port COM28 --robot_id R12252801 --policy_path=outputs/train/act_任务名称/checkpoints/last/pretrained_model
```

---

## 10. 强化学习

LeRobot 支持 HIL-SERL（人类在环强化学习），让机器人在试错中学习。

### 10.1 安装强化学习依赖

```powershell
pip install -e ".[hilserl]"
```

### 10.2 HIL-SERL 训练流程

```
步骤1: 录制初始演示数据（用第4节的方法录制几十个回合）
    ↓
步骤2: 训练奖励分类器（教会系统区分"做对了"和"做错了"）
    ↓
步骤3: 在线RL训练（机器人自己尝试，做对了给奖励，做错了纠正）
    ↓
步骤4: 人类干预纠正（机器人做错时你按遥控纠正它）
```

### 10.3 配置文件

```
workspace\04_rl\
├── env_config.json               ← RL 环境配置
├── train_config.json             ← RL 训练配置
└── reward_classifier_config.json ← 奖励分类器配置
```

### 10.4 启动训练

```powershell
# 终端1: 启动 Learner（大脑，负责学习）
python -m lerobot.rl.learner --config_path workspace\04_rl\train_config.json

# 终端2: 启动 Actor（身体，负责执行）
python -m lerobot.rl.actor --config_path workspace\04_rl\train_config.json
```

---

## 11. VLA视觉语言模型

VLA = Vision-Language-Action，能把语言指令和视觉画面直接转化为机械臂动作。

### 11.1 可用模型

| 模型 | 最低显存 | 说明 |
|------|---------|------|
| SmolVLA | 4GB | 轻量级，适合入门 |
| pi0 | 8GB | 通用机器人基础模型 |
| pi0.5 | 8GB | 轻量版 |
| GR00T N1.5 | 16GB | NVIDIA 身体动作模型 |

### 11.2 安装 VLA 依赖

```powershell
# SmolVLA
pip install -e ".[smolvla]"

# pi0
pip install -e ".[pi]"

# GR00T
pip install -e ".[groot]"
```

### 11.3 探索 VLA 推理

```powershell
python -X utf8 workspace\scripts\08_vla_inference.py
```

---

## 12. 完整工作流

### 从零到让机械臂自己完成任务

```
步骤1: 安装环境
    conda activate lerobot
    ↓
步骤2: 标定两个机械臂
    lerobot-calibrate --robot.type=so101_follower --robot.port=COM28 --robot.id=R12252801
    lerobot-calibrate --teleop.type=so101_leader --teleop.port=COM27 --teleop.id=L07252801
    ↓
步骤3: 录制数据 (至少50回合)
    lerobot-record --robot.type=so101_follower ... --dataset.repo_id=myuser/grab_block --dataset.num_episodes=50
    ↓
步骤4: 训练模型
    lerobot-train --dataset.repo_id=myuser/grab_block --policy.type=act --policy.device=cuda --steps=100000
    ↓
步骤5: 评估模型
    lerobot-record --robot.type=so101_follower ... --policy.path=outputs/train/.../last/pretrained_model
    ↓
步骤6: 语音控制 (可选)
    python -X utf8 voice_robot\main.py --mode real --policy_path=outputs/train/.../last/pretrained_model
```

---

## 13. 常见问题

### Q: conda activate 报错 "command not found"
不要用 cmd 或普通 PowerShell，使用 **Anaconda PowerShell Prompt**（在开始菜单里搜索）

### Q: pip install -e . 报错
确保你在 `D:\lerobot` 目录下，并且已经 `conda activate lerobot`

### Q: 找不到 COM 端口
1. 检查 USB 线是否插好
2. 打开设备管理器 → 端口(COM和LPT) 看看有没有设备
3. 运行 `lerobot-find-port`

### Q: 标定时报 "There is no status packet!"
1. 检查 USB 线是否松动
2. 确认 COM 端口正确
3. 拔掉重新插，再试一次

### Q: 标定文件找不到 (Calibration file not found)
确保运行遥操作/录制时的 `--robot.id` 和 `--teleop.id` 与标定时一致。标定文件名就是你的 id。

### Q: Hugging Face 下载超时
```powershell
# 使用镜像
$env:HF_ENDPOINT = "https://hf-mirror.com"

# 或使用梯子
$env:HTTP_PROXY = "http://127.0.0.1:7897"
$env:HTTPS_PROXY = "http://127.0.0.1:7897"
```

### Q: Windows 中文乱码 (UnicodeEncodeError)
所有 Python 命令加 `-X utf8`：
```powershell
python -X utf8 你的脚本.py
```

### Q: 训练显存不足 (CUDA out of memory)
```powershell
# 减小批量大小
--batch_size=2

# 减小图像分辨率
--policy.image_size=64
```

### Q: 预训练模型能直接控制 SO101 吗
不能。预训练模型是在仿真/其他机器人上训练的，你需要用 SO101 录制数据并训练自己的模型

### Q: 录制时操作失误怎么办
按 `← 左箭头` 删掉当前回合，重新录制

### Q: 训练需要多长时间
取决于数据量和硬件：
- CPU: 几天到一周（不推荐）
- GPU (RTX 3060): 几小时
- GPU (RTX 4090): 1-2小时

### Q: 训练好的模型效果不好怎么办
1. 增加录制数据（从50回合加到100+回合）
2. 确保每次录制的起始位置和动作一致
3. 增加训练步数（从100000加到200000）
4. 检查摄像头画面是否清晰、光线是否充足

---

*版本: LeRobot v0.4.3 | 适用系统: Windows*
