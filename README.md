# LLM-Pretrain-STF-RL-PRO - 小语言模型完整训练管线

从零构建一个 ~0.1B 参数的小语言模型，涵盖 **Tokenizer 训练 → 数据预处理 → 预训练 → SFT 微调 → GRPO 强化学习 → 交互对话** 的完整流程。

## 项目结构

```
LLM-Pretrain-STF-RL-PRO/
├── model/                        # 模型定义
│   ├── config.py                 # SpongeBobConfig 配置类
│   └── model_spongebob_pro.py    # 模型实现 (Transformer + LLaMA-style)
├── dataset/                      # 数据集
│   ├── preprocess_data.py        # 预训练数据预处理 (jsonl → .bin)
│   ├── pretrain_dataset.py       # 预训练数据集加载器
│   ├── sft_dataset.py            # SFT 对话数据集加载器
│   └── grpo_dataset.py           # GRPO 强化学习数据集加载器
├── train/                        # 训练脚本
│   ├── train_tokenizer.py        # BPE Tokenizer 训练
│   ├── pretrain.py               # 预训练 (支持多卡 DDP)
│   ├── pretrain_without_ddp.py   # 预训练 (单卡)
│   ├── train_sft.py              # SFT 微调
│   ├── train_grpo.py             # GRPO 强化学习训练
│   └── utils.py                  # 工具函数 (学习率调度/DDP初始化等)
├── benchmark/                    # 评测
│   ├── evaluator.py              # Benchmark 评测 (C3 + XCOPA)
│   ├── mini_bench/
│   │   ├── eval.py               # mini_bench 推理 + DeepSeek Judge
│   │   └── run_test.py           # mini_bench 快速测试入口
│   ├── clue_c3_eval_500.jsonl    # C3 评测数据
│   └── xcopa_zh_merged.jsonl     # XCOPA 评测数据
├── tokenizer_15k/                # 已训练好的 Tokenizer (15k 词表)
├── eval.py                       # 交互式对话 Demo
└── README.md
```

## 模型架构

| 特性 | 说明 |
|------|------|
| 架构 | Decoder-only Transformer (LLaMA-style) |
| 参数量 | ~0.1B (h768 × l12, 可配置) |
| 注意力 | Grouped Query Attention (GQA, 12Q/4KV) |
| 位置编码 | RoPE (Rotary Position Embedding) |
| 激活函数 | SwiGLU |
| 归一化 | RMSNorm (Pre-Norm) |
| 加速 | Flash Attention + torch.compile |
| 词表大小 | 15,000 BPE tokens |
| 最大长度 | 32,768 (可配置) |

## 环境依赖

```bash
pip install torch>=2.0 transformers tokenizers datasets openai swanlab numpy tqdm
```

- **PyTorch >= 2.0**：需要 Flash Attention 支持
- **transformers**：Tokenizer 加载
- **tokenizers**：训练 BPE Tokenizer
- **datasets**：SFT/GRPO 数据集高效加载
- **openai**：DeepSeek Judge API 调用 (SFT/GRPO 评测)
- **swanlab**：训练日志可视化和监控
- **tqdm**：数据预处理进度条

## 部署与运行流程

### Step 0：准备原始数据

准备预训练语料，格式为 `jsonl`，每行一个 JSON 对象：

```json
{"text": "这是第一段训练文本。"}
{"text": "这是第二段训练文本。"}
```

### Step 1：训练 Tokenizer

```bash
cd train
# 修改 train_tokenizer.py 中的 DATA_PATH 和 TOKENIZER_DIR 路径
python train_tokenizer.py
```

Token 词汇表大小 15,000（含 15 个特殊 token）：

| ID | Token | 用途 |
|----|-------|------|
| 0 | `<\|endoftext\|>` | 填充/未知 |
| 1 | `<\|im_start\|>` | 对话开始 |
| 2 | `<\|im_end\|>` | 对话结束 |
| 3 | `<think>` | 思考开始 (GRPO) |
| 4 | `</think>` | 思考结束 (GRPO) |
| 5 | `<pad>` | 填充 |
| 6 | `<unk>` | 未知词 |
| 7-14 | system/user/assistant/function 等 | 对话角色标记 |

### Step 2：预训练数据预处理

将原始 `jsonl` 语料转换为高效的 `.bin` 二进制格式：

```bash
cd dataset
python preprocess_data.py \
    --input /path/to/raw_data.jsonl \
    --output /path/to/pretrain_data \
    --tokenizer ../tokenizer_15k \
    --seq_len 512
```

输出文件：
- `pretrain_data.bin`：二进制 token 数组
- `pretrain_data.meta`：元信息（词表大小、chunk 数量等）

### Step 3：预训练

#### 单卡训练

```bash
cd train
python pretrain_without_ddp.py \
    --data_path ../data/pretrain_data/spongebob_pretrain_512 \
    --epochs 2 \
    --batch_size 128 \
    --learning_rate 1e-3 \
    --hidden_size 768 \
    --num_hidden_layers 12 \
    --save_dir ../pretrain_out/exp_1 \
    --use_swanlab 1
```

#### 多卡 DDP 训练

```bash
cd train
torchrun --nproc_per_node=4 pretrain.py \
    --data_path ../data/pretrain_data/spongebob_pretrain_512 \
    --epochs 2 \
    --batch_size 128 \
    --learning_rate 1e-3 \
    --hidden_size 768 \
    --num_hidden_layers 12 \
    --save_dir ../pretrain_out/exp_1 \
    --use_swanlab 1
```

预训练关键参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_path` | (必填) | 预处理后的 .bin 文件路径 |
| `--epochs` | 2 | 训练轮数 |
| `--batch_size` | 128 | 单卡 batch size |
| `--learning_rate` | 1e-3 | 初始学习率 |
| `--hidden_size` | 768 | 隐藏层维度 |
| `--num_hidden_layers` | 12 | Transformer 层数 |
| `--max_seq_len` | 512 | 序列长度 |
| `--save_dir` | `../pretrain_out/exp_mini` | 模型保存目录 |
| `--save_interval` | 3000 | 每隔多少步保存 checkpoint |
| `--from_weight` | `none` | 基于已有权重继续训练 |
| `--from_resume` | 0 | 是否自动检测并续训 |
| `--use_swanlab` | 1 | 是否使用 SwanLab 监控 |
| `--eval_bench` | 1 | 是否启用 benchmark 评测 |
| `--eval_interval` | 1000 | 评测间隔步数 |

### Step 4：SFT 微调

基于预训练权重进行监督微调，学习对话能力。

SFT 数据格式 (`jsonl`)：

```json
{"conversations": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！有什么可以帮助你的？"}]}
```

**关键**：只计算 assistant 部分的 loss，user 部分被 mask。

```bash
cd train
torchrun --nproc_per_node=4 train_sft.py \
    --data_path /path/to/sft_data.jsonl \
    --tokenizer_path ../tokenizer_15k \
    --from_weight ../pretrain_out/exp_1/h768_l12_bs128_lr0.001/global_step_5779/pretrain_768.pth \
    --epochs 2 \
    --batch_size 128 \
    --learning_rate 2e-5 \
    --hidden_size 768 \
    --num_hidden_layers 12 \
    --save_dir ../out_sft/exp_1 \
    --enable_eval 1 \
    --eval_interval 1000 \
    --judge_api_key sk-your-deepseek-key
```

SFT 关键参数（与预训练不同的）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_path` | (必填) | SFT 对话数据 jsonl 路径 |
| `--from_weight` | (必填) | 预训练权重 .pth 文件路径 |
| `--learning_rate` | 2e-5 | SFT 推荐 1e-5 ~ 1e-4 |
| `--epochs` | 2 | SFT 推荐 2-3 epoch |
| `--save_weight` | `sft` | 保存权重前缀 |
| `--save_dir` | `../out_sft/exp_1` | SFT 模型保存目录 |
| `--enable_eval` | 0 | 是否启用 mini_bench 评测 |
| `--eval_interval` | 1000 | 评测间隔步数 |
| `--judge_api_key` | (空) | DeepSeek API Key |
| `--judge_model` | `deepseek-chat` | Judge 模型名 |

### Step 5：GRPO 强化学习训练

在 SFT 模型基础上，使用 GRPO (Group Relative Policy Optimization) 算法进行强化学习训练，让模型学会"先思考再回答"。

GRPO 数据格式 (`jsonl`)：

```json
{"id": 1, "category": "开放问答", "prompt": "请解释什么是机器学习"}
```

训练流程：
1. 对每条 prompt 生成 N 个 response（`num_generations` 组内采样）
2. 格式检查：验证 `<think>\n...\n</think>\n...` 格式
3. 格式正确则调用 DeepSeek Judge 评分（fluency / factuality / instruction_following）
4. 格式错误则 reward=0
5. 计算组内优势函数，进行 GRPO 策略更新

```bash
cd train
torchrun --nproc_per_node=4 train_grpo.py \
    --data_path ../benchmark/mini_bench/100miniSponge.jsonl \
    --tokenizer_path ../tokenizer_15k \
    --sft_model_path ../out_sft/exp_1/h768_l12_bs128_lr2e-05/global_step_5930/sft_768.pth \
    --epochs 900 \
    --batch_size 16 \
    --learning_rate 5e-7 \
    --hidden_size 768 \
    --num_hidden_layers 12 \
    --save_dir ../out_grpo/exp_1 \
    --num_generations 4 \
    --beta 0.05 \
    --judge_api_key sk-your-deepseek-key \
    --max_gen_len 512
```

GRPO 关键参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--sft_model_path` | (必填) | SFT 模型权重 .pth 路径 |
| `--num_generations` | 4 | 每个 prompt 生成多少个 response |
| `--beta` | 0.05 | KL 散度惩罚系数 |
| `--max_gen_len` | 512 | 生成最大长度 |
| `--max_seq_len` | 128 | prompt 最大长度 |
| `--judge_api_key` | (空) | DeepSeek API Key |
| `--judge_model` | `deepseek-chat` | Judge 模型名 |
| `--learning_rate` | 5e-7 | GRPO 学习率 |
| `--save_interval` | 20 | checkpoint 保存间隔 |

### Step 6：交互式对话

```bash
python eval.py \
    --model_path ../out_grpo/exp_1/h768_l12_bs16_lr5e-07/global_step_XXX/grpo_768.pth \
    --tokenizer_path ./tokenizer_15k \
    --model_type sft \
    --hidden_size 768 \
    --num_hidden_layers 12 \
    --multi_turn        # 多轮对话模式 (可选)
```

对话参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model_path` | (必填) | .pth 权重文件路径 |
| `--tokenizer_path` | `./tokenizer_15k` | Tokenizer 路径 |
| `--model_type` | `sft` | sft/pretrain |
| `--multi_turn` | False | 是否保留对话历史 |
| `--temperature` | 0.2 | 生成温度 |
| `--top_p` | 0.7 | nucleus 采样阈值 |
| `--max_new_tokens` | 2048 | 最大生成长度 |

---

## 需要替换的 API Key

### 1. SwanLab API Key（训练监控）

以下 4 个文件中的 SwanLab Key 需要替换成你自己的：

| 文件 | 行号 | 说明 |
|------|------|------|
| `train/pretrain.py` | 191 | 预训练(DDP) SwanLab 登录 |
| `train/pretrain_without_ddp.py` | 149 | 预训练(单卡) SwanLab 登录 |
| `train/train_sft.py` | 185 | SFT 训练 SwanLab 登录 |
| `train/train_grpo.py` | 460 | GRPO 训练 SwanLab 登录 |

**修改方式**：将各文件中的 `swanlab.login(api_key="***")` 替换为你的 Key：

```python
swanlab.login(api_key="你的 SwanLab API Key")
```

> 获取 SwanLab API Key：注册 [swanlab.cn](https://swanlab.cn) → 个人设置 → API Key。

### 2. DeepSeek API Key（SFT / GRPO 评测）

用于 SFT 的 mini_bench 评测和 GRPO 的 Judge 评分。

**方式一：命令行传参（推荐）**

```bash
# SFT 评测
python train_sft.py ... --judge_api_key sk-your-deepseek-api-key

# GRPO 评测
python train_grpo.py ... --judge_api_key sk-your-deepseek-api-key
```

**方式二：环境变量**

```bash
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "sk-your-deepseek-api-key"

# Linux / macOS
export DEEPSEEK_API_KEY="sk-your-deepseek-api-key"
```

代码中已通过 `os.environ.get("DEEPSEEK_API_KEY", "")` 读取环境变量（见 `benchmark/mini_bench/eval.py` 第 148 行），无需修改代码。

> 获取 DeepSeek API Key：注册 [platform.deepseek.com](https://platform.deepseek.com) → API Keys。

---

## 评测说明

### Benchmark 评测（预训练阶段）

在预训练过程中每隔 `--eval_interval` 步自动运行：

- **C3**：中文阅读理解多选题 (500 条)
- **XCOPA**：中文因果推理二选一

评测指标：Accuracy

### Mini Benchmark 评测（SFT / GRPO 阶段）

使用 100 条中文问题，通过 DeepSeek API 从三个维度评分：

- **fluency**：回答是否流畅、语言自然
- **factuality**：回答是否准确、符合事实
- **instruction_following**：是否正确理解并遵循指令

**注意**：mini_bench 评测需要 DeepSeek API Key，请确保 Key 配置正确。

---

## 自定义模型大小

通过在训练时调整 `--hidden_size` 和 `--num_hidden_layers` 可改变模型规模。标准配置：

| 规格 | hidden_size | num_layers | 参数量 (约) |
|------|-------------|------------|-------------|
| 0.05B | 512 | 8 | ~50M |
| **0.1B** (默认) | **768** | **12** | **~100M** |
| 0.3B | 1024 | 24 | ~300M |

模型 checkpoint 会自动按 `h{hidden_size}_l{num_layers}_bs{batch_size}_lr{learning_rate}` 命名子目录。

---

## 依赖项

```
torch >= 2.0.0
transformers >= 4.30.0
tokenizers >= 0.13.0
datasets >= 2.12.0
openai >= 1.0.0
swanlab
numpy >= 1.20.0
tqdm >= 4.60.0
```
