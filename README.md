# 大语言模型 LoRA 微调工具

一个完整的大语言模型微调工具，支持小参数量模型（1.5B/3B/7B）的LoRA微调，适配AutoDL等GPU算力平台。

## 📋 目录
- [硬件要求](#硬件要求)
- [软件环境](#软件环境)
- [快速开始](#快速开始)
- [数据准备](#数据准备)
- [模型训练](#模型训练)
- [模型推理](#模型推理)
- [配置说明](#配置说明)
- [常见问题](#常见问题)

---

## 💻 硬件要求

| 模型大小 | 显存需求 (4-bit量化) | 推荐GPU |
|---------|---------------------|---------|
| 1.5B | 3-4 GB | RTX 3060, RTX 4060, A10G |
| 3B | 5-6 GB | RTX 3070, RTX 4070, A10G |
| 7B | 8-10 GB | RTX 3080, RTX 4080, A10, A10G |
| 13B | 14-16 GB | RTX 3090, RTX 4090, A100 |

**推荐配置 (AutoDL)**:
- GPU: RTX 4090 / A10 / A100
- 显存: 24GB+ (推荐)
- 镜像: PyTorch 2.x + CUDA 12.8

---

## 🔧 软件环境

### 必需环境
- Python 3.8+
- PyTorch 2.8+
- CUDA 12.4+ (推荐 12.8.1)
- cuDNN

### 依赖库
```bash
pip install -r requirements.txt
```

主要依赖:
- `torch` - PyTorch深度学习框架
- `transformers` - HuggingFace模型库
- `peft` - 参数高效微调 (LoRA)
- `bitsandbytes` - 4-bit/8-bit量化
- `datasets` - 数据集处理
- `trl` - Transformer强化学习
- `faker` - 合成数据生成
- `pyyaml` - 配置文件处理

---

## 🚀 快速开始

### 方式一: 一键部署 (推荐)

```bash
# 给脚本添加执行权限
chmod +x setup.sh

# 运行交互式菜单
./setup.sh

# 或一键执行全部流程
./setup.sh --all
```

### 方式二: 分步执行

#### 1. 检查环境
```bash
python utils.py
```

#### 2. 安装依赖
```bash
pip install -r requirements.txt
```

#### 3. 生成数据
```bash
# 交互式模式 (推荐)
python generate_data.py --interactive

# 或自动模式 (生成5万条数据)
python generate_data.py --count 50000 --format mixed
```

#### 4. 开始训练
```bash
# 交互式模式 (推荐)
python train.py --interactive

# 或使用配置文件
python train.py
```

#### 5. 推理测试
```bash
# 对话模式
python inference.py --chat --interactive

# 单次测试
python inference.py --prompt "你好，请介绍一下自己"
```

---

## 📊 数据准备

### 数据格式

本工具支持两种主流数据格式:

#### 1. Alpaca格式 (单轮指令)
```json
{
    "instruction": "用Python写一个冒泡排序函数",
    "input": "",
    "output": "def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n-i-1):\n            if arr[j] > arr[j+1]:\n                arr[j], arr[j+1] = arr[j+1], arr[j]\n    return arr",
    "topic": "代码生成"
}
```

#### 2. ShareGPT格式 (多轮对话)
```json
{
    "conversations": [
        {"from": "human", "value": "我想学习Python，应该从哪里开始？"},
        {"from": "gpt", "value": "学习Python可以从以下步骤开始：1. 基础语法... 2. 数据结构... 3. 实际项目..."},
        {"from": "human", "value": "有什么好的学习资源推荐吗？"},
        {"from": "gpt", "value": "推荐资源：Python官方文档、菜鸟教程、B站入门视频..."}
    ],
    "topic": "技术咨询"
}
```

### 数据生成

#### 内置数据生成器
本工具提供了完整的数据生成器，可以生成以下类型的数据：

| 数据类型 | 说明 | 示例 |
|---------|------|------|
| 技术问答 | 编程、技术问题 | "如何在Python中实现文件读写？" |
| 日常对话 | 生活、服务类对话 | "今天天气怎么样？" |
| 知识科普 | 科学、历史知识 | "解释人工智能的历史" |
| 创意写作 | 故事、散文创作 | "写一篇关于未来城市的短文" |
| 翻译任务 | 中英互译 | "将以下中文翻译成英文" |
| 数学推理 | 数学问题 | "计算 123 + 456 = ?" |
| 代码生成 | 编程代码 | "用Python写一个快速排序" |
| 情感分析 | 情感分类 | "分析这段文本的情感倾向" |
| 文本摘要 | 摘要生成 | "为以下文章写一个摘要" |
| 问题分类 | 意图识别 | "这个问题属于哪个类别？" |

#### 生成5万条数据

**方法1: 交互式 (推荐)**
```bash
python generate_data.py --interactive
```

按照提示操作：
1. 选择数据格式 (推荐混合格式)
2. 输入数据量 (默认50000)
3. 设置验证集比例 (默认10%)
4. 确认开始生成

**方法2: 命令行**
```bash
# 生成5万条混合格式数据，10%作为验证集
python generate_data.py --count 50000 --format mixed --val-split 0.1

# 生成Alpaca格式
python generate_data.py --count 50000 --format alpaca

# 生成ShareGPT多轮对话格式
python generate_data.py --count 50000 --format sharegpt
```

### 自定义数据

如果您有自己的数据，需要按照以下格式准备：

#### 1. 创建数据目录
```bash
mkdir -p data
```

#### 2. 准备JSONL文件

**train.jsonl (训练集)**
```json
{"instruction": "问题1", "input": "", "output": "回答1"}
{"instruction": "问题2", "input": "输入2", "output": "回答2"}
...
```

**val.jsonl (验证集，可选)**
```json
{"instruction": "验证问题1", "input": "", "output": "验证回答1"}
...
```

#### 3. 修改配置文件

编辑 `config.yaml` 中的 `data` 部分：
```yaml
data:
  train_file: "./data/train.jsonl"
  val_file: "./data/val.jsonl"
  test_size: 0.1
  format:
    type: "alpaca"  # 或 "sharegpt"
```

---

## 🎯 模型训练

### 支持的模型

| 模型名称 | 参数大小 | 推荐场景 |
|---------|---------|---------|
| `qwen/Qwen2-1.5B-Instruct` | 1.5B | 快速实验、低显存 |
| `qwen/Qwen2-3B-Instruct` | 3B | 平衡性能和速度 |
| `qwen/Qwen2-7B-Instruct` | 7B | 推荐用于生产 |
| `meta-llama/Llama-3-8B-Instruct` | 8B | 英文效果好 |
| `mistralai/Mistral-7B-Instruct-v0.2` | 7B | 轻量高效 |
| `google/gemma-2b-it` | 2B | Google开源 |
| `THUDM/chatglm3-6b` | 6B | 中文优化 |

**默认模型**: `qwen/Qwen2-1.5B-Instruct` (推荐用于快速实验)

### 训练流程

#### 1. 修改配置

编辑 `config.yaml` 配置文件：

```yaml
# 模型配置
model:
  model_name_or_path: "qwen/Qwen2-1.5B-Instruct"  # 模型名称
  load_in_4bit: true  # 启用4-bit量化 (大幅减少显存)

# LoRA配置
lora:
  r: 16  # LoRA秩 (越大效果越好，但参数越多)
  lora_alpha: 32  # 缩放因子 (通常是r的2倍)
  lora_dropout: 0.05  # Dropout防止过拟合

# 训练配置
training:
  output_dir: "./outputs"  # 输出目录
  num_train_epochs: 3  # 训练轮数
  per_device_train_batch_size: 4  # 批次大小 (根据显存调整)
  gradient_accumulation_steps: 4  # 梯度累积
  learning_rate: 2e-4  # 学习率
  max_seq_length: 2048  # 最大序列长度
```

#### 2. 开始训练

**交互式模式 (推荐)**
```bash
python train.py --interactive
```

**自动模式**
```bash
python train.py
```

#### 3. 训练输出

训练完成后，`outputs` 目录结构：
```
outputs/
├── lora_model/          # LoRA权重 (可继续训练)
│   ├── adapter_config.json
│   ├── adapter_model.bin
│   └── tokenizer_config.json
├── merged_model/        # 合并后的完整模型 (用于推理)
│   ├── config.json
│   ├── model.safetensors
│   └── tokenizer files
└── logs/               # 训练日志
```

### LoRA原理说明

**什么是LoRA?**
LoRA (Low-Rank Adaptation) 是一种参数高效微调方法：
- 不更新整个模型的参数
- 只训练少量的低秩矩阵
- 显存占用减少80%以上
- 训练速度提升数倍

**为什么用LoRA?**
```
完整微调 (7B模型): 需要 ~80GB 显存
LoRA微调 (7B模型): 需要 ~8GB 显存 (4-bit量化)
```

---

## 🤖 模型推理

### 推理方式

#### 1. 对话模式
```bash
python inference.py --chat --interactive
```

进入交互式对话界面：
```
你好，我是AI助手。输入 'quit' 退出。

你: 你好，请介绍一下自己
助手: 你好！我是一个经过微调的大语言模型...

你: 用Python写一个快速排序
助手: 以下是Python实现的快速排序：...
```

#### 2. 单次测试
```bash
python inference.py --prompt "用Python写一个快速排序函数"
```

#### 3. 加载自定义模型
```bash
# 加载LoRA模型
python inference.py --lora ./outputs/lora_model --chat

# 加载合并后的模型
python inference.py --model ./outputs/merged_model --chat
```

### 推理参数

编辑 `config.yaml` 中的 `inference` 部分：
```yaml
inference:
  max_new_tokens: 512     # 最大生成token数
  temperature: 0.7         # 温度 (0=确定性, 1=随机性)
  top_p: 0.9               # 核采样参数
  repetition_penalty: 1.1  # 重复惩罚
```

---

## ⚙️ 配置说明

### 完整配置文件 (config.yaml)

```yaml
# ============================================================
# 模型配置
# ============================================================
model:
  model_name_or_path: "qwen/Qwen2-1.5B-Instruct"
  
  # 4-bit量化配置
  load_in_4bit: true
  load_in_8bit: false
  bnb_4bit_use_double_quant: true
  bnb_4bit_quant_type: "nf4"
  bnb_4bit_compute_dtype: "bfloat16"

# ============================================================
# LoRA配置
# ============================================================
lora:
  r: 16                    # LoRA秩 (8-64)
  lora_alpha: 32           # 缩放因子
  lora_dropout: 0.05       # Dropout
  bias: "none"
  task_type: "CAUSAL_LM"
  target_modules:          # 需要训练的模块
    - "q_proj"
    - "v_proj"
    - "k_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"

# ============================================================
# 训练配置
# ============================================================
training:
  output_dir: "./outputs"
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  weight_decay: 0.01
  logging_steps: 10
  save_steps: 100
  save_total_limit: 3
  fp16: true
  max_grad_norm: 0.3
  warmup_ratio: 0.03
  lr_scheduler_type: "cosine"
  optim: "paged_adamw_32bit"
  max_seq_length: 2048

# ============================================================
# 数据配置
# ============================================================
data:
  train_file: "./data/train.jsonl"
  val_file: "./data/val.jsonl"
  test_size: 0.1
  
  format:
    type: "alpaca"  # 可选: "alpaca", "sharegpt", "custom"

# ============================================================
# 数据生成配置
# ============================================================
data_generation:
  output_dir: "./data"
  total_samples: 50000
  val_split: 0.1
  
  topics:
    - "技术问答"
    - "日常对话"
    - "知识科普"
    - "创意写作"
    - "翻译任务"
    - "数学推理"
    - "代码生成"
    - "情感分析"
    - "文本摘要"
    - "问题分类"

# ============================================================
# 推理配置
# ============================================================
inference:
  max_new_tokens: 512
  temperature: 0.7
  top_p: 0.9
  repetition_penalty: 1.1
```

---

## 🔍 常见问题

### Q1: CUDA内存不足怎么办？

**解决方案:**
1. 减小批次大小
```yaml
training:
  per_device_train_batch_size: 2  # 从4改为2
  gradient_accumulation_steps: 8   # 增加梯度累积
```

2. 减小最大序列长度
```yaml
training:
  max_seq_length: 1024  # 从2048改为1024
```

3. 使用更小的模型
```yaml
model:
  model_name_or_path: "qwen/Qwen2-1.5B-Instruct"  # 改用1.5B
```

### Q2: 模型下载太慢怎么办？

**解决方案:**

1. 使用HuggingFace镜像
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

2. 提前下载模型到本地
```bash
# 使用huggingface-cli下载
pip install huggingface_hub
huggingface-cli download qwen/Qwen2-1.5B-Instruct --local-dir ./models/Qwen2-1.5B-Instruct

# 修改配置
model:
  model_name_or_path: "./models/Qwen2-1.5B-Instruct"
```

### Q3: 如何在AutoDL上部署？

**步骤:**

1. 创建实例
   - 选择GPU: RTX 4090 / A10 / A100
   - 选择镜像: PyTorch 2.8+ + CUDA 12.8

2. 上传代码
```bash
# 在本地压缩
zip -r finetune.zip finetune/

# 在AutoDL上解压
unzip finetune.zip
cd finetune
```

3. 安装依赖
```bash
pip install -r requirements.txt
```

4. 设置HuggingFace镜像（如果需要）
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

5. 运行训练
```bash
./setup.sh --all
```

### Q4: 训练效果不好怎么办？

**可能的原因和解决方案:**

1. **数据质量问题**
   - 检查数据格式是否正确
   - 增加数据多样性
   - 清理重复或错误的数据

2. **训练参数问题**
   - 增加训练轮数: `num_train_epochs: 5`
   - 调整学习率: `learning_rate: 1e-4 或 3e-4`
   - 增加LoRA秩: `r: 32 或 64`

3. **数据量不足**
   - 生成更多数据 (10万+)
   - 使用高质量的开源数据集

### Q5: 如何合并LoRA权重？

**方法1: 训练时自动合并**
训练完成后，脚本会自动合并模型到 `./outputs/merged_model/`

**方法2: 单独合并**
```bash
python train.py --merge-only
```

---

## 📁 项目结构

```
finetune/
├── config.yaml          # 主配置文件
├── requirements.txt     # Python依赖
├── setup.sh             # 一键部署脚本
├── generate_data.py     # 数据生成脚本
├── train.py             # 训练脚本
├── inference.py         # 推理脚本
├── utils.py             # 辅助工具
├── README.md            # 本文档
├── data/                # 数据目录
│   ├── train.jsonl      # 训练数据
│   └── val.jsonl        # 验证数据
└── outputs/             # 输出目录
    ├── lora_model/      # LoRA权重
    ├── merged_model/    # 合并后的模型
    └── logs/            # 训练日志
```

---

## 📚 参考资源

### 官方文档
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
- [PEFT (参数高效微调)](https://huggingface.co/docs/peft/)
- [TRL (Transformer Reinforcement Learning)](https://huggingface.co/docs/trl/)

### 推荐模型
- [Qwen2 (阿里云)](https://huggingface.co/qwen)
- [Llama 3 (Meta)](https://huggingface.co/meta-llama)
- [Mistral](https://huggingface.co/mistralai)
- [Gemma (Google)](https://huggingface.co/google)

### 开源数据集
- [Alpaca数据集](https://github.com/tatsu-lab/stanford_alpaca)
- [ShareGPT数据集](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)
- [医疗数据集](https://huggingface.co/datasets)

---

## 📄 许可证

MIT License

---

## 🤝 贡献

欢迎提交Issue和Pull Request！

---

## ⚠️ 免责声明

本工具仅供学习和研究使用。使用本工具进行模型训练和推理时，请遵守相关法律法规和模型许可协议。
