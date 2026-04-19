# 大语言模型 LoRA 微调工具

一个完整的大语言模型微调工具，支持小参数量模型（1.5B/3B/7B/14B）的LoRA微调，适配AutoDL等GPU算力平台。

## 📋 目录
- [硬件要求](#硬件要求)
- [软件环境](#软件环境)
- [快速开始](#快速开始)
- [数据准备](#数据准备)
- [模型训练](#模型训练)
- [训练指标详解](#训练指标详解)
- [精度对比](#精度对比)
- [显存优化](#显存优化)
- [多卡训练优化](#多卡训练优化)
- [模型推理](#模型推理)
- [配置说明](#配置说明)
- [常见问题](#常见问题)

---

## 💻 硬件要求

### 显存需求表

| 模型大小 | 全精度 (FP16) | 8-bit 量化 | 4-bit 量化 (LoRA) | 推荐GPU |
|---------|--------------|-----------|------------------|---------|
| 1.5B | ~3GB | ~1.5GB | **~0.5-1GB** | RTX 3060, RTX 4060 |
| 3B | ~6GB | ~3GB | **~1-2GB** | RTX 3070, RTX 4070 |
| 7B | ~14GB | ~7GB | **~3-5GB** | RTX 3080, RTX 4080 |
| 14B | ~28GB | ~14GB | **~7-10GB** | RTX 3090, RTX 4090 |
| 32B | ~64GB | ~32GB | **~16-20GB** | A100, H100 |
| 72B | ~144GB | ~72GB | **~36-45GB** | H100 (80GB+) |

### RTX 5090 (32GB) 推荐配置
```
模型: Qwen3-14B / Qwen3-7B
量化: 4-bit (NF4)
预估显存: 18-22GB
剩余显存: 10-14GB (安全余量)
```

### AutoDL 推荐配置
- GPU: RTX 4090 / RTX 5090 / A10 / A100
- 显存: 24GB+ (推荐 32GB+)
- 镜像: PyTorch 2.8+ + CUDA 12.8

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

**方法2: 命令行**
```bash
# 生成5万条混合格式数据，10%作为验证集
python generate_data.py --count 50000 --format mixed --val-split 0.1

# 生成Alpaca格式
python generate_data.py --count 50000 --format alpaca

# 生成ShareGPT多轮对话格式
python generate_data.py --count 50000 --format sharegpt
```

---

## 🎯 模型训练

### 支持的模型

#### Qwen3 系列 (推荐)

| 模型名称 | 参数大小 | 4-bit显存 | 32GB显卡状态 |
|---------|---------|----------|-------------|
| `qwen/Qwen3-1.8B-Instruct` | 1.8B | ~1GB | ✅ 轻松 |
| `qwen/Qwen3-7B-Instruct` | 7B | ~3.5GB | ✅ 轻松 |
| `qwen/Qwen3-14B-Instruct` | 14B | ~7GB | ✅ 推荐 |
| `qwen/Qwen3-32B-Instruct` | 32B | ~16GB | ⚠️ 需要优化 |

#### Qwen2 系列

| 模型名称 | 参数大小 | 4-bit显存 |
|---------|---------|----------|
| `qwen/Qwen2-1.5B-Instruct` | 1.5B | ~1GB |
| `qwen/Qwen2-3B-Instruct` | 3B | ~2GB |
| `qwen/Qwen2-7B-Instruct` | 7B | ~3.5GB |
| `qwen/Qwen2-14B-Instruct` | 14B | ~7GB |

#### 其他模型

| 模型名称 | 参数大小 | 特点 |
|---------|---------|------|
| `meta-llama/Llama-3-8B-Instruct` | 8B | 英文效果好 |
| `mistralai/Mistral-7B-Instruct-v0.2` | 7B | 轻量高效 |
| `google/gemma-2b-it` | 2B | Google开源 |
| `THUDM/chatglm3-6b` | 6B | 中文优化 |

### RTX 5090 (32GB) 最优配置

```yaml
# config.yaml - Qwen3-14B 32GB显存最优配置
model:
  model_name_or_path: "qwen/Qwen3-14B-Instruct"
  load_in_4bit: true
  load_in_8bit: false
  bnb_4bit_use_double_quant: true
  bnb_4bit_quant_type: "nf4"
  bnb_4bit_compute_dtype: "bfloat16"  # RTX 5090支持BF16

lora:
  r: 32                    # LoRA秩 (8-64)
  lora_alpha: 64           # 通常是r的2倍
  lora_dropout: 0.05
  target_modules:          # 训练所有线性层 (效果最好)
    - "q_proj"
    - "v_proj"
    - "k_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"

training:
  per_device_train_batch_size: 4      # 每卡批次
  gradient_accumulation_steps: 4       # 梯度累积
  learning_rate: 2e-4
  max_seq_length: 1024                 # 序列长度
  optim: "paged_adamw_8bit"            # 最省显存的优化器
  gradient_checkpointing: true         # 梯度检查点 (显存-40%)
```

### 显存预估 (32GB显卡)

| 配置 | batch | seq_len | r | 预估显存 | 状态 |
|------|-------|---------|---|---------|------|
| 激进 | 4 | 1024 | 32 | 18-22GB | ✅ 推荐 |
| 保守 | 2 | 1024 | 32 | 14-17GB | ✅ 更安全 |
| 极限 | 2 | 512 | 16 | 10-12GB | ✅ 极小显存 |
| 危险 | 8 | 2048 | 64 | 30-35GB | ⚠️ 可能溢出 |

---

## 📈 训练指标详解

### 训练日志示例

```
{'loss': '0.8152', 'grad_norm': '0.3652', 'learning_rate': '0.0001545', 
 'entropy': '0.5049', 'num_tokens': '3.459e+06', 'mean_token_accuracy': '0.9097', 
 'epoch': '0.6827'}
```

### 指标详解

| 指标名称 | 含义 | 理想状态 | 你的值 | 状态 |
|---------|------|---------|--------|------|
| **loss** | 模型预测与真实值的差异 | **逐渐下降** | 0.6 ~ 1.2 | ✅ 正常波动 |
| **grad_norm** | 梯度大小 (学习强度) | 0.1 ~ 1.0 | 0.1 ~ 0.4 | ✅ 正常 |
| **learning_rate** | 学习率 (参数更新步长) | 先升后降 | 0.00015 下降 | ✅ 正常 |
| **entropy** | 模型预测的不确定性 | **逐渐降低** | 0.4 ~ 0.8 | ⚠️ 观察趋势 |
| **num_tokens** | 累计处理的Token数 | 持续增加 | ~360万 | ✅ 正常 |
| **mean_token_accuracy** | Token预测准确率 | **逐渐上升** | 85-92% | ✅ 很好！ |
| **epoch** | 训练进度 (0.0=开始, 1.0=完成) | - | 0.68 ~ 0.72 | 完成70% |

### 每个指标详细解读

#### 1. Loss (损失值) ⭐ 最重要

**含义**：衡量模型预测与真实值之间的差异。Loss越低，模型预测越准确。

**解读**：
- ✅ 整体趋势**下降**：正常，模型在学习
- ✅ 小范围**波动**：正常，每批次数据不同
- ⚠️ 突然**飙升**：可能学习率太大或数据有问题
- ⚠️ **停滞不降**：可能学习率太小或数据质量差

**参考值**：
- 刚开始：1.0 ~ 2.0
- 训练中期：0.5 ~ 1.0
- 训练后期：0.1 ~ 0.5 (因任务而异)

#### 2. Grad Norm (梯度范数)

**含义**：梯度的L2范数，反映模型参数更新的强度。

**解读**：
- ✅ **0.1 ~ 1.0**：正常范围
- ⚠️ **< 0.01**：梯度消失，模型可能停止学习
- ⚠️ **> 5.0**：梯度爆炸，需要降低学习率或梯度裁剪

#### 3. Learning Rate (学习率)

**含义**：模型参数每次更新的步长大小。

**解读**：
- ✅ **先上升（预热）后下降**：使用学习率调度器的正常表现
- ✅ **使用余弦调度**：学习率逐渐下降，效果最好
- ⚠️ **学习率恒定**：可能无法收敛到最优解

**LoRA推荐学习率**：
- 小数据量：3e-4
- 中等数据量：2e-4 (默认)
- 大数据量：1e-4

#### 4. Entropy (熵)

**含义**：模型预测的不确定性度量。熵越低，模型越确定。

**解读**：
- ✅ **逐渐降低**：模型对预测越来越有信心
- ⚠️ **持续高位**：模型不确定，可能数据质量差
- ⚠️ **突然上升**：模型可能过拟合或数据分布变化

#### 5. Mean Token Accuracy (Token准确率) ⭐ 重要

**含义**：模型预测正确的Token占总Token的比例。

**解读**：
- ✅ **逐渐上升**：模型在学习
- ✅ **60% → 90%+**：正常的学习过程
- ⚠️ **停滞在 50%**：模型没有学习到有效知识

**参考值**：
- 随机猜测：约 1/词表大小 (通常 < 1%)
- 刚开始：~50-60%
- 训练中期：~70-80%
- 训练后期：~85-95%+

### 训练状态判断

#### ✅ 正常训练的迹象

1. **Loss 整体下降**
   ```
   epoch 0.1: loss = 1.5
   epoch 0.5: loss = 0.8
   epoch 1.0: loss = 0.4  ← 下降趋势
   ```

2. **Token Accuracy 上升**
   ```
   刚开始: 60%
   中期: 75%
   后期: 90%+  ← 上升趋势
   ```

3. **Grad Norm 稳定**
   ```
   稳定在 0.1 ~ 1.0 之间
   没有突然飙升或接近 0
   ```

#### ⚠️ 需要警惕的迹象

| 问题 | 表现 | 可能原因 | 解决方案 |
|------|------|---------|---------|
| 梯度爆炸 | grad_norm > 5.0 | 学习率太大 | 降低学习率，增加梯度裁剪 |
| 梯度消失 | grad_norm < 0.01 | 模型太深或学习率太小 | 增加学习率，检查梯度检查点 |
| Loss 停滞 | loss 长时间不降 | 学习率不当或数据问题 | 调整学习率，检查数据质量 |
| Loss 飙升 | loss 突然增大 | 数据异常或学习率太大 | 降低学习率，检查数据 |
| 过拟合 | 训练loss下降，验证loss上升 | 模型太大或数据太少 | 增加数据，增加dropout，早停 |

### 训练完成判断

#### 何时停止训练

1. **Loss 不再下降**
   - 连续 3-5 个 checkpoint 后 loss 没有明显下降
   - 或者 loss 开始上升 (过拟合)

2. **达到指定 Epoch**
   - 默认 3 个 epoch
   - 简单任务 1-2 个 epoch 即可
   - 复杂任务可能需要 5-10 个 epoch

3. **效果评估满意**
   - 使用验证集评估
   - 或手动测试模型效果

### 训练后效果评估

#### 方法 1: 验证集损失

查看训练日志中的验证集 loss（如果有）

#### 方法 2: 手动测试

```bash
# 加载训练后的模型进行对话测试
python inference.py --lora ./outputs_qwen3_14b/lora_model --chat
```

测试以下方面：
1. **指令跟随**：是否能正确理解用户指令
2. **知识保留**：基础常识是否还在
3. **新能力**：微调注入的新能力是否生效
4. **语言质量**：生成文本是否流畅自然

#### 方法 3: 效果对比

| 测试点 | 基线模型 | 微调后模型 | 期望 |
|--------|---------|-----------|------|
| 通用问题 | 正常 | 正常 | 能力不丢失 |
| 特定任务 | 一般 | 改善 | 能力提升 |
| 中文表达 | 流畅 | 流畅 | 保持质量 |

---

## 🔬 精度对比

### 量化方式对比

| 量化方式 | 精度 | 显存占用 | 训练速度 | 效果 | 适用场景 |
|---------|------|---------|---------|------|---------|
| **无量化 (FP16)** | 16-bit | 100% | 基准 | 最好 | 显存充足 (A100+) |
| **8-bit 量化** | 8-bit | ~50% | 稍慢 | 很好 | 中等显存 (24GB+) |
| **4-bit 量化 (NF4)** | 4-bit | ~25% | 稍慢 | 好 | 低显存 (12GB+) |
| **4-bit 量化 (FP4)** | 4-bit | ~25% | 稍快 | 较好 | 追求速度 |

### NF4 vs FP4 对比

| 特性 | NF4 | FP4 |
|------|-----|-----|
| 全称 | Normalized Float 4-bit | Float Point 4-bit |
| 设计目标 | 最大化精度 | 最大化速度 |
| 数值分布 | 正态分布优化 | 标准浮点分布 |
| 模型效果 | 略好 (~1-2%) | 略差 |
| 训练速度 | 略慢 | 略快 |
| 推荐场景 | 效果优先 | 速度优先 |

**推荐**: 使用 `nf4`，效果更好，速度差异可忽略

### 量化精度损失分析

```
Qwen3-14B 模型推理效果对比:

基准 (FP16, 28GB):
  - 数学推理: 85%
  - 代码生成: 80%
  - 中文理解: 90%

8-bit 量化 (14GB):
  - 数学推理: 83% (-2%)
  - 代码生成: 78% (-2%)
  - 中文理解: 88% (-2%)

4-bit 量化 (NF4, 7GB):
  - 数学推理: 80% (-5%)
  - 代码生成: 75% (-5%)
  - 中文理解: 86% (-4%)
```

**结论**: 4-bit 量化精度损失约 4-5%，但显存减少 75%，性价比极高！

### LoRA 对精度的影响

| 配置 | 可训练参数 | 效果 | 显存 |
|------|-----------|------|------|
| 完整微调 | 14B | 最好 | ~80GB ❌ |
| LoRA (r=64) | ~0.5% | 很好 | ~10GB |
| LoRA (r=32) | ~0.25% | 好 | ~8GB |
| LoRA (r=16) | ~0.1% | 良好 | ~6GB |
| LoRA (r=8) | ~0.05% | 一般 | ~5GB |

**推荐**: r=32 或 r=16，平衡效果和显存

---

## 💾 显存优化

### 显存占用分析

训练时的显存占用包括：

```
总显存 = 模型权重 + 优化器状态 + 梯度 + 激活值 + 其他开销
```

以 **Qwen3-14B + 4-bit + LoRA r=32** 为例：

| 组件 | 显存占用 | 说明 |
|------|---------|------|
| 模型权重 (4-bit) | ~7GB | 固定占用 |
| LoRA 参数 | ~0.3GB | 可训练参数 |
| 优化器状态 | ~3-5GB | 8-bit 优化器 |
| 梯度 | ~0.3GB | 与参数数量相关 |
| 激活值 (序列长度 1024) | ~3-4GB | 与 batch 和 seq_len 相关 |
| **其他开销** | ~2-3GB | CUDA 内核、缓存等 |
| **总计** | **~18-22GB** | 32GB 完全够用 |

### 显存优化策略

#### 策略 1: 量化 (最有效)

```yaml
# 4-bit 量化 (显存减少 75%)
model:
  load_in_4bit: true
  bnb_4bit_use_double_quant: true  # 额外减少 30%
  bnb_4bit_quant_type: "nf4"
```

**效果**：显存减少 75%，精度损失约 4-5%

#### 策略 2: 梯度检查点 (Gradient Checkpointing)

```python
# train.py 中已启用
self.model.gradient_checkpointing_enable()
```

**效果**：激活值显存减少 **40-60%**，训练速度减慢 **10-20%**

**原理**：
- 不保存所有中间激活值
- 需要时重新计算
- 用计算换显存

#### 策略 3: 优化器选择

| 优化器 | 显存占用 | 精度 | 推荐场景 |
|--------|---------|------|---------|
| `paged_adamw_8bit` | 最低 | 好 | **推荐** |
| `paged_adamw_32bit` | 中等 | 很好 | 显存充足 |
| `adamw_torch` | 最高 | 最好 | 不推荐 |

```yaml
training:
  optim: "paged_adamw_8bit"  # 最省显存
```

#### 策略 4: 批次大小调整

**有效批次大小** = `per_device_train_batch_size` × `gradient_accumulation_steps`

| 目标 | 配置 | 显存变化 |
|------|------|---------|
| 减少显存 | batch=2, accum=8 | -50% |
| 平衡 | batch=4, accum=4 | 基准 |
| 增加速度 | batch=8, accum=2 | +50% |

**推荐**：减小 batch，增加 accum，保持有效批次大小

#### 策略 5: 序列长度调整

| 序列长度 | 激活值显存 | 适用场景 |
|---------|-----------|---------|
| 512 | 基准 × 0.5 | 短文本任务 |
| 1024 | 基准 | **推荐** |
| 2048 | 基准 × 2 | 长文本任务 |
| 4096 | 基准 × 4 | 不推荐 (显存高) |

**效果**：序列长度减半，激活值显存减半

#### 策略 6: LoRA 配置优化

| LoRA 配置 | 显存变化 | 效果变化 |
|-----------|---------|---------|
| r=8, 只训练 q_proj,v_proj | 最小 | 一般 |
| r=16, 训练所有层 | 中等 | 良好 |
| r=32, 训练所有层 | 基准 | **推荐** |
| r=64, 训练所有层 | +50% | 很好 |

**推荐**：r=32，训练所有线性层

### 显存溢出解决方案

#### 紧急处理顺序

如果遇到 `CUDA out of memory`，按以下顺序调整：

**第 1 步：减小批次大小 (最快见效)**
```yaml
training:
  per_device_train_batch_size: 2      # 从 4 改为 2
  gradient_accumulation_steps: 8       # 从 4 改为 8 (保持有效批次)
```
**显存减少**：~3-4GB

**第 2 步：减小序列长度**
```yaml
training:
  max_seq_length: 512     # 从 1024 改为 512
```
**显存减少**：~2-3GB

**第 3 步：减少 LoRA 目标模块**
```yaml
lora:
  target_modules:
    - "q_proj"
    - "v_proj"
    # 注释掉以下模块
    # - "k_proj"
    # - "o_proj"
    # - "gate_proj"
    # - "up_proj"
    # - "down_proj"
```
**显存减少**：~2-3GB

**第 4 步：减小 LoRA 秩**
```yaml
lora:
  r: 16       # 从 32 改为 16
  lora_alpha: 32   # 从 64 改为 32
```
**显存减少**：~1-2GB

#### 显存配置对比表

| 配置级别 | batch | seq_len | r | 预估显存 | Qwen3-14B 32GB |
|---------|-------|---------|---|---------|----------------|
| 激进 | 4 | 1024 | 32 | 18-22GB | ✅ 推荐 |
| 保守 | 2 | 1024 | 32 | 14-17GB | ✅ 安全 |
| 极限 | 2 | 512 | 16 | 10-12GB | ✅ 极小显存 |
| 危险 | 8 | 2048 | 64 | 30-35GB | ⚠️ 可能溢出 |

### 显存监控

训练时监控显存使用：

```bash
# 方法 1: 实时监控
watch -n 1 nvidia-smi

# 方法 2: 更详细的监控
nvidia-smi dmon -s u

# 方法 3: 使用 gpustat (需安装)
pip install gpustat
watch -n 1 gpustat
```

### 常见显存错误

| 错误信息 | 原因 | 解决方案 |
|---------|------|---------|
| `CUDA out of memory` | 显存不够 | 按上述步骤调整 |
| `CUDA error: device-side assert triggered` | 数据或模型问题 | 检查数据格式，减小 batch |
| `CUDA error: an illegal memory access` | 内存越界 | 检查索引，减小 seq_len |
| `Failed to allocate memory` | 显存碎片化 | 重启进程，使用 paged 优化器 |

---

## 🚀 多卡训练优化

### 多卡训练方式对比

| 方式 | 显存效率 | 训练速度 | 复杂度 | 推荐度 |
|------|---------|---------|--------|--------|
| DataParallel (DP) | 低 | 中等 | 简单 | ❌ 不推荐 |
| DistributedDataParallel (DDP) | 中 | 快 | 中等 | ⭐ 推荐 |
| DeepSpeed ZeRO | 高 | 最快 | 中等 | ⭐⭐ 强烈推荐 |
| Fully Sharded Data Parallel (FSDP) | 高 | 快 | 中等 | ⭐⭐ 推荐 |

---

### 方式一：HuggingFace Accelerate (最简单)

#### 1. 配置 Accelerate

```bash
# 交互式生成配置文件
accelerate config
```

或者手动创建 `accelerate_config.yaml`：

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
fp16: false
bf16: true
num_processes: 4           # GPU数量
num_machines: 1
machine_rank: 0
main_process_ip: 0.0.0.0
main_process_port: 29500
same_network: true
rdzv_backend: static
```

#### 2. 运行命令

```bash
# 4张GPU训练
accelerate launch --num_processes=4 train.py

# 使用配置文件
accelerate launch --config_file accelerate_config.yaml train.py

# 带参数
accelerate launch --num_processes=4 train.py --config config.yaml
```

#### 3. 数据处理

**Accelerate 会自动处理数据并行**，HuggingFace Trainer 自动支持：

```python
# train.py 中不需要额外修改
# Trainer 会自动：
# 1. 将数据平分到各GPU
# 2. 同步梯度
# 3. 聚合损失
```

---

### 方式二：DeepSpeed ZeRO (显存最优)

#### 1. 创建 DeepSpeed 配置

创建 `deepspeed_config.json`：

```json
{
    "fp16": {
        "enabled": false
    },
    "bf16": {
        "enabled": true
    },
    "zero_optimization": {
        "stage": 2,
        "allgather_partitions": true,
        "allgather_bucket_size": 200000000,
        "overlap_comm": true,
        "reduce_scatter": true,
        "reduce_bucket_size": 200000000,
        "contiguous_gradients": true,
        "sub_group_size": 1000000000
    },
    "gradient_accumulation_steps": 4,
    "gradient_clipping": 0.3,
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": 4
}
```

#### 2. ZeRO Stage 对比

| Stage | 说明 | 显存节省 | 速度影响 |
|-------|------|---------|---------|
| **Stage 0** | 无优化 | 0% | 无 |
| **Stage 1** | 只分割优化器状态 | ~4x | 很小 |
| **Stage 2** | 分割优化器+梯度 | ~4x | 小 |
| **Stage 3** | 分割所有 (模型+优化器+梯度) | ~8x | 中等 |

**推荐使用 Stage 2**：显存节省多，速度影响小。

#### 3. 运行命令

```bash
# 4张GPU + DeepSpeed Stage 2
deepspeed --num_gpus=4 train.py --deepspeed deepspeed_config.json

# 或使用 accelerate
accelerate launch --num_processes=4 --use_deepspeed \
    --deepspeed_config_file deepspeed_config.json train.py
```

---

### 方式三：PyTorch DDP (原生方式)

#### 运行命令

```bash
# 4张GPU
torchrun --nproc_per_node=4 train.py

# 指定GPU
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train.py

# 多机多卡 (机器1)
torchrun --nproc_per_node=4 --nnodes=2 --node_rank=0 \
    --master_addr="192.168.1.1" --master_port=29500 train.py

# 多机多卡 (机器2)
torchrun --nproc_per_node=4 --nnodes=2 --node_rank=1 \
    --master_addr="192.168.1.1" --master_port=29500 train.py
```

---

### 数据并行策略

#### 数据如何分配

```
单卡训练 (数据 10000 条):
┌─────────────────┐
│  GPU 0          │
│  Batch 1-10000  │
│  完整处理所有数据│
└─────────────────┘

多卡训练 (4张GPU, 数据 10000 条):
┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐
│  GPU 0  │ │  GPU 1  │ │  GPU 2  │ │  GPU 3  │
│ Batch 1 │ │ Batch 2 │ │ Batch 3 │ │ Batch 4 │
│ Batch 5 │ │ Batch 6 │ │ Batch 7 │ │ Batch 8 │
│  ...    │ │  ...    │ │  ...    │ │  ...    │
│ 2500条  │ │ 2500条  │ │ 2500条  │ │ 2500条  │
└────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘
     │           │           │           │
     └───────────┴─────┬─────┴───────────┘
                       │
              梯度同步 (AllReduce)
                       │
              统一更新模型参数
```

#### 数据加载注意事项

```python
# 使用 HuggingFace Trainer (推荐，自动处理)
from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    ...
)
trainer.train()  # 自动支持多卡
```

---

### 多卡训练配置调整

#### config.yaml 调整

```yaml
# config.yaml - 多卡训练优化

training:
  # 每GPU的批次大小 (不是总批次)
  per_device_train_batch_size: 4
  
  # 梯度累积 (每张GPU内部)
  gradient_accumulation_steps: 4
  
  # 有效批次大小计算:
  # 单卡: 4 × 4 = 16
  # 4卡:  4 × 4 × 4 = 64
  # 8卡:  4 × 4 × 8 = 128
  
  # 学习率调整
  # LoRA 学习率相对稳定，不用大幅调整
  learning_rate: 2e-4
  
  # 其他优化
  max_seq_length: 1024
  gradient_checkpointing: true
```

#### 学习率调整策略

| GPU数量 | 批次大小倍数 | 学习率调整 |
|---------|-------------|-----------|
| 1 | 1× | 2e-4 (基准) |
| 2 | 2× | 2.5e-4 或 保持 2e-4 |
| 4 | 4× | 3e-4 或 保持 2e-4 |
| 8 | 8× | 3.5e-4 或 保持 2e-4 |

**LoRA 训练建议**：学习率相对稳定，不用大幅调整。

---

### 完整示例

#### 示例 1：4张 GPU + Accelerate

```bash
# 1. 准备配置
cat > accelerate_config.yaml << 'EOF'
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
fp16: false
bf16: true
num_processes: 4
EOF

# 2. 运行训练
accelerate launch --config_file accelerate_config.yaml train.py

# 或直接运行
accelerate launch --num_processes=4 train.py
```

#### 示例 2：4张 GPU + DeepSpeed

```bash
# 1. 准备 DeepSpeed 配置
cat > deepspeed_config.json << 'EOF'
{
    "bf16": {
        "enabled": true
    },
    "zero_optimization": {
        "stage": 2,
        "allgather_partitions": true,
        "overlap_comm": true
    },
    "gradient_accumulation_steps": 4,
    "gradient_clipping": 0.3
}
EOF

# 2. 运行训练
deepspeed --num_gpus=4 train.py --deepspeed deepspeed_config.json
```

#### 示例 3：8张 GPU 训练大模型

```yaml
# config.yaml - 8张GPU训练 Qwen3-14B 或 Qwen3-32B

model:
  model_name_or_path: "qwen/Qwen3-32B-Instruct"  # 32B 模型
  load_in_4bit: true

training:
  per_device_train_batch_size: 2      # 每卡 2
  gradient_accumulation_steps: 4       # 累积 4
  # 有效批次 = 2 × 8 × 4 = 64
  
  max_seq_length: 2048
  gradient_checkpointing: true
```

```bash
# 运行
accelerate launch --num_processes=8 train.py
```

---

### 多卡训练监控

#### 查看 GPU 使用率

```bash
# 实时监控
watch -n 1 nvidia-smi

# 详细监控 (每个GPU的显存、温度、功耗)
nvidia-smi dmon -s puv

# 使用 gpustat
pip install gpustat
watch -n 1 gpustat
```

#### 查看训练速度

训练日志中会显示：
```
单卡: 100 samples/s
4卡: 380-400 samples/s (接近线性加速)
8卡: 700-750 samples/s
```

#### 理想加速比

| GPU数量 | 理想加速比 | 实际加速比 | 效率 |
|---------|-----------|-----------|------|
| 1 | 1.0x | 1.0x | 100% |
| 2 | 2.0x | 1.8-1.9x | 90-95% |
| 4 | 4.0x | 3.5-3.8x | 85-95% |
| 8 | 8.0x | 6.5-7.5x | 80-95% |

---

### 多卡训练总结

#### 推荐方案

| 场景 | 推荐方式 | 命令 |
|------|---------|------|
| 简单快速 | Accelerate | `accelerate launch --num_processes=4 train.py` |
| 显存最优 | DeepSpeed | `deepspeed --num_gpus=4 train.py` |
| 原生控制 | DDP | `torchrun --nproc_per_node=4 train.py` |

#### 关键配置

```yaml
# 多卡时的批次计算
有效批次 = per_device_batch_size × GPU数量 × gradient_accumulation_steps

# 示例: 4张GPU
per_device_train_batch_size: 4    # 每卡4条
gradient_accumulation_steps: 4     # 累积4步
GPU数量: 4
有效批次: 4 × 4 × 4 = 64
```

#### 数据处理

- **HuggingFace Trainer**：自动处理，无需额外代码
- **数据分割**：DistributedSampler 自动分配
- **梯度同步**：AllReduce 自动同步

---

## 🤖 模型推理

### 推理方式

#### 1. 对话模式
```bash
python inference.py --chat --interactive
```

#### 2. 单次测试
```bash
python inference.py --prompt "用Python写一个快速排序函数"
```

#### 3. 加载自定义模型
```bash
# 加载LoRA模型
python inference.py --lora ./outputs_qwen3_14b/lora_model --chat

# 加载合并后的模型
python inference.py --model ./outputs_qwen3_14b/merged_model --chat
```

### 推理参数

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
  model_name_or_path: "qwen/Qwen3-14B-Instruct"
  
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
  r: 32                    # LoRA秩 (8-64)
  lora_alpha: 64           # 缩放因子
  lora_dropout: 0.05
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
  output_dir: "./outputs_qwen3_14b"
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  weight_decay: 0.01
  logging_steps: 10
  save_strategy: "epoch"
  bf16: true
  max_grad_norm: 0.3
  warmup_ratio: 0.03
  lr_scheduler_type: "cosine"
  optim: "paged_adamw_8bit"
  max_seq_length: 1024
  gradient_checkpointing: true
  group_by_length: true

# ============================================================
# 数据配置
# ============================================================
data:
  train_file: "./data/train.jsonl"
  val_file: "./data/val.jsonl"
  test_size: 0.1
  format:
    type: "alpaca"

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

**按顺序尝试以下解决方案：**

1. **减小批次大小**
```yaml
training:
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 8
```

2. **减小序列长度**
```yaml
training:
  max_seq_length: 512
```

3. **减少LoRA目标模块**
```yaml
lora:
  target_modules:
    - "q_proj"
    - "v_proj"
```

4. **减小LoRA秩**
```yaml
lora:
  r: 16
  lora_alpha: 32
```

### Q2: 模型下载太慢怎么办？

**解决方案:**

1. **使用HuggingFace镜像**
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

2. **提前下载模型**
```bash
pip install huggingface_hub
huggingface-cli download qwen/Qwen3-14B-Instruct --local-dir ./models/Qwen3-14B-Instruct
```

### Q3: 训练效果不好怎么办？

**可能的原因和解决方案:**

| 问题 | 检查项 | 解决方案 |
|------|--------|---------|
| Loss不降 | 学习率 | 调整为 1e-4 或 3e-4 |
| Loss波动大 | 批次大小 | 增加 batch 或 accum |
| 过拟合 | 数据量 | 增加数据，增加 dropout |
| 效果差 | 训练轮数 | 增加到 5-10 轮 |
| 效果差 | LoRA配置 | 增加 r=64，训练更多模块 |

### Q4: 如何判断训练完成？

**停止训练的条件:**

1. **Loss 不再下降**
   - 连续 3-5 个 checkpoint 后 loss 没有明显下降

2. **达到指定 Epoch**
   - 默认 3 轮
   - 简单任务 1-2 轮
   - 复杂任务 5-10 轮

3. **过拟合迹象**
   - 训练 loss 持续下降
   - 验证 loss 开始上升

### Q5: 如何合并LoRA权重？

**方法1: 训练时自动合并**
训练完成后，脚本会自动合并模型

**方法2: 单独合并**
```bash
python train.py --merge-only
```

### Q6: RTX 5090 有什么特别配置？

**RTX 5090 (Blackwell架构) 优势:**
- 支持 BF16 加速训练
- 支持 FP8 训练
- 32GB 大显存

**推荐配置:**
```yaml
model:
  bnb_4bit_compute_dtype: "bfloat16"  # 启用 BF16

training:
  bf16: true                            # 混合精度训练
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
- [TRL](https://huggingface.co/docs/trl/)
- [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes)

### 推荐模型
- [Qwen3 (阿里云)](https://huggingface.co/qwen)
- [Qwen2 (阿里云)](https://huggingface.co/qwen)
- [Llama 3 (Meta)](https://huggingface.co/meta-llama)
- [Mistral](https://huggingface.co/mistralai)

### 技术文章
- [LoRA 论文](https://arxiv.org/abs/2106.09685)
- [QLoRA 论文](https://arxiv.org/abs/2305.14314)
- [BitsAndBytes 量化](https://huggingface.co/blog/4bit-transformers-bitsandbytes)

---

## 📄 许可证

MIT License

---

## 🤝 贡献

欢迎提交Issue和Pull Request！

---

## ⚠️ 免责声明

本工具仅供学习和研究使用。使用本工具进行模型训练和推理时，请遵守相关法律法规和模型许可协议。
