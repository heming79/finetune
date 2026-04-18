#!/usr/bin/env python3
"""
大语言模型LoRA微调训练脚本
支持4-bit量化训练，大幅降低显存需求
"""

import os
import sys
import argparse
import yaml
from typing import Dict, List, Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer


class LLMTrainer:
    def __init__(self, config_path: str = "./config.yaml"):
        self.config = self._load_config(config_path)
        self.model_config = self.config.get("model", {})
        self.lora_config = self.config.get("lora", {})
        self.training_config = self.config.get("training", {})
        self.data_config = self.config.get("data", {})
        
        self.model = None
        self.tokenizer = None
        self.peft_config = None
        self.trainer = None
        
        self._setup()
    
    def _load_config(self, config_path: str) -> Dict:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    
    def _setup(self):
        os.makedirs(self.training_config.get("output_dir", "./outputs"), exist_ok=True)
        
        print(f"CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA设备: {torch.cuda.get_device_name(0)}")
            print(f"CUDA版本: {torch.version.cuda}")
    
    def load_model_and_tokenizer(self):
        print("\n" + "=" * 60)
        print("加载模型和分词器...")
        print("=" * 60)
        
        model_name = self.model_config.get("model_name_or_path")
        print(f"模型名称: {model_name}")
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=self.model_config.get("load_in_4bit", True),
            load_in_8bit=self.model_config.get("load_in_8bit", False),
            bnb_4bit_use_double_quant=self.model_config.get("bnb_4bit_use_double_quant", True),
            bnb_4bit_quant_type=self.model_config.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=getattr(torch, self.model_config.get("bnb_4bit_compute_dtype", "bfloat16")),
        )
        
        print("加载模型...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            use_auth_token=False,
        )
        
        self.model.config.use_cache = False
        self.model.config.pretraining_tp = 1
        
        print("加载分词器...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            use_auth_token=False,
        )
        
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        print("模型和分词器加载完成！")
        print(f"模型参数数量: {sum(p.numel() for p in self.model.parameters())}")
        print(f"可训练参数数量: {sum(p.numel() for p in self.model.parameters() if p.requires_grad)}")
    
    def setup_lora(self):
        print("\n" + "=" * 60)
        print("配置LoRA...")
        print("=" * 60)
        
        self.model = prepare_model_for_kbit_training(self.model)
        
        self.peft_config = LoraConfig(
            r=self.lora_config.get("r", 16),
            lora_alpha=self.lora_config.get("lora_alpha", 32),
            lora_dropout=self.lora_config.get("lora_dropout", 0.05),
            bias=self.lora_config.get("bias", "none"),
            task_type=self.lora_config.get("task_type", "CAUSAL_LM"),
            target_modules=self.lora_config.get("target_modules", ["q_proj", "v_proj"]),
        )
        
        print(f"LoRA配置:")
        print(f"  - 秩 (r): {self.peft_config.r}")
        print(f"  - Alpha: {self.peft_config.lora_alpha}")
        print(f"  - Dropout: {self.peft_config.lora_dropout}")
        print(f"  - 目标模块: {self.peft_config.target_modules}")
        
        self.model = get_peft_model(self.model, self.peft_config)
        
        print("\nLoRA配置完成！")
        self.model.print_trainable_parameters()
    
    def load_and_prepare_dataset(self):
        print("\n" + "=" * 60)
        print("加载数据集...")
        print("=" * 60)
        
        train_file = self.data_config.get("train_file", "./data/train.jsonl")
        val_file = self.data_config.get("val_file", "./data/val.jsonl")
        
        print(f"训练数据: {train_file}")
        print(f"验证数据: {val_file}")
        
        data_files = {"train": train_file}
        if os.path.exists(val_file):
            data_files["validation"] = val_file
        
        dataset = load_dataset("json", data_files=data_files)
        
        print(f"数据集加载完成！")
        print(f"训练样本数: {len(dataset['train'])}")
        if "validation" in dataset:
            print(f"验证样本数: {len(dataset['validation'])}")
        
        return dataset
    
    def formatting_prompts_func(self, examples):
        format_type = self.data_config.get("format", {}).get("type", "alpaca")
        outputs = []
        
        if format_type == "alpaca":
            if "instruction" in examples:
                for i in range(len(examples["instruction"])):
                    instruction = examples["instruction"][i] if "instruction" in examples else ""
                    input_text = examples["input"][i] if "input" in examples else ""
                    output = examples["output"][i] if "output" in examples else ""
                    
                    if input_text:
                        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}"""
                    else:
                        prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}"""
                    
                    outputs.append(prompt)
        
        elif format_type == "sharegpt":
            if "conversations" in examples:
                for i in range(len(examples["conversations"])):
                    conversations = examples["conversations"][i]
                    prompt = ""
                    for turn in conversations:
                        if turn["from"] == "human":
                            prompt += f"<s>[INST] {turn['value']} [/INST] "
                        elif turn["from"] == "gpt":
                            prompt += f"{turn['value']}</s>"
                    outputs.append(prompt)
        
        return outputs
    
    def setup_trainer(self, dataset):
        print("\n" + "=" * 60)
        print("配置训练器...")
        print("=" * 60)
        
        output_dir = self.training_config.get("output_dir", "./outputs")
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.training_config.get("num_train_epochs", 3),
            per_device_train_batch_size=self.training_config.get("per_device_train_batch_size", 4),
            per_device_eval_batch_size=self.training_config.get("per_device_train_batch_size", 4),
            gradient_accumulation_steps=self.training_config.get("gradient_accumulation_steps", 4),
            learning_rate=self.training_config.get("learning_rate", 2e-4),
            weight_decay=self.training_config.get("weight_decay", 0.01),
            logging_steps=self.training_config.get("logging_steps", 10),
            save_steps=self.training_config.get("save_steps", 100),
            save_total_limit=self.training_config.get("save_total_limit", 3),
            fp16=self.training_config.get("fp16", True),
            max_grad_norm=self.training_config.get("max_grad_norm", 0.3),
            warmup_ratio=self.training_config.get("warmup_ratio", 0.03),
            lr_scheduler_type=self.training_config.get("lr_scheduler_type", "cosine"),
            optim=self.training_config.get("optim", "paged_adamw_32bit"),
            group_by_length=self.training_config.get("group_by_length", True),
            report_to=self.training_config.get("report_to", "none"),
            load_best_model_at_end=False,
            evaluation_strategy="steps" if "validation" in dataset else "no",
            eval_steps=100,
            logging_dir=os.path.join(output_dir, "logs"),
        )
        
        print(f"训练参数:")
        print(f"  - 输出目录: {training_args.output_dir}")
        print(f"  - 训练轮数: {training_args.num_train_epochs}")
        print(f"  - 批次大小: {training_args.per_device_train_batch_size}")
        print(f"  - 梯度累积: {training_args.gradient_accumulation_steps}")
        print(f"  - 学习率: {training_args.learning_rate}")
        print(f"  - 最大序列长度: {self.training_config.get('max_seq_length', 2048)}")
        
        self.trainer = SFTTrainer(
            model=self.model,
            train_dataset=dataset["train"],
            eval_dataset=dataset.get("validation"),
            peft_config=self.peft_config,
            dataset_text_field="text" if "text" in dataset["train"].column_names else None,
            formatting_func=self.formatting_prompts_func if "text" not in dataset["train"].column_names else None,
            max_seq_length=self.training_config.get("max_seq_length", 2048),
            tokenizer=self.tokenizer,
            args=training_args,
            packing=False,
            data_collator=DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer, mlm=False
            ),
        )
        
        print("训练器配置完成！")
    
    def train(self):
        print("\n" + "=" * 60)
        print("开始训练...")
        print("=" * 60)
        
        self.trainer.train()
        
        print("\n" + "=" * 60)
        print("训练完成！")
        print("=" * 60)
    
    def save_model(self):
        print("\n" + "=" * 60)
        print("保存模型...")
        print("=" * 60)
        
        output_dir = self.training_config.get("output_dir", "./outputs")
        lora_output_dir = os.path.join(output_dir, "lora_model")
        
        os.makedirs(lora_output_dir, exist_ok=True)
        
        self.trainer.model.save_pretrained(lora_output_dir)
        self.tokenizer.save_pretrained(lora_output_dir)
        
        print(f"LoRA模型已保存到: {lora_output_dir}")
        
        print("\n合并LoRA模型（可选）...")
        self.merge_and_save()
    
    def merge_and_save(self):
        print("\n" + "=" * 60)
        print("合并LoRA权重到基础模型...")
        print("=" * 60)
        
        output_dir = self.training_config.get("output_dir", "./outputs")
        lora_output_dir = os.path.join(output_dir, "lora_model")
        merged_output_dir = os.path.join(output_dir, "merged_model")
        
        os.makedirs(merged_output_dir, exist_ok=True)
        
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_config.get("model_name_or_path"),
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        lora_model = PeftModel.from_pretrained(
            base_model,
            lora_output_dir,
        )
        
        merged_model = lora_model.merge_and_unload()
        
        merged_model.save_pretrained(merged_output_dir)
        self.tokenizer.save_pretrained(merged_output_dir)
        
        print(f"合并后的模型已保存到: {merged_output_dir}")


def main():
    parser = argparse.ArgumentParser(description='大语言模型LoRA微调训练脚本')
    parser.add_argument('--config', type=str, default='./config.yaml', help='配置文件路径')
    parser.add_argument('--interactive', action='store_true', help='交互式模式')
    parser.add_argument('--merge-only', action='store_true', help='仅合并模型（跳过训练）')
    
    args = parser.parse_args()
    
    if args.interactive:
        print("=" * 60)
        print("         大语言模型LoRA微调训练工具 - 交互式模式")
        print("=" * 60)
        print()
        
        config_path = args.config
        
        if not os.path.exists(config_path):
            print(f"警告: 配置文件 {config_path} 不存在")
            config_path = input("请输入配置文件路径: ").strip()
        
        print()
        print("请选择操作：")
        print("1. 完整训练流程（加载模型 -> 配置LoRA -> 训练 -> 保存模型）")
        print("2. 仅加载和合并模型")
        print("3. 退出")
        
        choice = input("请选择 (1-3，默认1): ").strip()
        
        if choice == "3":
            print("已退出。")
            return
        
        trainer = LLMTrainer(config_path)
        
        if choice == "2" or args.merge_only:
            print("\n跳过训练，直接合并模型...")
            trainer.merge_and_save()
            return
        
        print()
        print("=" * 60)
        print("配置确认：")
        print(f"配置文件: {config_path}")
        print("=" * 60)
        
        confirm = input("确认开始训练？(y/n): ").strip().lower()
        if confirm != 'y':
            print("已取消。")
            return
        
        trainer.load_model_and_tokenizer()
        trainer.setup_lora()
        dataset = trainer.load_and_prepare_dataset()
        trainer.setup_trainer(dataset)
        trainer.train()
        trainer.save_model()
        
        print()
        print("=" * 60)
        print("🎉 微调训练全部完成！")
        print("=" * 60)
        
    else:
        trainer = LLMTrainer(args.config)
        
        if args.merge_only:
            trainer.merge_and_save()
        else:
            trainer.load_model_and_tokenizer()
            trainer.setup_lora()
            dataset = trainer.load_and_prepare_dataset()
            trainer.setup_trainer(dataset)
            trainer.train()
            trainer.save_model()


if __name__ == "__main__":
    main()
