#!/usr/bin/env python3
"""
大语言模型推理测试脚本
支持加载LoRA微调后的模型进行推理
"""

import os
import sys
import argparse
import yaml
from typing import Dict, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline,
    GenerationConfig
)
from peft import PeftModel


class LLMInference:
    def __init__(self, config_path: str = "./config.yaml"):
        self.config = self._load_config(config_path)
        self.model_config = self.config.get("model", {})
        self.training_config = self.config.get("training", {})
        self.inference_config = self.config.get("inference", {})
        
        self.model = None
        self.tokenizer = None
        self.pipe = None
    
    def _load_config(self, config_path: str) -> Dict:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    
    def load_model(
        self,
        model_path: Optional[str] = None,
        lora_path: Optional[str] = None,
        use_4bit: bool = True
    ):
        print("\n" + "=" * 60)
        print("加载模型...")
        print("=" * 60)
        
        base_model_name = model_path or self.model_config.get("model_name_or_path")
        print(f"基础模型: {base_model_name}")
        
        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            
            print("使用4-bit量化加载模型...")
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            print("使用全精度加载模型...")
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )
        
        if lora_path:
            print(f"加载LoRA权重: {lora_path}")
            self.model = PeftModel.from_pretrained(
                self.model,
                lora_path,
            )
        
        print("加载分词器...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name,
            trust_remote_code=True,
        )
        
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        print("模型加载完成！")
        
        print("\n配置推理管道...")
        self.pipe = pipeline(
            task="text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
        )
        
        print("推理管道配置完成！")
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        **kwargs
    ):
        if self.pipe is None:
            raise ValueError("模型未加载，请先调用 load_model()")
        
        max_new_tokens = max_new_tokens or self.inference_config.get("max_new_tokens", 512)
        temperature = temperature or self.inference_config.get("temperature", 0.7)
        top_p = top_p or self.inference_config.get("top_p", 0.9)
        repetition_penalty = repetition_penalty or self.inference_config.get("repetition_penalty", 1.1)
        
        formatted_prompt = self._format_prompt(prompt)
        
        generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **kwargs
        )
        
        outputs = self.pipe(
            formatted_prompt,
            generation_config=generation_config,
            return_full_text=False,
        )
        
        response = outputs[0]["generated_text"]
        
        return response.strip()
    
    def _format_prompt(self, prompt: str) -> str:
        model_name = self.model_config.get("model_name_or_path", "").lower()
        
        if "qwen" in model_name:
            return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        elif "llama" in model_name:
            return f"<s>[INST] {prompt} [/INST]"
        elif "mistral" in model_name:
            return f"<s>[INST] {prompt} [/INST]"
        elif "gemma" in model_name:
            return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
        elif "chatglm" in model_name:
            return f"[Round 1]\n\n问：{prompt}\n\n答："
        else:
            return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{prompt}

### Response:
"""
    
    def chat(self, system_prompt: str = "你是一个有用的AI助手。"):
        print("\n" + "=" * 60)
        print("         对话模式 (输入 'quit' 或 'exit' 退出)")
        print("=" * 60)
        print()
        
        history = []
        
        while True:
            try:
                user_input = input("你: ").strip()
                
                if user_input.lower() in ["quit", "exit", "q"]:
                    print("再见！")
                    break
                
                if not user_input:
                    continue
                
                print("\n助手: ", end="", flush=True)
                
                response = self.generate(user_input)
                print(response)
                print()
                
                history.append({"role": "user", "content": user_input})
                history.append({"role": "assistant", "content": response})
                
            except KeyboardInterrupt:
                print("\n\n已中断对话。")
                break
            except Exception as e:
                print(f"\n错误: {e}")
                break


def main():
    parser = argparse.ArgumentParser(description='大语言模型推理测试脚本')
    parser.add_argument('--config', type=str, default='./config.yaml', help='配置文件路径')
    parser.add_argument('--model', type=str, default=None, help='模型路径')
    parser.add_argument('--lora', type=str, default=None, help='LoRA权重路径')
    parser.add_argument('--prompt', type=str, default=None, help='测试提示词')
    parser.add_argument('--chat', action='store_true', help='对话模式')
    parser.add_argument('--interactive', action='store_true', help='交互式模式')
    parser.add_argument('--no-4bit', action='store_true', help='不使用4-bit量化')
    
    args = parser.parse_args()
    
    if args.interactive:
        print("=" * 60)
        print("         大语言模型推理工具 - 交互式模式")
        print("=" * 60)
        print()
        
        config_path = args.config
        
        if not os.path.exists(config_path):
            print(f"警告: 配置文件 {config_path} 不存在")
            config_path = input("请输入配置文件路径: ").strip()
        
        print()
        print("请选择模型加载方式：")
        print("1. 使用基础模型（未微调）")
        print("2. 加载LoRA微调模型")
        print("3. 加载合并后的完整模型")
        
        choice = input("请选择 (1-3，默认2): ").strip()
        
        model_path = args.model
        lora_path = args.lora
        
        if choice == "1":
            print("将使用基础模型进行推理")
            lora_path = None
        elif choice == "3":
            merged_path = "./outputs/merged_model"
            if os.path.exists(merged_path):
                model_path = merged_path
                lora_path = None
                print(f"检测到合并模型: {merged_path}")
            else:
                model_path = input("请输入合并模型路径: ").strip()
                lora_path = None
        else:
            if not lora_path:
                default_lora = "./outputs/lora_model"
                if os.path.exists(default_lora):
                    lora_path = default_lora
                    print(f"检测到LoRA模型: {default_lora}")
                else:
                    lora_path = input("请输入LoRA模型路径: ").strip()
        
        print()
        print("请选择推理模式：")
        print("1. 对话模式（连续对话）")
        print("2. 单次测试（输入一个问题）")
        print("3. 退出")
        
        mode_choice = input("请选择 (1-3，默认1): ").strip()
        
        if mode_choice == "3":
            print("已退出。")
            return
        
        inference = LLMInference(config_path)
        inference.load_model(
            model_path=model_path,
            lora_path=lora_path,
            use_4bit=not args.no_4bit
        )
        
        if mode_choice == "2" or args.prompt:
            if args.prompt:
                prompt = args.prompt
            else:
                prompt = input("\n请输入测试问题: ").strip()
            
            print(f"\n问题: {prompt}")
            print(f"\n回答: ", end="", flush=True)
            response = inference.generate(prompt)
            print(response)
        else:
            inference.chat()
        
    else:
        inference = LLMInference(args.config)
        inference.load_model(
            model_path=args.model,
            lora_path=args.lora,
            use_4bit=not args.no_4bit
        )
        
        if args.prompt:
            print(f"问题: {args.prompt}")
            print(f"回答: {inference.generate(args.prompt)}")
        elif args.chat:
            inference.chat()
        else:
            print("请使用 --prompt 指定测试问题，或使用 --chat 进入对话模式")


if __name__ == "__main__":
    main()
