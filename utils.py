#!/usr/bin/env python3
"""
环境检查和配置工具
"""

import os
import sys
import json


def check_environment():
    print("=" * 60)
    print("         环境检查工具")
    print("=" * 60)
    
    issues = []
    warnings = []
    
    print("\n[1/5] 检查Python版本...")
    python_version = sys.version_info
    print(f"  Python版本: {python_version.major}.{python_version.minor}.{python_version.micro}")
    if python_version < (3, 8):
        issues.append("Python版本过低，建议使用Python 3.8+")
    else:
        print("  ✓ Python版本符合要求")
    
    print("\n[2/5] 检查CUDA环境...")
    try:
        import torch
        print(f"  PyTorch版本: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  ✓ CUDA可用: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA版本: {torch.version.cuda}")
        else:
            issues.append("CUDA不可用，训练将无法进行")
    except ImportError:
        issues.append("PyTorch未安装")
    
    print("\n[3/5] 检查必需依赖...")
    required_packages = [
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),
        ("peft", "PEFT"),
        ("bitsandbytes", "BitsAndBytes"),
        ("datasets", "Datasets"),
        ("trl", "TRL"),
    ]
    
    for pkg, name in required_packages:
        try:
            module = __import__(pkg)
            if hasattr(module, '__version__'):
                print(f"  ✓ {name}: {module.__version__}")
            else:
                print(f"  ✓ {name}: 已安装")
        except ImportError:
            issues.append(f"{name} 未安装")
    
    print("\n[4/5] 检查可选依赖...")
    optional_packages = [
        ("faker", "Faker (数据生成)"),
        ("yaml", "PyYAML (配置文件)"),
        ("pandas", "Pandas (数据处理)"),
    ]
    
    for pkg, name in optional_packages:
        try:
            __import__(pkg)
            print(f"  ✓ {name}: 已安装")
        except ImportError:
            warnings.append(f"{name} 未安装（可选）")
    
    print("\n[5/5] 检查项目文件...")
    required_files = [
        "config.yaml",
        "requirements.txt",
        "generate_data.py",
        "train.py",
        "inference.py",
    ]
    
    for f in required_files:
        if os.path.exists(f):
            print(f"  ✓ {f}")
        else:
            issues.append(f"缺少文件: {f}")
    
    print("\n" + "=" * 60)
    print("检查结果摘要")
    print("=" * 60)
    
    if issues:
        print("\n❌ 发现问题:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("\n✅ 所有必需项检查通过！")
    
    if warnings:
        print("\n⚠️  警告:")
        for warning in warnings:
            print(f"  - {warning}")
    
    if not issues:
        print("\n🎉 环境配置完成，可以开始训练！")
        print("   建议操作:")
        print("   1. 运行 python generate_data.py --interactive 生成数据")
        print("   2. 运行 python train.py --interactive 开始训练")
    else:
        print("\n💡 建议:")
        print("   运行以下命令安装依赖:")
        print("   pip install -r requirements.txt")
    
    return len(issues) == 0


def show_gpu_info():
    print("\n" + "=" * 60)
    print("         GPU信息")
    print("=" * 60)
    
    try:
        import torch
        
        if torch.cuda.is_available():
            print(f"\n可用GPU数量: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                device = torch.device(f'cuda:{i}')
                props = torch.cuda.get_device_properties(i)
                
                print(f"\nGPU {i}: {props.name}")
                print(f"  显存总量: {props.total_memory / 1024**3:.2f} GB")
                print(f"  计算能力: {props.major}.{props.minor}")
                
                allocated = torch.cuda.memory_allocated(device)
                reserved = torch.cuda.memory_reserved(device)
                
                print(f"\n  当前显存使用:")
                print(f"    已分配: {allocated / 1024**3:.2f} GB")
                print(f"    已预留: {reserved / 1024**3:.2f} GB")
                print(f"    剩余: {(props.total_memory - reserved) / 1024**3:.2f} GB")
            
            print("\n显存估算建议:")
            print(f"  - 1.5B模型 (4-bit量化): 需要约3-4GB显存")
            print(f"  - 3B模型 (4-bit量化): 需要约5-6GB显存")
            print(f"  - 7B模型 (4-bit量化): 需要约8-10GB显存")
            print(f"  - 13B模型 (4-bit量化): 需要约14-16GB显存")
        else:
            print("\n❌ 未检测到GPU")
            print("   训练大语言模型需要NVIDIA GPU支持")
            
    except ImportError:
        print("\n❌ PyTorch未安装")
        print("   请先安装PyTorch: pip install torch")


def estimate_training_time():
    print("\n" + "=" * 60)
    print("         训练时间估算")
    print("=" * 60)
    
    print("\n输入训练参数进行估算:")
    
    try:
        samples = int(input("  样本数量 (默认50000): ") or "50000")
        epochs = int(input("  训练轮数 (默认3): ") or "3")
        batch_size = int(input("  批次大小 (默认4): ") or "4")
        grad_accum = int(input("  梯度累积 (默认4): ") or "4")
        
        effective_batch = batch_size * grad_accum
        total_steps = (samples // effective_batch) * epochs
        
        print(f"\n估算结果:")
        print(f"  有效批次大小: {effective_batch}")
        print(f"  总训练步数: {total_steps}")
        
        print("\n根据GPU性能估算时间:")
        print(f"  RTX 3090/4090 (约2秒/步): {total_steps * 2 / 3600:.2f} 小时")
        print(f"  A100 (约1秒/步): {total_steps * 1 / 3600:.2f} 小时")
        print(f"  RTX 2080 (约5秒/步): {total_steps * 5 / 3600:.2f} 小时")
        
        print("\n建议:")
        print("  - 首次训练建议先用小样本测试 (例如1000条)")
        print("  - 监控GPU温度和显存使用")
        print("  - 设置合理的保存间隔，防止训练中断")
        
    except ValueError:
        print("\n输入无效，使用默认值估算...")


def main():
    print("=" * 60)
    print("         微调工具 - 辅助菜单")
    print("=" * 60)
    
    print("\n请选择操作:")
    print("  1. 检查环境配置")
    print("  2. 查看GPU信息")
    print("  3. 估算训练时间")
    print("  4. 执行全部检查")
    print("  0. 退出")
    
    choice = input("\n请选择 (0-4): ").strip()
    
    if choice == "1":
        check_environment()
    elif choice == "2":
        show_gpu_info()
    elif choice == "3":
        estimate_training_time()
    elif choice == "4":
        check_environment()
        show_gpu_info()
        estimate_training_time()
    else:
        print("再见！")


if __name__ == "__main__":
    main()
