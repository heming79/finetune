#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试数据生成脚本 - 用于验证 generate_data.py 是否正常工作
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate_data import DataGenerator

def test_all_topics():
    """测试所有主题的数据生成"""
    print("=" * 60)
    print("测试数据生成功能")
    print("=" * 60)
    
    topics = [
        "技术问答", "日常对话", "知识科普", "创意写作", 
        "翻译任务", "数学推理", "代码生成", "情感分析",
        "文本摘要", "问题分类"
    ]
    
    gen = DataGenerator('./config.yaml')
    
    all_success = True
    
    for topic in topics:
        print(f"\n[测试] 主题: {topic}")
        try:
            sample = gen.generate_synthetic_sample(topic)
            print(f"  ✓ 指令: {sample['instruction'][:80]}...")
            print(f"  ✓ 输出长度: {len(sample['output'])} 字符")
            print(f"  ✓ 主题标签: {sample['topic']}")
        except Exception as e:
            print(f"  ✗ 错误: {e}")
            import traceback
            traceback.print_exc()
            all_success = False
    
    return all_success

def test_batch_generation():
    """测试批量数据生成"""
    print("\n" + "=" * 60)
    print("测试批量数据生成 (100条)")
    print("=" * 60)
    
    gen = DataGenerator('./config.yaml')
    
    try:
        samples = gen.generate_batch(100, 'alpaca', progress=True)
        print(f"\n✓ 成功生成 {len(samples)} 条数据")
        
        topics_count = {}
        for sample in samples:
            topic = sample['topic']
            topics_count[topic] = topics_count.get(topic, 0) + 1
        
        print("\n各主题分布:")
        for topic, count in sorted(topics_count.items()):
            print(f"  {topic}: {count} 条")
        
        return True
    except Exception as e:
        print(f"✗ 批量生成错误: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("开始测试数据生成功能...")
    print("=" * 60)
    
    # 测试所有主题
    success1 = test_all_topics()
    
    # 测试批量生成
    success2 = test_batch_generation()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("✓ 所有测试通过！")
    else:
        print("✗ 部分测试失败")
    print("=" * 60)
