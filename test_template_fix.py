#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立测试脚本 - 不依赖 faker，直接测试模板替换逻辑
"""

import random
import string

def test_template_replacement():
    """测试所有模板的替换逻辑"""
    
    print("=" * 60)
    print("测试模板替换逻辑")
    print("=" * 60)
    
    # 模拟数据
    test_data = {
        "tech": "Python",
        "feature": "文件读写",
        "concept": "操作系统",
        "tool": "Git",
        "topic_val": "今天的天气",
        "category": "书籍",
        "problem": "工作压力",
        "subject": "人工智能",
        "phenomenon": "气候变化",
        "theory": "相对论",
        "theme": "未来城市",
        "character": "勇敢的探险家",
        "scene": "宁静的清晨",
        "text": "这是一段测试文本",
        "phrase": "成语",
        "num1": "25",
        "num2": "8",
        "operator": "加",
        "function": "冒泡排序",
        "class_name": "栈",
        "review": "这个产品真的很棒",
        "sentence": "今天天气真好",
        "article": "这是一篇测试文章...",
        "content": "这是测试内容...",
        "paragraph": "这是测试段落...",
        "question": "如何安装Python？",
        "request": "我想预订酒店",
        "query": "明天会下雨吗？"
    }
    
    # 所有模板
    templates = {
        "技术问答": [
            "如何在{tech}中实现{feature}？",
            "解释{concept}的工作原理",
            "{tool}的常见问题及解决方案",
        ],
        "日常对话": [
            "你好，我想了解{topic}",
            "能帮我推荐一些{category}吗？",
            "我遇到了{problem}，该怎么办？",
        ],
        "知识科普": [
            "介绍一下{subject}的历史",
            "{phenomenon}是什么原因造成的？",
            "解释{theory}的基本概念",
        ],
        "创意写作": [
            "写一篇关于{theme}的短文",
            "创作一个以{character}为主角的故事开头",
            "描述一个{scene}的场景",
        ],
        "翻译任务": [
            "将以下中文翻译成英文：{text}",
            "将以下英文翻译成中文：{text}",
            "用简洁的语言解释{phrase}的含义",
        ],
        "数学推理": [
            "计算{num1} {operator} {num2} = ?",
            "解决这个问题：{problem}",
            "解释{concept}的数学含义",
        ],
        "代码生成": [
            "用Python写一个{function}函数",
            "实现一个{class_name}类",
            "编写代码解决{problem}",
        ],
        "情感分析": [
            "分析以下文本的情感倾向：{text}",
            "这个评论是正面还是负面的？{review}",
            "判断以下句子表达的情绪：{sentence}",
        ],
        "文本摘要": [
            "为以下文章写一个简短摘要：{article}",
            "用一句话概括以下内容：{content}",
            "提取以下段落的主要观点：{paragraph}",
        ],
        "问题分类": [
            "这个问题属于哪个类别？{question}",
            "判断以下请求的意图：{request}",
            "将以下问题归类：{query}",
        ],
    }
    
    all_success = True
    
    for topic, template_list in templates.items():
        print(f"\n[测试] 主题: {topic}")
        for template in template_list:
            try:
                # 使用 .replace() 方法（修复后的方式）
                result = template.replace("{tech}", test_data["tech"])
                result = result.replace("{feature}", test_data["feature"])
                result = result.replace("{concept}", test_data["concept"])
                result = result.replace("{tool}", test_data["tool"])
                result = result.replace("{topic}", test_data["topic_val"])
                result = result.replace("{category}", test_data["category"])
                result = result.replace("{problem}", test_data["problem"])
                result = result.replace("{subject}", test_data["subject"])
                result = result.replace("{phenomenon}", test_data["phenomenon"])
                result = result.replace("{theory}", test_data["theory"])
                result = result.replace("{theme}", test_data["theme"])
                result = result.replace("{character}", test_data["character"])
                result = result.replace("{scene}", test_data["scene"])
                result = result.replace("{text}", test_data["text"])
                result = result.replace("{phrase}", test_data["phrase"])
                result = result.replace("{num1}", test_data["num1"])
                result = result.replace("{num2}", test_data["num2"])
                result = result.replace("{operator}", test_data["operator"])
                result = result.replace("{function}", test_data["function"])
                result = result.replace("{class_name}", test_data["class_name"])
                result = result.replace("{review}", test_data["review"])
                result = result.replace("{sentence}", test_data["sentence"])
                result = result.replace("{article}", test_data["article"])
                result = result.replace("{content}", test_data["content"])
                result = result.replace("{paragraph}", test_data["paragraph"])
                result = result.replace("{question}", test_data["question"])
                result = result.replace("{request}", test_data["request"])
                result = result.replace("{query}", test_data["query"])
                
                print(f"  ✓ 模板: {template[:50]}... → {result[:60]}...")
                
                # 验证结果中没有剩余的占位符
                if "{" in result and "}" in result:
                    print(f"    ⚠ 警告: 结果中可能还有未替换的占位符: {result}")
                
            except Exception as e:
                print(f"  ✗ 错误: {template}")
                print(f"    异常: {e}")
                all_success = False
    
    return all_success


def test_format_vs_replace():
    """对比 .format() 和 .replace() 的行为"""
    
    print("\n" + "=" * 60)
    print("对比 .format() 和 .replace() 的行为")
    print("=" * 60)
    
    test_cases = [
        {
            "template": "创作一个以{character}为主角的故事开头",
            "description": "模板只有 {character}",
            "format_args": {"theme": "未来城市"},  # 错误的参数
            "replace_pairs": [("{theme}", "未来城市"), ("{character}", "勇敢的探险家"), ("{scene}", "宁静的清晨")]
        },
        {
            "template": "如何在{tech}中实现{feature}？",
            "description": "模板有 {tech}{feature}",
            "format_args": {"tech": "Python", "feature": "文件读写"},  # 正确的参数
            "replace_pairs": [("{tech}", "Python"), ("{feature}", "文件读写")]
        },
    ]
    
    for case in test_cases:
        print(f"\n[测试] {case['description']}")
        print(f"  模板: {case['template']}")
        
        # 测试 .format()
        print(f"\n  测试 .format():")
        try:
            result = case['template'].format(**case['format_args'])
            print(f"    ✓ 成功: {result}")
        except KeyError as e:
            print(f"    ✗ KeyError: {e}")
        except Exception as e:
            print(f"    ✗ 错误: {e}")
        
        # 测试 .replace()
        print(f"\n  测试 .replace():")
        try:
            result = case['template']
            for old, new in case['replace_pairs']:
                result = result.replace(old, new)
            print(f"    ✓ 成功: {result}")
        except Exception as e:
            print(f"    ✗ 错误: {e}")


def test_technical_response():
    """测试 _generate_technical_response 中的字典字面量转义"""
    
    print("\n" + "=" * 60)
    print("测试 _generate_technical_response 中的字典字面量转义")
    print("=" * 60)
    
    # 修复前的字符串 (包含 {'key': 'value'})
    bad_string = "POST请求示例：\n```python\nresponse = requests.post('url', json={'key': 'value'})\n```"
    
    # 修复后的字符串 (使用 {{'key': 'value'}})
    good_string = "POST请求示例：\n```python\nresponse = requests.post('url', json={{'key': 'value'}})\n```"
    
    print(f"\n原始字符串（包含 {{'key': 'value'}}）:")
    print(f"  {good_string}")
    
    print(f"\n测试 .format() 修复后的字符串:")
    try:
        result = good_string.format()
        print(f"  ✓ 成功:")
        print(result)
    except Exception as e:
        print(f"  ✗ 错误: {e}")
    
    print(f"\n对比：修复前的字符串（使用 {{'key': 'value'}} 但没有转义）:")
    try:
        result = bad_string.format()
        print(f"  ✓ 成功: {result}")
    except Exception as e:
        print(f"  ✗ 错误: {e}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("开始测试...")
    print("=" * 60)
    
    # 测试 1: 模板替换逻辑
    success1 = test_template_replacement()
    
    # 测试 2: .format() vs .replace() 对比
    test_format_vs_replace()
    
    # 测试 3: 字典字面量转义
    test_technical_response()
    
    print("\n" + "=" * 60)
    if success1:
        print("✓ 核心逻辑测试通过！")
    else:
        print("✗ 部分测试失败")
    print("=" * 60)
