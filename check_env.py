#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
环境诊断脚本 - 验证所有依赖是否正确安装
"""

import sys
import platform
import io

# 设置标准输出编码为 UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def print_section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def check_import(package_name, display_name=None):
    display_name = display_name or package_name
    try:
        module = __import__(package_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"[OK] {display_name:20s} {version:15s}")
        return True
    except ImportError as e:
        print(f"[FAIL] {display_name:20s} ERROR: {str(e)}")
        return False

def main():
    print_section("系统信息")
    print(f"Python 版本:  {sys.version}")
    print(f"操作系统:    {platform.system()} {platform.release()}")
    print(f"架构:        {platform.machine()}")

    print_section("PyTorch 和 CUDA")
    try:
        import torch
        print(f"[OK] PyTorch       {torch.__version__}")
        print(f"  CUDA 可用:    {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU 设备:     {torch.cuda.get_device_name(0)}")
            print(f"  GPU 显存:     {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            print(f"  CUDA 版本:    {torch.version.cuda}")
    except ImportError:
        print("[FAIL] PyTorch       无法导入")

    print_section("Transformers 生态")
    for pkg, display in [
        ('transformers', 'Transformers'),
        ('peft', 'PEFT'),
        ('datasets', 'Datasets'),
        ('accelerate', 'Accelerate'),
        ('trl', 'TRL'),
    ]:
        check_import(pkg, display)

    print_section("量化和优化")
    for pkg, display in [
        ('bitsandbytes', 'BitsAndBytes'),
        ('huggingface_hub', 'HuggingFace Hub'),
    ]:
        check_import(pkg, display)

    print_section("通用库")
    for pkg, display in [
        ('numpy', 'NumPy'),
        ('scipy', 'SciPy'),
        ('sklearn', 'Scikit-Learn'),
    ]:
        check_import(pkg, display)

    print_section("功能测试")

    import torch

    try:
        from transformers import BitsAndBytesConfig
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        print("[OK] BitsAndBytesConfig  能正常创建")
    except Exception as e:
        print(f"[FAIL] BitsAndBytesConfig  {str(e)}")

    try:
        from peft import LoraConfig
        config = LoraConfig(
            r=16, lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"
        )
        print("[OK] LoraConfig          能正常创建")
    except Exception as e:
        print(f"[FAIL] LoraConfig          {str(e)}")

    try:
        from transformers import AutoTokenizer
        print("[OK] AutoTokenizer       能正常导入")
    except Exception as e:
        print(f"[FAIL] AutoTokenizer       {str(e)}")

    print_section("环境检查完成")
    print("\n建议:")
    print("  1. 如果所有项都显示 [OK]，说明环境配置正确")
    print("  2. 如果有 [FAIL] 项，请运行: pip install -r requirements.txt")
    print("  3. 要启动训练，运行: python train_simple.py\n")

if __name__ == "__main__":
    main()
