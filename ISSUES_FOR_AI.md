# 问题清单

## 目标

用 QLoRA 微调中文对话模型，要求：

- 4-bit 量化
- `max_seq_length=2048`
- `gradient_checkpointing=True`
- 使用中文对话数据集演示
- 微调后可以用 `model.generate()` 聊天

## 已解决的问题

### 1. tokenizers 版本冲突

```text
tokenizers>=0.19,<0.20 is required for a normal functioning of this module, but found tokenizers==0.22.2
```

**解决**: 锁定 `tokenizers>=0.19,<0.20`

### 2. TRL 版本不兼容

```text
trl 1.4.0 requires transformers>=4.56.2
```

**解决**: 降级 trl 到 0.8.6

### 3. numpy 2.0 兼容性

numpy 2.0+ 与部分旧库不兼容

**解决**: 锁定 `numpy>=1.24.0,<2.0.0`

## 兼容版本组合

```
torch==2.4.0+cu121
transformers==4.41.2
tokenizers>=0.19,<0.20
peft==0.11.1
trl==0.8.6
datasets==2.19.0
bitsandbytes==0.43.1
accelerate==0.30.0
numpy>=1.24.0,<2.0.0
```

## 环境信息

- Windows / Conda 环境名：`nlp-qlora` / Python：`3.10`
- GPU：`NVIDIA GeForce RTX 3060 Laptop GPU`（约 `6.44 GB`）
- CUDA：`12.1`
