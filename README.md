# NLP Fine-Tuning with QLoRA

# 基于 QLoRA 的中文对话模型微调

Fine-tune Qwen2.5-3B-Instruct for Chinese dialogue using QLoRA on a single consumer GPU (RTX 3060 6GB).

使用 QLoRA 在单张消费级 GPU（RTX 3060 6GB）上微调 Qwen2.5-3B-Instruct 中文对话模型。

---

## Quick Start / 快速开始

```bash
# Create environment / 创建环境
conda env create -f environment.yml
conda activate nlp-qlora
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# Train / 训练
python train_simple.py

# Test chat / 测试对话
python test_chat.py

# Export to Ollama / 导出到 Ollama
python export_ollama.py
ollama run qwen-finetuned
```

---

## Features / 特性

- **QLoRA**: 4-bit quantization + LoRA, ~6GB VRAM usage
- **Multi-dataset**: Switch datasets via `config.yaml`, each with independent output directory
- **ChatML format**: Native Qwen chat template support
- **Ollama export**: One-click export to local Ollama for production use
- **Single config**: All parameters in `config.yaml`, no code changes needed

---

## Project Structure / 项目结构

```
nlp-turn-fining/
├── config.yaml          # All training/inference parameters / 所有参数配置
├── train_simple.py      # Main training script / 训练脚本
├── test_chat.py         # Test fine-tuned model / 测试微调模型
├── export_ollama.py     # Export to Ollama format / 导出 Ollama 格式
├── check_env.py         # Environment diagnostics / 环境诊断
├── analyze_data.py      # Dataset analysis / 数据集分析
├── requirements.txt     # Python dependencies / Python 依赖
├── environment.yml      # Conda environment / Conda 环境
├── datasets/            # Training datasets / 训练数据集
│   └── luxun/           # Lu Xun style dialogue / 鲁迅风格对话
├── models/              # Base models (not in repo) / 基础模型
└── outputs/             # Fine-tuned models (not in repo) / 微调模型
```

---

## Configuration / 配置

All parameters are in `config.yaml`:

所有参数集中在 `config.yaml`：

```yaml
# Switch dataset / 切换数据集
current_dataset: "luxun"

# Available datasets / 可用数据集
datasets:
  luxun:           # Local dataset / 本地数据集
    type: "local"
    path: "./datasets/luxun/luxun.json"
  belle_1m:        # Remote HuggingFace dataset / 远程 HuggingFace 数据集
    type: "remote"
    name: "BelleGroup/train_1M_CN"
```

### Key Parameters / 核心参数

| Parameter / 参数 | Default / 默认值 | Description / 说明 |
|---|---|---|
| `current_dataset` | `luxun` | Active dataset / 当前数据集 |
| `quantization.load_in_4bit` | `true` | 4-bit quantization / 4-bit 量化 |
| `lora.r` | `16` | LoRA rank / LoRA 秩 |
| `sft.max_seq_length` | `512` | Max sequence length / 最大序列长度 |
| `training.batch_size` | `1` | Batch size per device / 单设备批大小 |
| `training.learning_rate` | `2e-4` | Learning rate / 学习率 |

---

## Hardware Requirements / 硬件要求

- **Minimum**: NVIDIA GPU with 6GB VRAM (RTX 3060 Laptop)
- **Recommended**: 8GB+ VRAM for larger batch sizes
- **RAM**: 16GB+ system memory
- **Storage**: ~10GB for model + dataset

- **最低配置**: 6GB 显存 NVIDIA GPU（RTX 3060 Laptop）
- **推荐配置**: 8GB+ 显存以使用更大批大小
- **内存**: 16GB+ 系统内存
- **存储**: 模型 + 数据集约 10GB

---

## Adding Custom Dataset / 添加自定义数据集

1. Create JSON file in `datasets/your_dataset/`:

在 `datasets/your_dataset/` 创建 JSON 文件：

```json
[
  {"instruction": "问题", "input": "", "output": "回答"},
  {"instruction": "问题", "input": "补充信息", "output": "回答"}
]
```

2. Add config in `config.yaml`:

在 `config.yaml` 添加配置：

```yaml
datasets:
  your_dataset:
    type: "local"
    path: "./datasets/your_dataset/data.json"
    output_dir: "./outputs/your_dataset"
    training:
      batch_size: 1
      num_train_epochs: 3
    sft:
      max_seq_length: 512
```

3. Set `current_dataset: "your_dataset"` and run `python train_simple.py`

设置 `current_dataset: "your_dataset"` 然后运行 `python train_simple.py`

---

## Troubleshooting / 常见问题

| Problem / 问题 | Solution / 解决方案 |
|---|---|
| OOM (Out of Memory) | Reduce `max_seq_length` or `gradient_accumulation_steps` in config |
| Model download slow | Set `local_path` in config to use local model |
| Version conflicts | See [ISSUES_FOR_AI.md](ISSUES_FOR_AI.md) for compatible versions |
| CUDA error | Ensure PyTorch CUDA version matches your system CUDA |

| 问题 | 解决方案 |
|---|---|
| 显存不足 (OOM) | 在 config 中降低 `max_seq_length` 或 `gradient_accumulation_steps` |
| 模型下载慢 | 在 config 中设置 `local_path` 使用本地模型 |
| 版本冲突 | 查看 [ISSUES_FOR_AI.md](ISSUES_FOR_AI.md) 获取兼容版本组合 |
| CUDA 错误 | 确保 PyTorch CUDA 版本与系统 CUDA 匹配 |

---

## Compatible Versions / 兼容版本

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

---

## License

This project is for educational purposes.
