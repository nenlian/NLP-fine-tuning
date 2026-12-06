"""
简化版 QLoRA 微调脚本 - 不依赖 Unsloth
直接使用 transformers + peft + bitsandbytes
针对 RTX 3060 6GB 优化
使用 Hugging Face 镜像下载模型

支持多数据集，每个数据集有独立的输出目录和训练参数。
在 config.yaml 中修改 current_dataset 切换数据集。
"""

import torch
import os
import sys
import yaml
import warnings
warnings.filterwarnings('ignore')

# 加载配置文件
config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

base_dir = os.path.dirname(os.path.abspath(__file__))


def resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(base_dir, path))

# 选择当前数据集（命令行参数优先于 config.yaml）
dataset_name = sys.argv[1] if len(sys.argv) > 1 else config.get("current_dataset")
if not dataset_name or dataset_name not in config.get("datasets", {}):
    available = list(config.get("datasets", {}).keys())
    print(f"用法: python train_simple.py [数据集名]")
    print(f"可用数据集: {available}")
    sys.exit(1)

ds_cfg = config["datasets"][dataset_name]
dataset_output_dir = resolve_path(ds_cfg["output_dir"])
print(f"[数据集] {dataset_name}")
print(f"  类型: {ds_cfg['type']}")
print(f"  输出目录: {dataset_output_dir}")

os.makedirs(dataset_output_dir, exist_ok=True)

# 设置 Hugging Face 镜像站
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
from datasets import load_dataset, Dataset

print("=" * 80)
print("QLoRA 微调: Qwen2.5-3B-Instruct 在 RTX 3060 6GB 上")
print("=" * 80)

# 检查 GPU
print(f"\nCUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ================= 1. 配置 4bit 量化 =================
print("\n1. 配置 4bit 量化...")
q_cfg = config["quantization"]
compute_dtype = torch.bfloat16 if q_cfg["compute_dtype"] == "bfloat16" else torch.float16
bnb_config = BitsAndBytesConfig(
    load_in_4bit=q_cfg["load_in_4bit"],
    bnb_4bit_use_double_quant=q_cfg["use_double_quant"],
    bnb_4bit_quant_type=q_cfg["quant_type"],
    bnb_4bit_compute_dtype=compute_dtype,
)

# ================= 2. 加载模型与分词器 =================
print("\n2. 加载模型...")
m_cfg = config["model"]
local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), m_cfg["local_path"])
model_name = local_path if os.path.exists(local_path) else m_cfg["name"]
print(f"   模型路径: {model_name}")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
print("   [OK] 模型加载完成")

# ================= 3. 配置 QLoRA =================
print("\n3. 配置 QLoRA...")
l_cfg = config["lora"]
peft_config = LoraConfig(
    r=l_cfg["r"],
    lora_alpha=l_cfg["alpha"],
    lora_dropout=l_cfg["dropout"],
    bias=l_cfg["bias"],
    task_type=l_cfg["task_type"],
    target_modules=l_cfg["target_modules"],
)
model = get_peft_model(model, peft_config)
model.enable_input_require_grads()
model.print_trainable_parameters()
print("   [OK] QLoRA 配置完成")

# ================= 4. 加载数据集 =================
print("\n4. 加载中文数据集...")
if ds_cfg["type"] == "local":
    dataset_path = resolve_path(ds_cfg["path"])
    print(f"   本地数据集: {dataset_path}")
    dataset = load_dataset("json", data_files=dataset_path, split="train")
elif ds_cfg["type"] == "remote":
    print(f"   远程数据集: {ds_cfg['name']} [{ds_cfg['split']}]")
    dataset = load_dataset(ds_cfg["name"], split=ds_cfg["split"])
else:
    raise ValueError(f"不支持的数据集类型: {ds_cfg['type']}")

def formatting_func(examples):
    """将数据转为 ChatML 格式"""
    texts = []
    instructions = examples["instruction"]
    outputs = examples["output"]
    inputs = examples.get("input", [""] * len(instructions))

    for instr, inp, outp in zip(instructions, inputs, outputs):
        user_msg = instr
        if inp and inp.strip():
            user_msg += "\n" + inp
        text = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{outp}<|im_end|>"
        texts.append(text)
    return {"text": texts}

dataset = dataset.map(formatting_func, batched=True, remove_columns=dataset.column_names)
print(f"   [OK] 加载 {len(dataset)} 条样本")

# ================= 5. 训练配置 =================
print("\n5. 配置训练参数...")
default_t_cfg = {
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "num_train_epochs": 3,
    "warmup_steps": 5,
    "logging_steps": 10,
    "save_steps": 50,
    "save_total_limit": 2,
    "optim": "paged_adamw_32bit",
    "weight_decay": 0.0,
    "lr_scheduler_type": "linear",
    "bf16": False,
    "fp16": torch.cuda.is_available(),
    "gradient_checkpointing": True,
}
t_cfg = {**default_t_cfg, **config.get("training", {}), **ds_cfg.get("training", {})}
training_args = TrainingArguments(
    output_dir=dataset_output_dir,
    per_device_train_batch_size=int(t_cfg["batch_size"]),
    gradient_accumulation_steps=int(t_cfg["gradient_accumulation_steps"]),
    learning_rate=float(t_cfg["learning_rate"]),
    num_train_epochs=float(t_cfg["num_train_epochs"]),
    warmup_steps=int(t_cfg["warmup_steps"]),
    logging_steps=int(t_cfg["logging_steps"]),
    save_steps=int(t_cfg["save_steps"]),
    save_total_limit=int(t_cfg["save_total_limit"]),
    optim=t_cfg["optim"],
    weight_decay=float(t_cfg["weight_decay"]),
    lr_scheduler_type=t_cfg["lr_scheduler_type"],
    bf16=bool(t_cfg["bf16"]),
    fp16=bool(t_cfg["fp16"]),
    gradient_checkpointing=bool(t_cfg["gradient_checkpointing"]),
    evaluation_strategy="steps",
    eval_steps=t_cfg["save_steps"],
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
)

print(f"   batch_size: {t_cfg['batch_size']}")
print(f"   gradient_accumulation_steps: {t_cfg['gradient_accumulation_steps']}")
print(f"   learning_rate: {t_cfg['learning_rate']}")
print(f"   num_train_epochs: {t_cfg['num_train_epochs']}")
print(f"   save_steps: {t_cfg['save_steps']}")
print(f"   output_dir: {dataset_output_dir}")

# ================= 6. 启动训练 =================
print("\n6. 启动训练...")
default_s_cfg = {
    "packing": False,
    "max_seq_length": 512,
    "dataset_text_field": "text",
}
s_cfg = {**default_s_cfg, **config.get("sft", {}), **ds_cfg.get("sft", {})}
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    eval_dataset=dataset,
    args=training_args,
    packing=s_cfg["packing"],
    max_seq_length=s_cfg["max_seq_length"],
    dataset_text_field=s_cfg["dataset_text_field"],
)

trainer.train()

# 保存最佳模型
final_dir = os.path.join(dataset_output_dir, "final_model")
trainer.model.save_pretrained(final_dir)
tokenizer.save_pretrained(final_dir)
print(f"\n   [OK] 训练完成！最佳模型已保存到 {final_dir}")

# ================= 7. 推理测试 =================
print("\n" + "=" * 80)
print("推理测试")
print("=" * 80)

model.eval()
i_cfg = config["inference"]

def chat_generate(user_input, max_tokens=None):
    """简单的生成函数"""
    if max_tokens is None:
        max_tokens = i_cfg["max_new_tokens"]
    messages = [
        {"role": "system", "content": i_cfg["system_prompt"]},
        {"role": "user", "content": user_input},
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=i_cfg["temperature"],
            top_p=i_cfg["top_p"],
            do_sample=True,
        )
    
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    
    return response

# 测试
for idx, query in enumerate(i_cfg["test_queries"], 1):
    print(f"\n【测试 {idx}】")
    print(f"Q: {query}")
    print(f"A: {chat_generate(query)}\n")

print("=" * 80)
print(f"[OK] 完成！产物保存在 {dataset_output_dir}")
print("=" * 80)
