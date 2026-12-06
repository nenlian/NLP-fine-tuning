"""测试微调后的模型对话"""

import torch
import os
import yaml
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import AutoPeftModelForCausalLM

# 加载配置
config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

base_dir = os.path.dirname(os.path.abspath(__file__))


def resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(base_dir, path))

dataset_name = config.get("current_dataset")
ds_cfg = config["datasets"][dataset_name]
output_dir = resolve_path(ds_cfg["output_dir"])

# 优先使用 final_model，否则用最新 checkpoint
model_dir = os.path.join(output_dir, "final_model")
if not os.path.exists(model_dir):
    checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    if checkpoints:
        latest = max(checkpoints, key=lambda x: int(x.split("-")[1]))
        model_dir = os.path.join(output_dir, latest)

print(f"加载模型: {model_dir}")

# 量化配置（从 config 读取，与训练保持一致）
q_cfg = config["quantization"]
compute_dtype = torch.bfloat16 if q_cfg["compute_dtype"] == "bfloat16" else torch.float16
bnb_config = BitsAndBytesConfig(
    load_in_4bit=q_cfg["load_in_4bit"],
    bnb_4bit_use_double_quant=q_cfg["use_double_quant"],
    bnb_4bit_quant_type=q_cfg["quant_type"],
    bnb_4bit_compute_dtype=compute_dtype,
)

# 加载模型
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoPeftModelForCausalLM.from_pretrained(
    model_dir,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
model.eval()

# 从 config 读取推理参数
i_cfg = config["inference"]

# 逐个测试查询
test_queries = i_cfg.get("test_queries", ["你好"])

# 逐个生成回应
for idx, query in enumerate(test_queries, 1):
    print(f"\n【测试 {idx}】")
    messages = [
        {"role": "system", "content": i_cfg["system_prompt"]},
        {"role": "user", "content": query},
    ]
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=i_cfg["max_new_tokens"],
            temperature=i_cfg["temperature"],
            top_p=i_cfg["top_p"],
            do_sample=i_cfg["do_sample"],
            repetition_penalty=i_cfg["repetition_penalty"],
        )
    
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"Q: {query}")
    print(f"A: {response}")
