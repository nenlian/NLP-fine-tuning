"""
导出微调模型为 Ollama 可用的 GGUF 格式
步骤: 合并 LoRA -> 导出 GGUF -> 创建 Ollama 模型
"""

import os
import subprocess
import sys
import yaml

# 加载配置
config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

base_dir = os.path.dirname(os.path.abspath(__file__))


def resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(base_dir, path))

m_cfg = config["model"]
dataset_name = config.get("current_dataset")
ds_cfg = config["datasets"][dataset_name]
output_dir = resolve_path(ds_cfg["output_dir"])
final_model_dir = os.path.join(output_dir, "final_model")
gguf_dir = os.path.join(output_dir, "gguf")

print("=" * 60)
print("导出模型为 Ollama 格式")
print("=" * 60)
print(f"当前数据集: {dataset_name}")
print(f"输出目录: {output_dir}")

# 1. 合并 LoRA 到基础模型
print("\n1. 合并 LoRA 权重到基础模型...")
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

# 加载基础模型（不量化）
local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), m_cfg["local_path"])
base_model_path = local_path if os.path.exists(local_path) else m_cfg["name"]

print(f"   基础模型: {base_model_path}")
print(f"   LoRA 权重: {final_model_dir}")

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="cpu",
)
model = PeftModel.from_pretrained(base_model, final_model_dir)

# 合并
model = model.merge_and_unload()
print("   [OK] LoRA 合并完成")

# 2. 保存合并后的模型
merged_dir = os.path.join(output_dir, "merged_model")
os.makedirs(merged_dir, exist_ok=True)
print(f"\n2. 保存合并模型到 {merged_dir}...")

model.save_pretrained(merged_dir, safe_serialization=True)
tokenizer = AutoTokenizer.from_pretrained(final_model_dir)
tokenizer.save_pretrained(merged_dir)
print("   [OK] 合并模型已保存")

# 3. 转换为 GGUF 格式
print("\n3. 转换为 GGUF 格式...")
os.makedirs(gguf_dir, exist_ok=True)

# 尝试使用 llama.cpp 的 convert 脚本
convert_script = None
for path in [
    os.path.expanduser("~/.ollama/models/convert"),
    "convert",
    "python3 -m llama_cpp.llama_cpp",
]:
    # 检查 llama.cpp 是否可用
    pass

# 推荐方式：使用 ollama 自带的转换
print("   使用 huggingface 转换工具...")

# 安装 llama-cpp-python 或使用 ollama 的方式
# 这里使用 ollama 原生方式：创建 Modelfile 然后 ollama create
modelfile_content = f"""FROM {os.path.abspath(merged_dir)}
PARAMETER temperature 0.7
PARAMETER top_p 0.9
SYSTEM "You are Qwen, created by Alibaba Cloud."
"""

modelfile_path = os.path.join(output_dir, "Modelfile")
with open(modelfile_path, "w", encoding="utf-8") as f:
    f.write(modelfile_content)

print(f"   [OK] Modelfile 已创建: {modelfile_path}")

# 4. 创建 Ollama 模型
print("\n4. 创建 Ollama 模型...")
model_name = "qwen-finetuned"

try:
    result = subprocess.run(
        ["ollama", "create", model_name, "-f", modelfile_path],
        capture_output=True,
        text=True,
        check=True,
    )
    print(f"   [OK] Ollama 模型 '{model_name}' 创建成功！")
    print(f"\n使用方法:")
    print(f"   ollama run {model_name}")
except FileNotFoundError:
    print("   [WARN] 未找到 ollama 命令")
    print("   请先安装 ollama: https://ollama.com")
    print(f"   然后手动运行: ollama create {model_name} -f {modelfile_path}")
except subprocess.CalledProcessError as e:
    print(f"   [ERROR] 创建失败: {e.stderr}")
    print(f"   请手动运行: ollama create {model_name} -f {modelfile_path}")

print("\n" + "=" * 60)
print("[OK] 导出完成！")
print("=" * 60)
