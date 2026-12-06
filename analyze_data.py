"""分析数据集"""
import json

with open("datasets/luxun/luxun.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"总条数: {len(data)}")
print(f"字段: {list(data[0].keys())}")

has_input = sum(1 for d in data if d.get("input", "").strip())
print(f"有 input 字段的条数: {has_input}")

avg_len = sum(len(d.get("output", "")) for d in data) / len(data)
print(f"平均输出长度: {avg_len:.0f} 字符")

max_len = max(len(d.get("output", "")) for d in data)
print(f"最长输出: {max_len} 字符")

min_len = min(len(d.get("output", "")) for d in data)
print(f"最短输出: {min_len} 字符")
