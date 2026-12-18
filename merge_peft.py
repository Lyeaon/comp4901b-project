# this is for merging on Mac
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ADAPTER = "runs/sft_cot/checkpoint-1400"
OUT = "runs/sft_cot/merged"

# 从 adapter_config.json 读取 base model 路径
with open(f"{ADAPTER}/adapter_config.json") as f:
    base = json.load(f)["base_model_name_or_path"]
    base = base.replace("-bnb-4bit", "")   # 回到 fp16 非量化版本

# 用 adapter 目录下的 tokenizer（如果有），否则从 base model 加载
tok = AutoTokenizer.from_pretrained(ADAPTER)

model = AutoModelForCausalLM.from_pretrained(
    base,
    torch_dtype=torch.float16,
    device_map="cpu",   # Mac 上合并不需要 GPU
)

model = PeftModel.from_pretrained(model, ADAPTER)
model = model.merge_and_unload()

model.save_pretrained(OUT, safe_serialization=True)
tok.save_pretrained(OUT)
print(f"merged fp16 -> {OUT}")