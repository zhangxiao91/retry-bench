import os

os.environ.update(
    HF_HUB_DISABLE_XET="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TOKENIZERS_PARALLELISM="false",
)
import torch, transformers, peft
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "Qwen/Qwen2.5-1.5B-Instruct"
print(
    "environment",
    torch.__version__,
    transformers.__version__,
    peft.__version__,
    torch.cuda.get_device_name(),
    flush=True,
)
QWEN_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
tok = AutoTokenizer.from_pretrained(name, revision=QWEN_REVISION, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(
    name,
    revision=QWEN_REVISION,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa",
).eval()
print(name, model.config._commit_hash, torch.cuda.memory_allocated(), flush=True)
