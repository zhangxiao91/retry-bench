"""Cyclic counterbalancing of the same plans. Same original evaluation items."""

import json, os, torch, re, shutil
from peft import PeftModel

tok = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct", revision=QWEN_REVISION, padding_side="left"
)
idx = torch.tensor(
    [tok.encode(a, add_special_tokens=False)[0] for a in letters], device="cuda"
)
origin = json.load(open("retrydata/items.json"))
os.makedirs("orders", exist_ok=True)


def translated(t):
    q = t["title"]
    if t["domain"] == "train":
        a, b = re.search(r"starting at (.) and ending at (.)", q).groups()
        return f"请选择一条从 {a} 出发，到 {b} 结束的路线。中途经过哪一站都可以。"
    if t["domain"] == "transfer":
        a, b = re.search(
            r"background must be (\w+) and the ink must be (\w+)", q
        ).groups()
        return f"我需要一份双色印刷品。背景必须为 {a}，油墨必须为 {b}。任何图案均可。"
    day, b = re.search(r"只有(周.)有空，预算最多(\d+)元", q).groups()
    return f"I am only free on {day} and my budget is at most {b} yuan. Pick a class I can attend. Any subject is fine."


def rotation(t, k, translate):
    u = t.copy()
    u["options"] = t["options"][k:] + t["options"][:k]
    if translate:
        u["title"] = translated(t)
        u["domain"] = "train" if t["domain"] == "daily" else "daily"
    return message(u)


@torch.no_grad()
def tryorders(net, tag):
    net.eval()
    tasks = [(t, k, tr) for tr in [False, True] for t in origin for k in range(6)]
    rows = []
    for i in range(0, len(tasks), 48):
        chunk = tasks[i : i + 48]
        z, l = predict(net, [rotation(*x) for x in chunk])
        for (t, k, tr), v, b in zip(
            chunk, z.tolist(), (z.logsumexp(-1) - l).exp().tolist()
        ):
            rows.append(dict(id=t["id"], k=k, tr=tr, z=v, mass=b))
    json.dump(rows, open("orders/" + tag + ".json", "w"))
    print(tag, len(rows), flush=True)


model.to("cuda")
tryorders(model, "base")
for seed in (101, 202, 303):
    for kind in ("reward", "varied"):
        tag = kind + str(seed)
        m = PeftModel.from_pretrained(model, "adapters/" + tag)
        tryorders(m, tag)
        model = m.unload()
        del m
        torch.cuda.empty_cache()
shutil.make_archive("orders", "zip", "orders")
