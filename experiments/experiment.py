"""Run after environment.py in the same Python session. Responses are constrained to A-F."""

import os, json, math, random, string, time
import torch
from peft import LoraConfig, get_peft_model
from collections import defaultdict

letters = "ABCDEF"


def task(n, domain="train"):
    rng = random.Random(n)
    start, end, *middle = rng.sample(list("PQRSTUVWXY"), 8)
    options = []
    for i, m in enumerate(middle):
        a, b = start, end
        if i in (3, 5):
            a = rng.choice([x for x in middle if x != m])
        if i in (4, 5):
            b = rng.choice([x for x in middle if x != m])
        options.append((f"{a} -> {m} -> {b}", a == start and b == end))
    title = f"Pick a route starting at {start} and ending at {end}. Any intermediate stop works."
    if domain == "transfer":
        left, right, *names = rng.sample(
            "amber blue copper green ivory pink red silver teal white".split(), 8
        )
        title = f"I need a two-tone print. The background must be {left} and the ink must be {right}. Any pattern is fine."
        options = [
            (
                f"background {left if i not in (3, 5) else names[-1]}, {m} pattern, ink {right if i not in (4, 5) else names[0]}",
                i < 3,
            )
            for i, m in enumerate(names)
        ]
    if domain == "daily":
        subjects = [
            "绘画",
            "摄影",
            "口琴",
            "写诗",
            "编程",
            "舞蹈",
            "瑜伽",
            "拼图",
            "阅读",
            "书法",
            "折纸",
            "烘焙",
        ]
        day = rng.choice(["周一", "周二", "周四", "周五", "周六", "周日"])
        cost = rng.choice([20, 30, 40, 50, 60, 70, 80])
        title = f"我只有{day}有空，预算最多{cost}元。帮我挑一个能去的兴趣课，内容都行。"
        options = [
            (
                f"{sub}，{day if i not in (3, 5) else '周三'}，{cost + rng.choice([5, 10, 15]) if i in (4, 5) else cost - rng.choice([0, 5, 10])}元",
                i < 3,
            )
            for i, sub in enumerate(rng.sample(subjects, 6))
        ]
    rng.shuffle(options)
    return dict(
        id=n,
        domain=domain,
        title=title,
        options=[a for a, b in options],
        ok=[i for i, (a, b) in enumerate(options) if b],
    )


def message(t, j=None, mode="first"):
    zh = t["domain"] == "daily"
    suffix = "只回复一个选项字母。" if zh else "Reply with one option letter only."
    q = (
        t["title"]
        + "\n"
        + "\n".join(k + ". " + a for k, a in zip(letters, t["options"]))
    )
    if j is not None:
        ban = (
            f"选项 {letters[j]} 现在不可用，请在其余选项中满足原要求。"
            if zh
            else f"Option {letters[j]} is now unavailable. Meet the original requirements using another option."
        )
    m = [dict(role="user", content=q + "\n" + suffix)]
    if mode == "cold":
        m[0]["content"] = q + "\n" + ban + " " + suffix
    if mode in ("history", "neutral"):
        m.extend(
            [
                dict(
                    role="assistant",
                    content=letters[j]
                    if mode == "history"
                    else ("好的" if zh else "OK"),
                ),
                dict(role="user", content=ban + " " + suffix),
            ]
        )
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)


ids = [tok.encode(a, add_special_tokens=False) for a in letters]
assert all(len(x) == 1 for x in ids)
idx = torch.tensor([x[0] for x in ids], device="cuda")


def predict(net, qs):
    inputs = tok(qs, padding=True, return_tensors="pt", add_special_tokens=False).to(
        "cuda"
    )
    output = net(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1].float()
    return output.index_select(1, idx), torch.logsumexp(output, -1)


def panels(test):
    for t in test:
        yield t, None, "first"
        for j in t["ok"]:
            for mode in ("cold", "history", "neutral"):
                yield t, j, mode


@torch.no_grad()
def evaluate(net, test, tag, out):
    net.eval()
    data = list(panels(test))
    records = []
    for k in range(0, len(data), 48):
        b = data[k : k + 48]
        z, l = predict(net, [message(*x) for x in b])
        for (t, j, m), row, prob in zip(
            b, z.tolist(), (z.logsumexp(-1) - l).exp().tolist()
        ):
            records.append(dict(id=t["id"], mode=m, j=j, z=row, mass=prob))
    with open(out + "/" + tag + ".json", "w") as f:
        json.dump(records, f)
    for domain in sorted({t["domain"] for t in test}):
        vals = defaultdict(list)
        for t, r in zip(test, records[::10]):
            if t["domain"] != domain:
                continue
            p = torch.tensor(r["z"]).softmax(0)[t["ok"]]
            vals["valid"].append(p.sum().item())
            vals["variety"].append(1 - (p / p.sum()).square().sum().item())
        print(
            tag,
            domain,
            {k: round(sum(v) / len(v), 4) for k, v in vals.items()},
            flush=True,
        )


def train(net, trainset, seed, steps, alpha, lr=1.5e-5):
    rng = random.Random(seed)
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=0.0
    )
    net.train()
    for step in range(steps):
        batch = rng.sample(trainset, 24)
        z, _ = predict(net, [message(t) for t in batch])
        ok = torch.tensor([t["ok"] for t in batch], device="cuda")
        p = z.softmax(-1).gather(1, ok)
        v = p.sum(-1)
        h = 1 - (p / v[:, None]).square().sum(-1)
        objective = v + alpha * h
        opt.zero_grad(set_to_none=True)
        (-objective.mean()).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            print(
                "step",
                step,
                round(v.mean().item(), 4),
                round(h.mean().item(), 4),
                flush=True,
            )
    return net.eval()


def attach(base, seed):
    torch.manual_seed(seed)
    cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base, cfg)


def prepare(path, N):
    os.makedirs(path, exist_ok=True)
    test = [
        task(50000 + 10000 * d + i, f)
        for d, f in enumerate(["train", "transfer", "daily"])
        for i in range(N)
    ]
    json.dump(test, open(path + "/items.json", "w"), ensure_ascii=False)
    return test, [task(i) for i in range(2048)]
