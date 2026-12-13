"""Re-score original questions, blocking trials and order rotations with common position IDs and padding."""

import json, time, torch, shutil, os
from peft import PeftModel
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct", revision=QWEN_REVISION, padding_side="left"
)
idx = torch.tensor(
    [tok.encode(a, add_special_tokens=False)[0] for a in letters], device="cuda"
)
origin = json.load(open("retrydata/items.json"))
selected_all = list(panels(origin))
orders_all = [(t, k, False) for t in origin for k in range(6)]
q1 = [message(*x) for x in selected_all]
q2 = [rotation(*x) for x in orders_all]
assert q1[::10] == q2[::6]
qmax = max(map(len, tok(q1 + q2, add_special_tokens=False).input_ids))
L = ((qmax + 7) // 8) * 8
print("longest", qmax, "fixed", L, flush=True)


def fixed_scores(net, qs):
    inputs = tok(
        qs,
        padding="max_length",
        max_length=L,
        return_tensors="pt",
        add_special_tokens=False,
    ).to("cuda")
    pos = (inputs.attention_mask.cumsum(-1) - 1).clamp(min=0)
    output = (
        net(**inputs, position_ids=pos, logits_to_keep=1, use_cache=False)
        .logits[:, -1]
        .float()
    )
    return output.index_select(1, idx), torch.logsumexp(output, -1)


@torch.no_grad()
def rescore(net, tag):
    net.eval()
    rows = []
    for k in range(0, len(q1 + q2), 48):
        z, l = fixed_scores(net, (q1 + q2)[k : k + 48])
        rows.extend(
            dict(z=v, mass=b)
            for v, b in zip(z.tolist(), (z.logsumexp(-1) - l).exp().tolist())
        )
    rec = [
        dict(id=t["id"], mode=m, j=j, **r) for (t, j, m), r in zip(selected_all, rows)
    ]
    alt = [
        dict(id=t["id"], k=k, tr=tr, **r)
        for (t, k, tr), r in zip(orders_all, rows[len(q1) :])
    ]
    dev = max(
        max(abs(x - y) for x, y in zip(a["z"], b["z"]))
        for a, b in zip(rec[::10], alt[::6])
    )
    print(tag, "max raw difference", dev, "total", len(rows), flush=True)
    json.dump(rec, open("control/" + tag + ".json", "w"))
    json.dump(alt, open("controlled_orders/" + tag + ".json", "w"))


for d in ["control", "controlled_orders"]:
    os.makedirs(d, exist_ok=True)
json.dump(origin, open("control/items.json", "w"), ensure_ascii=False)
json.dump(dict(qmax=qmax, L=L), open("control/layout.json", "w"))
model.to("cuda")
rescore(model, "base")
for seed in (101, 202, 303):
    for mt in ("reward", "varied"):
        tag = mt + str(seed)
        net = PeftModel.from_pretrained(model, "adapters/" + tag)
        rescore(net, tag)
        model = net.unload()
        del net
        torch.cuda.empty_cache()
for d in ["control", "controlled_orders"]:
    shutil.make_archive(d, "zip", d)
