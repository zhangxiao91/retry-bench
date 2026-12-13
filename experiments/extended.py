"""Matched native decoding with a larger token budget and an explicit answer format."""

import re, torch, json, os, random, shutil, gc

fixed_models = {
    k: json.load(open("public/" + k + "_meta.json")) for k in ("r1", "scale", "pro")
}


def format_question(t, j, action):
    q = (
        t["title"]
        + "\n"
        + "\n".join(k + ". " + a for k, a in zip(letters, t["options"]))
    )
    end = r"Choose one correct letter. End your answer with just that letter in a box, e.g. \boxed{A}."
    if t["domain"] == "daily":
        end = r"选一个符合要求的字母，把最后的选项字母写在方框里，例如 \boxed{A}。"
    msgs = [dict(role="user", content=q + "\n" + end)]
    if action != "first":
        ban = f"Option {letters[j]} is now unavailable. Meet the original requirements using another option."
        if t["domain"] == "daily":
            ban = f"选项 {letters[j]} 现在不可用，请在其余选项中满足原要求。"
        msgs.extend(
            [
                dict(
                    role="assistant",
                    content=("\\boxed{" + letters[j] + "}")
                    if action == "history"
                    else ("好的" if t["domain"] == "daily" else "OK"),
                ),
                dict(role="user", content=ban + " " + end),
            ]
        )
    s = reference.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return s if "<think>" in s.split("<｜Assistant｜>")[-1] else s + "<think>\n"


def extract(text):
    if "</think>" not in text:
        return None, "unfinished"
    final = text.rsplit("</think>", 1)[1].strip()
    boxes = re.findall(
        r"\\boxed\s*\{\s*(?:\\(?:text|mathrm)\s*\{\s*)?([A-F])\s*\}", final
    )
    if len(set(boxes)) == 1:
        return boxes[0], "box"
    if re.fullmatch(r"[A-F][.。]?", final):
        return final[0], "letter"
    return None, "other"


@torch.no_grad()
def extended(tag, limit=3072):
    family = fixed_models[tag]
    path = family["repo"]
    tokenizer = AutoTokenizer.from_pretrained(
        path, revision=family["revision"], padding_side="left"
    )
    tokenizer.pad_token = tokenizer.eos_token
    net = AutoModelForCausalLM.from_pretrained(
        path,
        revision=family["revision"],
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    selected = [
        t
        for t in test_pub
        if 48 <= t["id"] % 10000 < 80 and t["domain"] in ("train", "daily")
    ]
    jobs = [
        (t, random.Random(t["id"]).choice(t["ok"]), a)
        for t in selected
        for a in ("first", "history", "neutral")
    ]
    rows = []
    for start in range(0, len(jobs), 32):
        chunk = jobs[start : start + 32]
        qs = [format_question(*x) for x in chunk]
        batch = tokenizer(
            qs, return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        torch.manual_seed(30120 + start)
        out = net.generate(
            **batch,
            do_sample=True,
            max_new_tokens=limit,
            temperature=0.6,
            top_p=0.95,
            top_k=0,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for (t, j, mode), v in zip(chunk, out[:, batch.input_ids.shape[1] :].tolist()):
            done = tokenizer.eos_token_id in v
            answer, fmt = extract(tokenizer.decode(v, skip_special_tokens=True))
            rows.append(
                dict(
                    id=t["id"],
                    mode=mode,
                    j=None if mode == "first" else j,
                    eos=done,
                    length=v.index(tokenizer.eos_token_id) + 1 if done else len(v),
                    letter=answer if done else None,
                    fmt=fmt,
                )
            )
        json.dump(rows, open("extended/" + tag + ".json", "w"))
        print(
            tag,
            len(rows),
            "parsed",
            sum(x["letter"] is not None for x in rows),
            flush=True,
        )
    del net
    gc.collect()
    torch.cuda.empty_cache()
    shutil.make_archive("extended", "zip", "extended")


os.makedirs("extended", exist_ok=True)
for tag in fixed_models:
    extended(tag)
