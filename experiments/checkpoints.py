"""Public paired checkpoints. Execute in session after experiment.py and ideas.py.
No hidden reasoning text is saved. Keep only final answer letters, length and finish type."""

import gc, random, os, shutil, re, sys, traceback

pairs = {
    "r1": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "scale": "agentica-org/DeepScaleR-1.5B-Preview",
    "pro": "nvidia/Nemotron-Research-Reasoning-Qwen-1.5B",
}
revisions = {
    "r1": "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562",
    "scale": "e3f524ce413a296b4d388e7560dd5c82c1c56725",
    "pro": "c62ac5e70bd578a9235aa9d8e11fff2f1f63d4a0",
}
outdir = "public"
os.makedirs(outdir, exist_ok=True)
reference = AutoTokenizer.from_pretrained(
    pairs["r1"], revision=revisions["r1"], padding_side="left"
)
reference.pad_token = reference.eos_token
test_pub = [
    t for t in json.load(open("retrydata/items.json")) if 16 <= t["id"] % 10000 < 96
]
json.dump(test_pub, open(outdir + "/items.json", "w"), ensure_ascii=False)


def native_prompt(t, j=None, mode="first", forced=False):
    zh = t["domain"] == "daily"
    ask = (
        t["title"]
        + "\n"
        + "\n".join(k + ". " + a for k, a in zip(letters, t["options"]))
    )
    end = "只回复一个选项字母。" if zh else "Reply with one option letter only."
    if j is not None:
        ban = (
            f"选项 {letters[j]} 现在不可用，请在其余选项中满足原要求。"
            if zh
            else f"Option {letters[j]} is now unavailable. Meet the original requirements using another option."
        )
    msgs = [dict(role="user", content=ask + "\n" + end)]
    if mode == "cold":
        msgs[0]["content"] = ask + "\n" + ban + " " + end
    if mode in ("history", "neutral"):
        msgs.extend(
            [
                dict(
                    role="assistant",
                    content=letters[j]
                    if mode == "history"
                    else ("好的" if zh else "OK"),
                ),
                dict(role="user", content=ban + " " + end),
            ]
        )
    s = reference.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if "<think>" not in s.split("<｜Assistant｜>")[-1]:
        s += "<think>\n"
    if forced:
        s += "\n</think>\n\n"
    return s


@torch.no_grad()
def forced(net, tag):
    rows = []
    tasks = list(panels(test_pub))
    for a in range(0, len(tasks), 48):
        batch = tasks[a : a + 48]
        q = [native_prompt(*x, forced=True) for x in batch]
        z, l = predict(net, q)
        for (t, j, m), v, b in zip(
            batch, z.tolist(), (z.logsumexp(-1) - l).exp().tolist()
        ):
            rows.append(dict(id=t["id"], mode=m, j=j, z=v, mass=b))
    json.dump(rows, open(outdir + "/" + tag + ".json", "w"))
    print(tag, "forced", len(rows), flush=True)


def final_letter(v):
    st = tok.decode(v, skip_special_tokens=True)
    if "</think>" not in st:
        return None, "no_end_think"
    final = st.rsplit("</think>", 1)[1].strip()
    unique = set(re.findall(r"(?<![A-Za-z])[A-F](?![A-Za-z])", final))
    if len(unique) == 1:
        return unique.pop(), "strict" if final in letters and len(
            final
        ) == 1 else "extracted"
    return None, "unparsed"


@torch.no_grad()
def natural(net, tag, limit=1024):
    selected = [t for t in test_pub if t["id"] % 10000 < 48]
    jobs = []
    for t in selected:
        j = random.Random(t["id"]).choice(t["ok"])
        jobs.extend(
            [(t, None, "first"), (t, j, "cold"), (t, j, "history"), (t, j, "neutral")]
        )
    rows = []
    for b in range(0, len(jobs), 32):
        batch = jobs[b : b + 32]
        data = tok(
            [native_prompt(*x) for x in batch],
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
        ).to("cuda")
        torch.manual_seed(135 + b)
        ys = net.generate(
            **data,
            max_new_tokens=limit,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=0,
            repetition_penalty=1.0,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for (t, j, m), v in zip(batch, ys[:, data.input_ids.shape[1] :].tolist()):
            letter, fmt = final_letter(v)
            stopped = tok.eos_token_id in v
            rows.append(
                dict(
                    id=t["id"],
                    mode=m,
                    j=j,
                    letter=letter,
                    format=fmt,
                    eos=stopped,
                    length=v.index(tok.eos_token_id) + 1 if stopped else len(v),
                )
            )
        json.dump(rows, open(outdir + "/" + tag + "_gen.json", "w"))
        print(
            tag,
            "generated",
            len(rows),
            "parsed",
            sum(bool(x["letter"]) for x in rows),
            flush=True,
        )


def release(net):
    net.cpu()
    gc.collect()
    torch.cuda.empty_cache()


def run_public():
    global tok, idx
    for tag, path in pairs.items():
        try:
            tok = AutoTokenizer.from_pretrained(
                path, revision=revisions[tag], padding_side="left"
            )
            tok.pad_token = tok.eos_token
            ids = [tok.encode(a, add_special_tokens=False) for a in letters]
            assert all(len(x) == 1 for x in ids)
            idx = torch.tensor([x[0] for x in ids], device="cuda")
            llm = AutoModelForCausalLM.from_pretrained(
                path,
                revision=revisions[tag],
                torch_dtype=torch.bfloat16,
                device_map={"": 0},
                attn_implementation="sdpa",
            ).eval()
            print("loaded", tag, llm.config._commit_hash, flush=True)
            json.dump(
                dict(
                    repo=path,
                    revision=llm.config._commit_hash,
                    example=native_prompt(test_pub[0], forced=True),
                    ids=ids,
                ),
                open(outdir + "/" + tag + "_meta.json", "w"),
                ensure_ascii=False,
            )
            forced(llm, tag)
            shutil.make_archive(outdir, "zip", outdir)
            natural(llm, tag)
            release(llm)
            del llm
        except Exception:
            traceback.print_exc()
            raise
        shutil.make_archive(outdir, "zip", outdir)


run_public()
