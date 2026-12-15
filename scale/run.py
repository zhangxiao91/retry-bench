"""Evaluate matched routes. Run after environment.py, experiment.py and design.py."""

import shutil, time
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


def batch_menus(menus):
    for t in menus:
        yield message(t)
        for j in t["ok"]:
            yield message(t, j, "history")


def evaluation_inputs(menus, tokenizer):
    prompts = list(batch_menus(menus))
    qmax = max(map(len, tokenizer(prompts, add_special_tokens=False).input_ids))
    assert qmax <= 176, qmax
    inputs = tokenizer(
        prompts,
        add_special_tokens=False,
        padding="max_length",
        max_length=176,
        return_tensors="pt",
    )
    print("batch", len(prompts), "longest", qmax, flush=True)
    return inputs


@torch.inference_mode()
def score_model(net, inputs, tag, outdir, batch_size=48):
    start = time.monotonic()
    net.eval()
    records = []
    for offset in range(0, len(inputs.input_ids), batch_size):
        b = {k: v[offset : offset + batch_size].to("cuda") for k, v in inputs.items()}
        pos = (b["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        scores = (
            net(**b, position_ids=pos, logits_to_keep=1, use_cache=False)
            .logits[:, -1]
            .float()
        )
        z = scores.index_select(1, idx)
        mass = (z.logsumexp(-1) - scores.logsumexp(-1)).exp()
        records.extend(torch.cat([z, mass[:, None]], -1).cpu().tolist())
    (outdir / (tag + ".json")).write_text(
        json.dumps(records, separators=(",", ":"), allow_nan=False)
    )
    print(tag, len(records), round(time.monotonic() - start, 1), "s", flush=True)


def run_size(base, size, menus, train_adapters=False):
    outdir = Path("paired_" + size)
    outdir.mkdir(exist_ok=True)
    info = dict(
        model=base.config._name_or_path,
        revision=base.config._commit_hash,
        seed_base=1512000,
        letters=letters,
        precision="bfloat16",
        length=176,
        batch=48,
        torch=torch.__version__,
        transformers=transformers.__version__,
        peft=peft.__version__,
        gpu=torch.cuda.get_device_name(),
        train_adapters=train_adapters,
    )
    (outdir / "env.json").write_text(json.dumps(info))
    (outdir / "menus.json").write_text(json.dumps(menus, separators=(",", ":")))
    inputs = evaluation_inputs(menus, tok)
    score_model(base, inputs, "base", outdir)
    training = [task(i) for i in range(2048)]
    for seed in [101, 202, 303]:
        tag = "reward" + str(seed)
        if train_adapters:
            net = attach(base, seed)
            train(net, training, seed, 80, 0.0)
            # Reload the saved adapter just like the original experiment.
            folder = "adapters_" + size + "/" + tag
            net.save_pretrained(folder)
            base = net.unload()
        else:
            folder = "adapters/" + tag
        net = PeftModel.from_pretrained(base, folder)
        score_model(net, inputs, tag, outdir)
        base = net.unload()
        del net
        torch.cuda.empty_cache()
        shutil.make_archive(str(outdir), "zip", str(outdir))
    score_model(base, inputs, "unloaded", outdir)
    assert (outdir / "base.json").read_bytes() == (
        outdir / "unloaded.json"
    ).read_bytes()
    (outdir / "unloaded.json").unlink()
    print("base unchanged", size, flush=True)


def load_new(size, revision=None):
    global tok, idx
    path = "Qwen/Qwen2.5-" + size + "-Instruct"
    tok = AutoTokenizer.from_pretrained(path, revision=revision, padding_side="left")
    letters_ids = [tok.encode(a, add_special_tokens=False) for a in letters]
    assert all(len(a) == 1 for a in letters_ids)
    idx = torch.tensor([a[0] for a in letters_ids], device="cuda")
    return AutoModelForCausalLM.from_pretrained(
        path,
        revision=revision,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
