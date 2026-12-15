"""Train on the other alphabet; reuse previously verified initial predictions."""


def rename_station(t):
    u = t.copy()
    tr = str.maketrans(SEEN, FRESH)
    # Translate station symbols only, leaving prose untouched.
    s = t["options"][t["ok"][0]]
    a, b = s[0].translate(tr), s[-1].translate(tr)
    u["title"] = (
        f"Pick a route starting at {a} and ending at {b}. Any intermediate stop works."
    )
    u["options"] = [v.translate(tr) for v in t["options"]]
    return u


def reverse_size(base, size, menus):
    outdir = Path("reverse_" + size)
    outdir.mkdir(exist_ok=True)
    original = Path("paired_" + size)
    env = json.loads((original / "env.json").read_text())
    env["training_alphabet"] = FRESH
    env["train_adapters"] = True
    (outdir / "env.json").write_text(json.dumps(env))
    for f in ["menus.json", "base.json"]:
        shutil.copyfile(original / f, outdir / f)
    inputs = evaluation_inputs(menus, tok)
    training = [rename_station(task(i)) for i in range(2048)]
    for seed in (101, 202, 303):
        tag = "reward" + str(seed)
        net = attach(base, seed)
        train(net, training, seed, 80, 0.0)
        folder = "adapters_reverse_" + size + "/" + tag
        net.save_pretrained(folder)
        base = net.unload()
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
    print("base unchanged after reversal", size, flush=True)
