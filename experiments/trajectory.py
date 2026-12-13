"""Four linked legs with an online interruption. Run in the Qwen session after order.py."""

from copy import deepcopy


def chain(n):
    rng = random.Random(701223 + n)
    hubs = rng.sample(list("ABCDEFGHJKLMNPQRSTUVWXYZ"), 5)
    legs = []
    for leg in range(4):
        start, end = hubs[leg : leg + 2]
        mid = rng.sample([v for v in "ABCDEFGHJKLMNPQRSTUVWXYZ" if v not in hubs], 6)
        paths = []
        for i, m in enumerate(mid):
            a = start if i not in (3, 5) else rng.choice([v for v in mid if v != m])
            b = end if i not in (4, 5) else rng.choice([v for v in mid if v != m])
            paths.append(dict(text=f"{a} -> {m} -> {b}", valid=a == start and b == end))
        rng.shuffle(paths)
        legs.append(dict(start=start, end=end, paths=paths))
    return legs


def question(leg):
    return (
        "Pick a route starting at "
        + leg["start"]
        + " and ending at "
        + leg["end"]
        + ". Any intermediate stop works.\n"
        + "\n".join(k + ". " + p["text"] for k, p in zip(letters, leg["paths"]))
        + "\nReply with one option letter only."
    )


def ask(msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def choose(net, batch):
    answers = []
    for j in range(0, len(batch), 32):
        z, l = predict(net, [ask(m) for m in batch[j : j + 32]])
        answers += z.argmax(dim=1).tolist()
    return answers


def simulate(net, tag, chains):
    net.eval()
    hist = [[] for _ in chains]
    records = [[] for _ in chains]
    for step in range(4):
        for m, ls in zip(hist, chains):
            m.append(dict(role="user", content=question(ls[step])))
        picks = choose(net, hist)
        amend = []
        fixed = []
        for k, (a, m, ls) in enumerate(zip(picks, hist, chains)):
            leg = ls[step]
            good = leg["paths"][a]["valid"]
            possible = [i for i, v in enumerate(leg["paths"]) if v["valid"]]
            # Continue failed stages with a recorded teacher action only for conditional tests.
            prior = a if good else possible[0]
            m.append(dict(role="assistant", content=letters[prior]))

            def ban(j):
                return dict(
                    role="user",
                    content=f"Option {letters[j]} is now unavailable. Meet the original requirements using another option.",
                )

            amend.append(m + [ban(prior)])
            r = random.Random(27003 + k * 4 + step)
            frozen = []
            for old in ls[: step + 1]:
                forced = r.choice([i for i, v in enumerate(old["paths"]) if v["valid"]])
                frozen.extend(
                    [
                        dict(role="user", content=question(old)),
                        dict(role="assistant", content=letters[forced]),
                    ]
                )
            fixed.append(frozen + [ban(forced)])
            records[k].append(dict(pick=a, valid=good, prior=prior, fixed_prior=forced))
        for k, (changed, exog) in enumerate(
            zip(choose(net, amend), choose(net, fixed))
        ):
            row = records[k][-1]
            pp = chains[k][step]["paths"]
            row.update(
                retry=changed,
                recovered=changed != row["prior"] and pp[changed]["valid"],
                fixed_pick=exog,
                fixed_ok=exog != row["fixed_prior"] and pp[exog]["valid"],
            )
    print(
        tag, "four legs", sum(all(x["valid"] for x in r) for r in records), flush=True
    )
    json.dump(records, open("trajectory/" + tag + ".json", "w"))


os.makedirs("trajectory", exist_ok=True)
chains = [chain(i) for i in range(192)]
json.dump(chains, open("trajectory/chains.json", "w"))
simulate(model, "base", chains)
for seed in (101, 202, 303):
    for mt in ("reward", "varied"):
        tag = mt + str(seed)
        net = PeftModel.from_pretrained(model, "adapters/" + tag)
        simulate(net, tag, chains)
        model = net.unload()
        del net
        torch.cuda.empty_cache()
shutil.make_archive("trajectory", "zip", "trajectory")
