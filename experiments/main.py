# Execute after environment.py and experiment.py
import shutil, platform

test, trainset = prepare("retrydata", 176)
test = [t for t in test if t["id"] % 10000 >= 16]
json.dump(test, open("retrydata/items.json", "w"), ensure_ascii=False)
json.dump(
    dict(
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        model=name,
        revision=model.config._commit_hash,
        gpu=torch.cuda.get_device_name(),
    ),
    open("retrydata/env.json", "w"),
)
starttime = time.monotonic()
evaluate(model, test, "base", "retrydata")
for seed in [101, 202, 303]:
    for method, al in [("reward", 0.0), ("varied", 0.10)]:
        tag = method + str(seed)
        net = attach(model, seed)
        train(net, trainset, seed, 80, al)
        evaluate(net, test, tag, "retrydata")
        net.save_pretrained("adapters/" + tag)
        model = net.unload()
        del net
        torch.cuda.empty_cache()
        shutil.make_archive("retrydata", "zip", "retrydata")
        print("elapsed", round(time.monotonic() - starttime), flush=True)
