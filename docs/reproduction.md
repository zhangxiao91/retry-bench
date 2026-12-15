# Reproduction guide

## Offline analysis

Run in a checkout with Python 3.10+ and its standard library. No credentials, packages or model downloads are needed. On Windows, use `python` in place of `python3` when appropriate.

```sh
python3 -m unittest discover -s tests -v
python3 reproduce.py
```

The command copies the scored datasets into `build/`, checks the choices against the text, re-estimates all primary comparisons, runs a second independent implementation, and checks eleven compact tables in [results](../results). It regenerates `build/retry.svg` and `build/report.zh-CN.html`. The full per-item results stay in `build/fixed_stats/`. Existing files with those names under `build/` are overwritten. The original data and tracked tables stay unchanged.

| Question | Where to look |
|---|---|
| What changes after training? | [Paired estimates](../results/retry_contrasts.csv), filter by `reward-base` |
| Does grouping by question stem matter? | [Grouped bootstrap](../results/grouped.csv) |
| How stable are the three training seeds? | [Per-seed results](../results/seeds.csv) |
| Which errors replace a successful revision? | [Breakdown](../results/summary.csv) |
| Does a change of order matter? | [Equal-weight rotation results](../results/order_control.csv) |
| Does the fourth leg survive withdrawal? | [Four-leg results](../results/chain_diff.csv) |
| Did each public model finish and produce a scorable answer? | [Format outcomes](../results/format_check.csv) |

The report embeds the numeric arrays used by the controls. Its prose and highlighted tables describe this recorded study. When evaluating a new model, use the computed CSV files and revise the narrative before sharing a new report.

## Optional GPU experiment

The GPU code is separate. The original session used Python 3.13, PyTorch 2.14.1 with CUDA 13.0, Transformers 4.57.3, PEFT 0.18.0 and an NVIDIA L4. The environment record is in `data/retrydata.zip`. The launcher runs the stages in one process so the model, tokenizer and adapters can be reused. The code pins model revisions in `experiments/environment.py` and `experiments/checkpoints.py`.

Use a fresh Python environment with a compatible CUDA build of PyTorch. Model downloads and GPU compute are required. Use a new output directory for each command.

```sh
python3 -m pip install -r experiments/requirements.txt
python3 experiments/run.py --output runs/main
```

For the full set of protocols, run the following instead of the main-only command.

```sh
python3 experiments/run.py --full --output runs/full
```

Score the resulting primary archives from the repository root.

```sh
python3 analysis/retry_comparison.py runs/main runs/main/paired
```

Use `runs/full` in the scoring command if you used the full protocol. The studies originally ran as individual scripts in a shared Colab session. The joined launcher packages that sequence for convenience. GPU kernels, hardware and library versions can affect training and generation. The offline check validates the archived observations without retraining.

No checkpoint or adapter binaries are distributed here. Check the model cards before downloading or redistributing weights, especially [NVIDIA’s noncommercial terms](https://huggingface.co/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B).

## Paired station study

The offline check above also rebuilds the [station results](../results/paired_transfer.csv) from all four saved archives. To run just that analysis, use the first command below. The second also saves the per-menu metrics.

```sh
python3 scale/study.py
python3 scale/paired_metrics.py data/paired_*.zip data/reverse_*.zip --out build/items
```

The optional GPU replay uses the same software as the pilot and downloads both pinned Qwen2.5 revisions. To retrain all twelve adapters and score them, run the following from the repository root.

```sh
python3 scale/replay.py --output runs/stations
python3 scale/study.py --data runs/stations --out build/retrained
```

The recorded study reused three original 1.5B adapters for training alphabet A. To do the same, supply `--adapters` pointing to their parent directory. The other nine were trained in the new GPU session. The analysis always reads the pilot comparison from the distributed `data/control.zip`. The GPU stages ran in one live session. The combined replay launcher has not been rerun end to end.

## 中文快速说明

在仓库根目录运行前两条命令即可复算已保存的实验。只用 Python 标准库，输出写进 `build/`。打开其中的 `report.zh-CN.html` 可以逐题查看结果。需要按题核对时，看 `build/fixed_stats/retry_items.csv`，按题型和训练方式对比则看 `results/retry_contrasts.csv`。

只有重训和重新生成回答才需要 GPU。先准备匹配 CUDA 的环境，再运行上面的实验命令。简版只跑核心训练和排列对照，完整版还会运行公开模型、开放问题和连续路线。封装后的整套 GPU 入口尚未重新训练验证。
