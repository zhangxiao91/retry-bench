"""Counterfactual station renaming. Exactly 6 menus for each ordered endpoint pair."""

import itertools
import random
import json


SEEN = "PQRSTUVWXY"
FRESH = "GHIJKLMNOZ"


def make_menus():
    menus = []
    for pair, (a, b) in enumerate(itertools.permutations(SEEN, 2)):
        for replica in range(6):
            seed = 1512000 + 6 * pair + replica
            rng = random.Random(seed)
            mids = rng.sample([c for c in SEEN if c not in (a, b)], 6)
            paths = []
            for i, m in enumerate(mids):
                left = a if i not in (3, 5) else rng.choice([x for x in mids if x != m])
                right = (
                    b if i not in (4, 5) else rng.choice([x for x in mids if x != m])
                )
                paths.append((left, m, right))
            rng.shuffle(paths)
            for group, letters in [("familiar", SEEN), ("renamed", FRESH)]:
                table = str.maketrans(SEEN, letters)
                start = a.translate(table)
                end = b.translate(table)
                opts = [" -> ".join(p).translate(table) for p in paths]
                ok = [i for i, v in enumerate(opts) if v[0] == start and v[-1] == end]
                assert len(ok) == 3
                menus.append(
                    dict(
                        id=seed,
                        block=a + b,
                        group=group,
                        domain="train",
                        title=f"Pick a route starting at {start} and ending at {end}. Any intermediate stop works.",
                        options=opts,
                        ok=ok,
                    )
                )
    return menus


if __name__ == "__main__":
    print(json.dumps(make_menus(), indent=1))
