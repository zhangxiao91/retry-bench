"""Generate the paired comparison in the README from the recomputed estimates."""

import csv
from pathlib import Path


def draw():
    with open("fixed_stats/retry_contrasts.csv") as f:
        results = {
            (r["domain"], r["key"]): r
            for r in csv.DictReader(f)
            if r["method"] == "reward-base"
        }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 396" role="img" aria-labelledby="title desc">',
        '<title id="title">Change in retry success after reward-only training</title>',
        '<desc id="desc">Paired change in percentage points, with 95% menu bootstrap intervals. After a route is blocked, explicit revision gains 11.26 points and removing the blocked option from the original distribution gains 19.99.</desc>',
        '<rect width="920" height="396" fill="#fafaf6" rx="14"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#173634">',
        '<text x="28" y="39" font-size="23" font-weight="bold">A valid first choice is no longer available.</text>',
        '<text x="28" y="66" font-size="15" fill="#48605e">Change in the chance of finding another valid option · percentage points · 95% paired bootstrap intervals</text>',
    ]
    x = lambda v: 395 + v * 9
    for tick in (-10, 0, 10, 20):
        c = "#8da5a1" if tick == 0 else "#dce3dd"
        svg.append(
            f'<line x1="{x(tick)}" y1="90" x2="{x(tick)}" y2="345" stroke="{c}"/>'
        )
        svg.append(
            f'<text x="{x(tick)}" y="369" font-size="14" text-anchor="middle">{tick:+d}</text>'.replace(
                "+0", "0"
            )
        )
    for x0, label in [(672, "Before"), (773, "After"), (883, "Change")]:
        svg.append(
            f'<text x="{x0}" y="102" font-size="14" text-anchor="end" fill="#48605e">{label}</text>'
        )
    for i, (dom, title) in enumerate(
        [("train", "Routes"), ("transfer", "Printing"), ("daily", "Classes")]
    ):
        y = 132 + i * 82
        if i:
            svg.append(f'<path d="M28 {y - 22}H891" stroke="#dce3dd"/>')
        svg.append(
            f'<text x="28" y="{y + 24}" font-weight="bold" font-size="16">{title}</text>'
        )
        for j, (key, label) in enumerate(
            [("redraw", "Redraw"), ("history_self", "Revise"), ("delete_self", "Mask")]
        ):
            v = results[dom, key]
            a, b, d, l, h = [
                100 * float(v[t]) for t in ("before", "after", "delta", "lo", "hi")
            ]
            k = y + j * 21
            col = "#087769" if d > 0 else "#af4724"
            svg.append(
                f'<text x="152" y="{k}" font-size="15">{label}</text><line x1="{x(l):.2f}" x2="{x(h):.2f}" y1="{k - 5}" y2="{k - 5}" stroke="{col}" stroke-width="2.5"/><circle cx="{x(d):.2f}" cy="{k - 5}" r="4.8" fill="{col}"/>'
            )
            for px, t in [(672, f"{a:.2f}%"), (773, f"{b:.2f}%"), (883, f"{d:+.2f}")]:
                svg.append(
                    f'<text x="{px}" y="{k}" font-size="15" text-anchor="end" fill="{col if px == 883 else "#173634"}">{t}</text>'
                )
    svg.append("</g></svg>")
    Path("retry.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    draw()
