"""Render the GitHub chart and table from saved, anonymized timing records."""
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks"
CHART = ROOT / "docs/assets/throughput.svg"
START, END = "<!-- rates:start -->", "<!-- rates:end -->"
CHAT = ("dialogue", "casual", "explanation")
ROWS = {
    "prime": "Coding · 149 of 336 cached",
    "prime_cached": "Coding · 335 of 336 cached",
    "chat": "Chat · three tasks pooled",
    "dialogue": "Dialogue",
    "casual": "Casual advice",
    "explanation": "Explanation",
    "reasoning": "Reasoning and code",
    "sample": "Seeded postcard · temperature 0.7, approximate",
    "ring": "Ring buffer lookup",
    "rewind": "Cache rewind",
    "tail": "13-token answer",
    "vision": "Image answer · decode only",
    "prefill": "54K prompt processing",
    "long": "54K answer",
    "long_cached": "54K cached answer",
}
PLOT = {
    "prime": "Coding · 149",
    "prime_cached": "Coding · 335",
    "dialogue": "Dialogue",
    "casual": "Casual advice",
    "explanation": "Explanation",
    "reasoning": "Reasoning",
    "long_cached": "54K cached",
}


def eligible(result):
    n, m = result[-2:]
    return n == m and n >= 2


def require(ok, note):
    if not ok:
        raise ValueError(note)


def load():
    info = json.loads((DATA / "current.json").read_text())
    tag = info["tag"]
    require(re.fullmatch("[a-z0-9-]{1,20}", tag) and tag != "original", "Bad tag")
    require(re.fullmatch("[A-Za-z0-9.-]{1,10}", info["label"]), "Bad display label")
    require(re.fullmatch("[0-9a-f]{40}", info["source"]), "Use the full source commit")
    require(re.fullmatch(r"\d{4}-\d{2}-\d{2}", info["date"]), "Use ISO date")
    groups = {key: {"original": [], tag: []} for key in ROWS if key not in ("chat", "prefill")}
    with (DATA / (tag + ".csv")).open(newline="") as inp:
        for row in csv.DictReader(inp):
            group = groups[row["case"]]
            data = [int(row[k]) for k in ("cached", "read", "generated")]
            data.extend(float(row[k]) for k in ("decode_ms", "prompt_ms"))
            require(data[0] >= 0 and all(math.isfinite(v) and v > 0 for v in data[1:]), "Invalid timing or count")
            group[row["build"]].append(data)
    for key, group in groups.items():
        require(all(group.values()), "Missing side of " + key)
        both = group["original"] + group[tag]
        require(len({v[0]+v[1] for v in both}) == 1, "Different context sizes for " + key)
        require(key == "sample" or len({v[0] for v in both}) == 1, "Check cache hits for " + key)
    results = {}
    for key in ROWS:
        stats = []
        for build in ("original", tag):
            if key == "chat":
                rows = [r for case in CHAT for r in groups[case][build]]
                require(len({len(groups[c][build]) for c in CHAT}) == 1, "Unequal chat mix")
                rate = 1000 * sum(v[2] for v in rows) / sum(v[3] for v in rows)
            else:
                rows = groups["long" if key == "prefill" else key][build]
                a, b = (1, 4) if key == "prefill" else (2, 3)
                rate = statistics.mean(1000 * v[a] / v[b] for v in rows)
            stats.append((rate, len(rows)))
        (old, n), (new, m) = stats
        results[key] = old, new, 100*(new/old-1), n, m
    return info, results


def chart(info, results):
    label = info["label"]
    require(all(eligible(results[k]) for k in PLOT), "Select repeated, equal-count workloads for the chart")
    ceiling = 40 * math.ceil(max(max(results[k][:2]) for k in PLOT) / 40)
    w = 602 / ceiling
    names = ", ".join(f"{name} {results[k][2]:+.1f}%" for k, name in PLOT.items())
    a = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="660" viewBox="0 0 1120 660" role="img" aria-labelledby="title desc">',
         '<title id="title">Muse Triad generation speed on PCIe P100s</title>',
         f'<desc id="desc">Changes in tokens per second. {names}. Detailed results below.</desc>',
         '<rect width="1120" height="660" rx="18" fill="#0c192b"/>',
         '<g font-family="DejaVu Sans, sans-serif" fill="#edf5ff">',
         '<text x="36" y="48" font-size="26" font-weight="bold">Generation speed</text>',
         '<text x="38" y="78" font-size="18" fill="#b5cadb">Tokens per second · higher is faster</text>',
         '<rect x="555" y="37" width="16" height="16" rx="3" fill="#94abc4"/>',
         '<text x="582" y="52" font-size="19">Original · 2 GPUs</text>',
         '<rect x="814" y="37" width="16" height="16" rx="3" fill="#64e3bf"/>',
         f'<text x="841" y="52" font-size="19">Muse Triad {label} · 3 GPUs</text>']
    for tick in range(0, 5):
        x = 236 + 602*tick/4
        a.append(f'<path d="M{x} 111V589" stroke="#293e54"/>')
        a.append(f'<text x="{x}" y="101" font-size="16" text-anchor="middle" fill="#b5cadb">{ceiling*tick/4:g}</text>')
    for i, (k, name) in enumerate(PLOT.items()):
        old, new, gain, *_ = results[k]
        y = 143 + 69*i
        color = "#79ebce" if gain >= 0 else "#ffc180"
        a.append(f'<text x="36" y="{y+7}" font-size="21" font-weight="bold">{name}</text>')
        for amount, dy, fill in ((old, -19, "#94abc4"), (new, 4, "#64e3bf")):
            width = amount*w
            a.append(f'<rect x="236" y="{y+dy}" width="{width:.2f}" height="15" rx="3" fill="{fill}"/>')
            a.append(f'<text x="{247+width:.2f}" y="{y+dy+14}" font-size="18">{amount:.1f}</text>')
        a.append(f'<text x="1078" y="{y+8}" font-size="24" text-anchor="end" font-weight="bold" fill="{color}">{gain:+.1f}%</text>')
    a += ['<path d="M36 603H1084" stroke="#334960"/>',
          '<text x="36" y="637" font-size="17" fill="#bfd2e2">Coding labels show cached tokens out of 336. Both engines ran each workload equally often.</text>',
          '</g></svg>']
    svg = "\n".join(a) + "\n"
    ET.fromstring(svg)
    return svg


def table(info, results):
    label = info["label"]
    s = [START, "", f"**{label}** · {info['date']} · [engine source](https://github.com/calebhren/muse-triad/tree/{info['source']})", "",
         f"![Original Scream and Muse Triad {label} generation rates. The next table gives each measurement.](docs/assets/throughput.svg)", "",
         f"| Workload | {info['baseline']} | Muse Triad {label} | Change |", "|:---|---:|---:|---:|"]
    for k, title in ROWS.items():
        if not eligible(results[k]):
            continue
        old, new, gain, _, _ = results[k]
        change = f"{gain:+.2f}%".replace("-", "−")
        if k in ("prime", "chat", "prefill"):
            title, change = f"**{title}**", f"**{change}**"
        s.append(f"| {title} | {old:.2f} | {new:.2f} | {change} |")
    return "\n".join(s + ["", END])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on stale documentation")
    args = parser.parse_args()
    info, results = load()
    readme = ROOT / "README.md"
    src = readme.read_text(encoding="utf8")
    require(src.count(START) == src.count(END) == 1 and src.index(START) < src.index(END), "Check README markers")
    output = src.split(START)[0] + table(info, results) + src.split(END)[1]
    for path, content in ((CHART, chart(info, results)), (readme, output)):
        if args.check:
            require(path.read_text(encoding="utf8") == content, f"Stale file {path.name}")
        else:
            path.write_bytes(content.encode())
    print(info["tag"], len(results), "workloads checked,", sum(map(eligible, results.values())), "on the front page")


if __name__ == "__main__":
    main()
