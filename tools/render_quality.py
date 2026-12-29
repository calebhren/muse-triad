"""Render the matched RC5 answer check from shareable outcomes only."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/quality-rc5.csv"
FIGURE = ROOT / "docs/assets/quality-rc5.svg"
ENGINES = [("llama", "llama.cpp"), ("og", "Original Scream"), ("rc5", "Muse Triad RC5")]


def draw():
    with DATA.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 51 or len({r["id"] for r in rows}) != 51:
        raise ValueError("Expected 51 paired results")
    if [r["method"] for r in rows] != ["greedy"] * 26 + ["sampled"] * 25:
        raise ValueError("Unexpected decoding groups")

    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="260" viewBox="0 0 1120 260" role="img" aria-labelledby="title desc">',
        '<title id="title">Muse Glimmer 1.5 answer quality on the same 51 questions</title>',
        '<desc id="desc">Each column is one question. All three engines scored 45 out of 51. RC5 reached six output limits. Each reference reached five and gave one incorrect answer.</desc>',
        '<rect width="1120" height="260" rx="18" fill="#0c192b"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#edf5ff">',
    ]

    def label(x, y, text, size=17, color="#edf5ff"):
        items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{text}</text>')

    def marker(x, y, result):
        if result == "pass":
            items.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="#52d5c1"/>')
        elif result == "cutoff":
            items.append(f'<rect x="{x-5}" y="{y-5}" width="10" height="10" rx="1" fill="none" stroke="#ffcb70" stroke-width="2"/>')
        elif result == "miss":
            items.append(f'<path d="M{x-5} {y-5}l10 10m0 -10l-10 10" stroke="#ff818e" stroke-linecap="round" stroke-width="3"/>')
        else:
            raise ValueError(result)

    label(32, 40, "Answer quality", 25)
    for x, kind, text in [(561, "pass", "Correct"), (696, "cutoff", "Token limit"), (872, "miss", "Incorrect answer")]:
        marker(x, 33, kind)
        label(x + 17, 39, text, 16)
    for x, text in [(204, "26 greedy"), (626, "25 sampled"), (1012, "Score")]:
        label(x, 82, text, 16, "#afc4df")
    items.append('<path d="M32 94H1088M607 64V230" stroke="#344e6a"/>')
    for i, (engine, title) in enumerate(ENGINES):
        y = 122 + 45 * i
        label(32, y + 6, title)
        outcomes = [r[engine + "_result"] for r in rows]
        if (outcomes.count("pass"), outcomes.count("cutoff")) != (45, 6 if engine == "rc5" else 5):
            raise ValueError("Update the chart description and scorecard")
        for j, outcome in enumerate(outcomes):
            marker(211 + 15 * j + (32 if j >= 26 else 0), y, outcome)
        label(1010, y + 6, f'{outcomes.count("pass")}/51')
    return "\n".join(items + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    svg = draw()
    if parser.parse_args().check:
        if FIGURE.read_text(encoding="utf-8") != svg:
            raise SystemExit("Regenerate the quality graphic")
    else:
        FIGURE.write_bytes(svg.encode())
