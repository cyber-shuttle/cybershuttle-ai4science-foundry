#!/usr/bin/env python3
"""Compare tight-crop and padded-crop per-class Top-1 on the seed-0 subset.

Reads the two committed metrics files and writes per_class_delta.json plus
pad_vs_tight.png (classes whose absolute change is at least 0.25).
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence" / "padded-context"
TIGHT = EVIDENCE / "tight_subset500_6197584.json"
PADDED = EVIDENCE / "metrics.json"
DELTA_JSON = EVIDENCE / "per_class_delta.json"
FIGURE = EVIDENCE / "pad_vs_tight.png"
MIN_ABS = 0.25


def load_pair():
    tight = json.loads(TIGHT.read_text())
    padded = json.loads(PADDED.read_text())
    tc = tight["per_class_accuracy"]
    pc = padded["per_class_accuracy"]
    if set(tc) != set(pc):
        raise SystemExit("class sets differ")
    rows = []
    for name in sorted(tc):
        rows.append(
            {
                "class": name,
                "tight": tc[name],
                "padded": pc[name],
                "delta": pc[name] - tc[name],
            }
        )
    summary = {
        "tight_job": 6197584,
        "padded_job": 7245811,
        "n": padded["n_images"],
        "seed": padded["seed"],
        "tight_top1": tight["top1_accuracy"],
        "padded_top1": padded["top1_accuracy"],
        "tight_top5": tight["top5_accuracy"],
        "padded_top5": padded["top5_accuracy"],
        "n_up": sum(1 for r in rows if r["delta"] > 1e-9),
        "n_down": sum(1 for r in rows if r["delta"] < -1e-9),
        "n_unchanged": sum(1 for r in rows if abs(r["delta"]) <= 1e-9),
        "classes": rows,
    }
    # The ICE subset already fixed these counts. Fail loud if a file is swapped.
    assert summary["n"] == 500
    assert summary["tight_top1"] == 61.0
    assert summary["padded_top1"] == 65.2
    assert summary["n_up"] == 25 and summary["n_down"] == 22 and summary["n_unchanged"] == 15
    return summary


def draw(summary) -> None:
    rows = [r for r in summary["classes"] if abs(r["delta"]) + 1e-9 >= MIN_ABS]
    rows.sort(key=lambda r: r["delta"])
    font = ImageFont.load_default()
    row_h = 22
    left = 210
    width = 860
    top = 36
    height = top + row_h * len(rows) + 28
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((12, 10), "Pad minus tight Top-1, seed-0 subset (n=500). Bars shown when |change| >= 0.25.", fill="black", font=font)
    zero = left + 280
    scale = 360  # pixels for a delta of 1.0
    draw.line([(zero, top - 6), (zero, top + row_h * len(rows))], fill="#888888")
    for i, row in enumerate(rows):
        y = top + i * row_h
        delta = row["delta"]
        x1 = zero + int(delta * scale)
        color = "#1f6feb" if delta > 0 else "#b42318"
        draw.rectangle([min(zero, x1), y + 4, max(zero, x1), y + 16], fill=color)
        label = row["class"].replace("_", " ")
        draw.text((8, y + 4), label, fill="black", font=font)
        draw.text((left + 560, y + 4), f"{delta:+.3f}", fill="black", font=font)
    img.save(FIGURE)


def main() -> None:
    summary = load_pair()
    DELTA_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    draw(summary)
    print(
        f"top1 {summary['tight_top1']} -> {summary['padded_top1']}  "
        f"up {summary['n_up']} down {summary['n_down']} unchanged {summary['n_unchanged']}"
    )
    print("wrote", DELTA_JSON)
    print("wrote", FIGURE)


if __name__ == "__main__":
    main()
