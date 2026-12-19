"""Rebuild the README's Flickr8k speed and recall diagram with Python 3."""

import json
from html import escape
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
INK = "#172b40"
MUTED = "#495e71"
GPU = "#295d9e"
DUAL = "#006c59"
GRID = "#dce4ec"


def scores(report, *keys):
    record = json.loads((RESULTS / f"{report}.json").read_text())
    row = record["results"]
    for key in keys:
        row = row[key]
    if "median_images_per_second" not in row:
        speed = record["images_per_second"][keys[0]]
    elif len(row["images_per_second"]) == 2:
        speed = row["images_per_second"][-1]
    else:
        speed = row["median_images_per_second"]
    recall = row["retrieval"]
    return speed, recall["t2i_r1"]["recall_pct"], recall["i2t_r1"]["recall_pct"]


def choices():
    dense = scores("pipeline_flickr8k", "dense")
    # Values are (report row, label, offloads to Core ML, x/y label offsets).
    rows = [
        (scores("flickr8k_m3_max", "280"), "Dense 280", False, 15, 6),
        (scores("adaptive_flickr8k", "140", "dense"), "Dense 140", False, 15, 6),
        (dense, "Dense 100", False, 0, -17),
        (
            scores("adaptive_flickr8k", "100", "adaptive_20_layer_2"),
            "20% reduction",
            False,
            -16,
            6,
        ),
        (scores("pipeline_flickr8k", "gpu"), "Bridge 576", False, -14, 6),
        (scores("pipeline_flickr8k", "overlap"), "Bridge 576", True, 17, -3),
        (
            scores("combined_flickr8k", "combined_544_magnitude"),
            "Combined 544",
            False,
            -16,
            -12,
        ),
        (
            scores("pipeline_sweep_flickr8k", "pipeline_544_5"),
            "Combined 544",
            True,
            0,
            29,
        ),
        (scores("pipeline_front_flickr8k", "overlap"), "Narrow 576", True, 0, 29),
        (
            scores("fast_metal_flickr8k", "100", "limit_544"),
            "Heuristic 544",
            False,
            -14,
            6,
        ),
    ]
    for (speed, text, image), label, dual, dx, dy in rows:
        change = min(text - dense[1], image - dense[2])
        yield speed, round(change, 2), label, dual, dx, dy


def x(speed):
    return round(76 + (speed - 5) * 12.7, 2)


def y(change):
    return round(67 + (1 - change) * 134, 2)


def text(px, py, value, color=INK, size=18, anchor="start", bold=False):
    style = f'fill="{color}" font-size="{size}" text-anchor="{anchor}"'
    weight = 700 if bold else 400
    return (
        f'<text x="{px}" y="{py}" {style} font-weight="{weight}">{escape(value)}</text>'
    )


def marker(px, py, dual):
    if dual:
        return f'<path d="M{px} {py - 10}l10 10 -10 10 -10 -10Z" fill="{DUAL}" stroke="white" stroke-width="2"/>'
    return f'<circle cx="{px}" cy="{py}" r="7.5" fill="{GPU}" stroke="white" stroke-width="2"/>'


def axes():
    yield text(
        25, 34, "Worst Recall@1 change vs dense 100 (percentage points)", bold=True
    )
    yield marker(624, 28, False)
    yield text(640, 34, "GPU", size=17)
    yield marker(718, 28, True)
    yield text(735, 34, "GPU + Neural Engine", size=17)
    yield f'<rect x="{x(60)}" y="{y(1)}" width="{x(75) - x(60)}" height="{y(-1) - y(1)}" fill="#def5ea"/>'
    for speed in range(10, 80, 10):
        style = (
            'stroke="#21816d" stroke-dasharray="6 5"'
            if speed == 60
            else f'stroke="{GRID}"'
        )
        yield f'<path d="M{x(speed)} {y(1)}V{y(-2)}" {style}/>'
        yield text(x(speed), 498, str(speed), MUTED, 17, "middle")
    for step in range(2, -5, -1):
        diff = step / 2
        label = f"{diff:+.1f}".replace("-", "−") if diff else "0"
        style = (
            'stroke="#21816d" stroke-dasharray="6 5"'
            if diff == -1
            else f'stroke="{GRID if diff else "#9aabb9"}"'
        )
        yield f'<path d="M{x(5)} {y(diff)}H{x(75)}" {style}/>'
        yield text(60, y(diff) + 6, label, MUTED, 17, "end")
    yield text(x(67.5), 93, "Over 60 images/s", DUAL, 17, "middle", True)
    yield text(x(67.5), 116, "Loss under 1 point", DUAL, 17, "middle", True)
    yield text(x(40), 534, "Throughput (images/s)", anchor="middle", bold=True)


def svg():
    yield '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="558" viewBox="0 0 1000 558" role="img" aria-labelledby="title description">'
    yield '<title id="title">M3 Max speed versus retrieval quality on Flickr8k</title>'
    yield '<desc id="description">Each point shows the smaller of the two directional Recall@1 changes. The shaded area requires more than 60 images per second and less than one point lost in each direction.</desc>'
    yield '<rect width="100%" height="100%" fill="white"/>'
    yield '<g font-family="Arial, Helvetica, sans-serif">'
    yield from axes()
    for speed, change, label, dual, dx, dy in choices():
        px, py = x(speed), y(change)
        anchor = "end" if dx < 0 else "start" if dx > 0 else "middle"
        meets = speed > 60 and change > -1
        color = DUAL if dual else INK
        yield f"<g><title>{label}, {speed:g} images/s, {change:+.2f} points</title>"
        if meets:
            yield f'<circle cx="{px}" cy="{py}" r="13" fill="white" stroke="{DUAL}" stroke-width="2"/>'
        yield marker(px, py, dual)
        backdrop = "#def5ea" if meets else "white"
        yield f'<g stroke="{backdrop}" stroke-width="4" stroke-linejoin="round" paint-order="stroke fill">'
        yield text(px + dx, py + dy, label, color, 18, anchor, True)
        if meets:
            yield text(
                px + dx, py + dy + 23, f"{speed:.2f} images/s", color, 17, anchor
            )
        yield "</g></g>"
    yield "</g></svg>"


if __name__ == "__main__":
    (RESULTS / "speed_quality.svg").write_text("\n".join(svg()) + "\n")
