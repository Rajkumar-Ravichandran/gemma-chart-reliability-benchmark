"""Deterministic, dependency-light chart rendering using Pillow."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

WIDTH = 960
HEIGHT = 640

STYLES: dict[str, dict[str, Any]] = {
    "dev_clean": {"bg": "#ffffff", "fg": "#17212b", "grid": "#d9e0e7", "palette": ["#277da1", "#f3722c"], "grid_on": True, "rotate": False, "compact": False},
    "dev_dark": {"bg": "#18212b", "fg": "#f1f5f9", "grid": "#495462", "palette": ["#4cc9f0", "#f8961e"], "grid_on": True, "rotate": False, "compact": False},
    "eval_reference": {"bg": "#fffef9", "fg": "#202020", "grid": "#c9c4b8", "palette": ["#355c7d", "#c06c84"], "grid_on": True, "rotate": False, "compact": False},
    "eval_mono": {"bg": "#ffffff", "fg": "#101010", "grid": "#dedede", "palette": ["#222222", "#888888"], "grid_on": False, "rotate": False, "compact": False},
    "eval_pastel": {"bg": "#fcf7ff", "fg": "#332b3a", "grid": "#e2d9e8", "palette": ["#8e7dbe", "#70a9a1"], "grid_on": True, "rotate": False, "compact": False},
    "eval_rotated": {"bg": "#ffffff", "fg": "#17212b", "grid": "#cbd5e1", "palette": ["#007f5f", "#bc4749"], "grid_on": True, "rotate": True, "compact": False},
    "eval_compact": {"bg": "#f7f9fc", "fg": "#1c2733", "grid": "#dce3eb", "palette": ["#4361ee", "#f72585"], "grid_on": True, "rotate": False, "compact": True},
    "eval_scaled": {"bg": "#fffaf2", "fg": "#2b2118", "grid": "#e6d7c7", "palette": ["#9c6644", "#6c757d"], "grid_on": True, "rotate": False, "compact": False},
}


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, fill: str, size: int = 18, anchor: str = "la") -> None:
    draw.text(xy, value, fill=fill, font=_font(size), anchor=anchor)


def render_chart(spec: dict[str, Any], destination: str | Path) -> None:
    """Render one chart from a serializable spec, with no hidden randomness."""
    style = STYLES[spec["style_family"]]
    image = Image.new("RGB", (WIDTH, HEIGHT), style["bg"])
    draw = ImageDraw.Draw(image)
    small = style["compact"]
    title_size = 24 if not small else 19
    label_size = 17 if not small else 14
    left, top, right, bottom = (135, 118, 900, 510) if not small else (145, 125, 895, 500)
    values = [float(value) for value in spec["values"]]
    labels = [str(value) for value in spec["labels"]]
    scale = float(spec.get("scale_factor", 1.0))
    plotted = [value * scale for value in values]
    max_value = max(plotted)
    axis_max = float(spec.get("axis_max", max(1, math.ceil(max_value / 5)) * 5))
    if not math.isfinite(axis_max) or axis_max <= 0 or max_value > axis_max:
        raise ValueError("axis_max must be finite, positive, and include every plotted value")
    title = {"bar": "Value by category", "line": "Values over periods", "scatter": "Relationship across observations"}[spec["chart_family"]]
    _text(draw, (WIDTH // 2, 46), title, style["fg"], title_size, "mm")
    unit_label = "Value (units ×2)" if scale != 1 else "Value (units)"
    x_label = {"bar": "Category", "line": "Period", "scatter": "X value"}[spec["chart_family"]]
    _text(draw, (WIDTH // 2, 584), x_label, style["fg"], label_size, "mm")
    y_label = Image.new("RGBA", (250, 34), (0, 0, 0, 0))
    ImageDraw.Draw(y_label).text((125, 17), unit_label, fill=style["fg"], font=_font(label_size), anchor="mm")
    y_label = y_label.rotate(90, expand=True)
    image.paste(y_label, (18, (HEIGHT - y_label.height) // 2), y_label)

    for tick in range(6):
        y_value = axis_max * tick / 5
        y = round(bottom - (bottom - top) * tick / 5)
        if style["grid_on"]:
            draw.line((left, y, right, y), fill=style["grid"], width=1)
        shown = f"{y_value:g}"
        _text(draw, (left - 16, y), shown, style["fg"], label_size, "rm")
    draw.line((left, top, left, bottom), fill=style["fg"], width=2)
    draw.line((left, bottom, right, bottom), fill=style["fg"], width=2)

    count = len(labels)
    xs = [left + round((right - left) * (index + 0.5) / count) for index in range(count)]
    raw_hidden_indices = spec.get("hidden_indices", [])
    if not isinstance(raw_hidden_indices, list):
        raise ValueError("hidden_indices must be a list of valid chart positions")
    if any(type(index) is not int or index < 0 or index >= count for index in raw_hidden_indices):
        raise ValueError("hidden_indices must contain valid chart positions")
    hidden_indices = set(raw_hidden_indices)
    for index, (x, label) in enumerate(zip(xs, labels)):
        if index in hidden_indices:
            continue
        if style["rotate"]:
            label_image = Image.new("RGBA", (120, 32), (0, 0, 0, 0))
            ImageDraw.Draw(label_image).text((2, 2), label, fill=style["fg"], font=_font(label_size))
            label_image = label_image.rotate(35, expand=True)
            image.paste(label_image, (x - 10, bottom + 10), label_image)
        else:
            _text(draw, (x, bottom + 15), label, style["fg"], label_size, "ma")

    points = [(x, round(bottom - (bottom - top) * value / axis_max)) for x, value in zip(xs, plotted)]
    family = spec["chart_family"]
    if family == "bar":
        bar_width = max(24, int((right - left) / count * 0.58))
        color = style["palette"][0]
        for index, (x, y) in enumerate(points):
            if index in hidden_indices:
                continue
            draw.rectangle((x - bar_width // 2, y, x + bar_width // 2, bottom - 1), fill=color)
    elif family == "line":
        visible = [(x, y) for index, (x, y) in enumerate(points) if index not in hidden_indices]
        if len(visible) > 1:
            draw.line(visible, fill=style["palette"][0], width=5, joint="curve")
        for index, (x, y) in enumerate(points):
            if index not in hidden_indices:
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=style["palette"][1], outline=style["fg"], width=1)
    else:
        for index, (x, y) in enumerate(points):
            if index in hidden_indices:
                continue
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=style["palette"][0], outline=style["fg"], width=2)

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=False)

