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


def _rotated_text_image(value: str, fill: str, size: int) -> Image.Image:
    font = _font(size)
    probe = Image.new("RGBA", (1, 1))
    bounds = ImageDraw.Draw(probe).textbbox((0, 0), value, font=font)
    width = max(1, bounds[2] - bounds[0])
    height = max(1, bounds[3] - bounds[1])
    label = Image.new("RGBA", (width + 4, height + 4), (0, 0, 0, 0))
    ImageDraw.Draw(label).text(
        (2 - bounds[0], 2 - bounds[1]), value, fill=fill, font=font
    )
    return label.rotate(35, expand=True)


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
    family = spec["chart_family"]
    if family == "scatter":
        try:
            x_values = [float(label) for label in labels]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("scatter labels must be numeric x values") from exc
        if not all(math.isfinite(value) for value in x_values):
            raise ValueError("scatter labels must be finite numeric x values")
        x_min, x_max = min(x_values), max(x_values)
        if x_min == x_max:
            xs = [left + (right - left) // 2] * count
        else:
            xs = [
                left + round((right - left) * (value - x_min) / (x_max - x_min))
                for value in x_values
            ]
    raw_hidden_indices = spec.get("hidden_indices", [])
    if not isinstance(raw_hidden_indices, list):
        raise ValueError("hidden_indices must be a list of valid chart positions")
    if any(type(index) is not int or index < 0 or index >= count for index in raw_hidden_indices):
        raise ValueError("hidden_indices must contain valid chart positions")
    hidden_indices = set(raw_hidden_indices)
    scatter_label_rows: list[list[tuple[float, float]]] = []
    scatter_row_heights: list[int] = []
    rotated_scatter_labels: list[tuple[int, Image.Image, int]] = []
    for index, (x, label) in enumerate(zip(xs, labels)):
        if index in hidden_indices:
            continue
        label_y = bottom + 15
        rotated_label = None
        if family == "scatter":
            if style["rotate"]:
                rotated_label = _rotated_text_image(label, style["fg"], label_size)
                label_width = rotated_label.width
            else:
                bounds = draw.textbbox((0, 0), label, font=_font(label_size))
                label_width = bounds[2] - bounds[0]
            interval = (x - label_width / 2 - 3, x + label_width / 2 + 3)
            row = next(
                (
                    row_index
                    for row_index, placed in enumerate(scatter_label_rows)
                    if all(
                        interval[1] <= other[0] or interval[0] >= other[1]
                        for other in placed
                    )
                ),
                None,
            )
            if row is None:
                row = len(scatter_label_rows)
                scatter_label_rows.append([])
                scatter_row_heights.append(0)
            scatter_label_rows[row].append(interval)
            scatter_row_heights[row] = max(
                scatter_row_heights[row],
                rotated_label.height if rotated_label is not None else label_size + 3,
            )
            if rotated_label is not None:
                rotated_scatter_labels.append((x, rotated_label, row))
            else:
                label_y += row * (label_size + 7)
        if style["rotate"]:
            if rotated_label is not None:
                continue
            else:
                label_image = Image.new("RGBA", (120, 32), (0, 0, 0, 0))
                ImageDraw.Draw(label_image).text((2, 2), label, fill=style["fg"], font=_font(label_size))
                label_image = label_image.rotate(35, expand=True)
                image.paste(label_image, (x - 10, bottom + 10), label_image)
        else:
            _text(draw, (x, label_y), label, style["fg"], label_size, "ma")

    row_offsets = []
    for row, height in enumerate(scatter_row_heights):
        row_offsets.append((row_offsets[-1] + scatter_row_heights[row - 1] + 4) if row else 0)
    for x, label_image, row in rotated_scatter_labels:
        image.paste(
            label_image,
            (x - label_image.width // 2, bottom + 10 + row_offsets[row]),
            label_image,
        )

    points = [(x, round(bottom - (bottom - top) * value / axis_max)) for x, value in zip(xs, plotted)]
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

