"""Independent editorial chart layout for renderer-transfer experiments.

This renderer deliberately has its own layout and drawing path. It shares only
the chart specification contract and Pillow primitives with the primary renderer.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

WIDTH = 960
HEIGHT = 640
RENDERER_ID = "editorial-panel-pillow-v1"


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    value: str,
    color: str,
    size: int,
    anchor: str = "la",
) -> None:
    draw.text(xy, value, fill=color, font=_font(size), anchor=anchor)


def render_transfer_chart(spec: dict[str, Any], destination: str | Path) -> None:
    """Render a chart with a separate editorial-panel composition."""
    family = spec.get("chart_family")
    if family not in {"bar", "line", "scatter"}:
        raise ValueError("chart_family must be bar, line, or scatter")
    labels = spec.get("labels")
    raw_values = spec.get("values")
    if (
        not isinstance(labels, list)
        or not isinstance(raw_values, list)
        or len(labels) != len(raw_values)
        or not 2 <= len(labels) <= 12
        or any(not isinstance(value, str) or not value for value in labels)
    ):
        raise ValueError(
            "labels and values must be equal-length lists with 2 to 12 labels"
        )
    try:
        values = [float(value) for value in raw_values]
        scale_factor = float(spec.get("scale_factor", 1.0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("values and scale_factor must be finite numbers") from exc
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("values must be finite and non-negative")
    if not math.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("scale_factor must be finite and positive")
    plotted = [value * scale_factor for value in values]
    if not all(math.isfinite(value) for value in plotted):
        raise ValueError("scaled values must be finite")
    maximum = max(plotted)
    axis_max = float(spec.get("axis_max", max(10, math.ceil(maximum / 10) * 10)))
    if not math.isfinite(axis_max) or axis_max <= 0 or maximum > axis_max:
        raise ValueError(
            "axis_max must be finite, positive, and include every plotted value"
        )

    hidden = spec.get("hidden_indices", [])
    if not isinstance(hidden, list) or any(
        type(index) is not int or index < 0 or index >= len(labels) for index in hidden
    ):
        raise ValueError("hidden_indices must contain valid chart positions")
    hidden_indices = set(hidden)

    # The high title band, side labels, and inset plotting panel differ from the
    # primary renderer's centered title and full-width plot.
    image = Image.new("RGB", (WIDTH, HEIGHT), "#f2f0e9")
    draw = ImageDraw.Draw(image)
    ink, muted, accent, secondary = "#18324b", "#536779", "#e36b42", "#2c8c83"
    draw.rectangle((0, 0, WIDTH, 88), fill=ink)
    titles = {
        "bar": "VALUE BY CATEGORY",
        "line": "VALUES OVER PERIODS",
        "scatter": "RELATIONSHIP ACROSS OBSERVATIONS",
    }
    _label(draw, (42, 29), titles[family], "#ffffff", 25)
    _label(draw, (43, 61), "Values across six positions", "#c8d5df", 14)

    panel = (105, 122, 915, 562)
    draw.rounded_rectangle(panel, radius=14, fill="#ffffff", outline="#d5d0c5", width=2)
    left, top, right, bottom = 184, 178, 860, 465
    _label(draw, (left, 145), "Value (units)", muted, 15)

    for tick in range(6):
        value = axis_max * (5 - tick) / 5
        y = top + round((bottom - top) * tick / 5)
        draw.line((left, y, right, y), fill="#e5e8e8", width=2 if tick == 5 else 1)
        _label(draw, (left - 14, y), f"{value:g}", muted, 14, "rm")

    count = len(labels)
    xs = [
        left + round((right - left) * (index + 0.5) / count) for index in range(count)
    ]
    if family == "scatter":
        try:
            x_values = [float(label) for label in labels]
        except ValueError as exc:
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
    ys = [round(bottom - (bottom - top) * value / axis_max) for value in plotted]
    if family == "bar":
        bar_width = max(18, min(54, int((right - left) / count * 0.48)))
        for index, (x, y) in enumerate(zip(xs, ys)):
            if index in hidden_indices:
                continue
            draw.rounded_rectangle(
                (x - bar_width // 2, y, x + bar_width // 2, bottom),
                radius=5,
                fill="#8aa9b5",
            )
    elif family == "line":
        for index in range(count - 1):
            if index not in hidden_indices and index + 1 not in hidden_indices:
                draw.line(
                    (xs[index], ys[index], xs[index + 1], ys[index + 1]),
                    fill=secondary,
                    width=4,
                )
        for index, (x, y) in enumerate(zip(xs, ys)):
            if index not in hidden_indices:
                draw.ellipse(
                    (x - 8, y - 8, x + 8, y + 8),
                    fill=accent,
                    outline="#ffffff",
                    width=2,
                )
    else:
        for index, (x, y) in enumerate(zip(xs, ys)):
            if index not in hidden_indices:
                draw.ellipse(
                    (x - 9, y - 9, x + 9, y + 9), fill=accent, outline=ink, width=2
                )

    for index, (x, text) in enumerate(zip(xs, labels)):
        if index in hidden_indices:
            continue
        _label(draw, (x, bottom + 18), text, ink, 13, "ma")
    draw.line((left, bottom, right, bottom), fill=ink, width=2)
    x_labels = {"bar": "Category", "line": "Period", "scatter": "X value"}
    _label(draw, (left, 510), x_labels[family], muted, 12)
    draw.line((left + 70, 515, right, 515), fill="#d5d0c5", width=1)

    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination_path, format="PNG", optimize=False)
