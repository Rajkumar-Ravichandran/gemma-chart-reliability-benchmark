import pytest
from PIL import Image, ImageColor

from chartscope.render import HEIGHT, STYLES, render_chart


def test_bar_chart_uses_one_color_for_its_single_series(tmp_path) -> None:
    spec = {
        "chart_family": "bar",
        "labels": ["A", "B", "C"],
        "values": [7, 4, 6],
    }

    for style_name, style in STYLES.items():
        spec["style_family"] = style_name
        path = tmp_path / f"{style_name}.png"
        render_chart(spec, path)

        left, right, bottom = (145, 895, 500) if style["compact"] else (135, 900, 510)
        expected_color = ImageColor.getrgb(style["palette"][0])
        with Image.open(path) as image:
            assert image.size == (960, HEIGHT)
            for index in range(len(spec["labels"])):
                x = left + round((right - left) * (index + 0.5) / len(spec["labels"]))
                assert image.getpixel((x, bottom - 2)) == expected_color


@pytest.mark.parametrize("hidden_indices", [[True], [1.0], [3], None, "1"])
def test_hidden_indices_reject_booleans_and_malformed_values(tmp_path, hidden_indices) -> None:
    spec = {
        "chart_family": "bar",
        "labels": ["A", "B", "C"],
        "values": [7, 4, 6],
        "style_family": "dev_clean",
        "hidden_indices": hidden_indices,
    }

    with pytest.raises(ValueError, match="hidden_indices"):
        render_chart(spec, tmp_path / "invalid.png")
