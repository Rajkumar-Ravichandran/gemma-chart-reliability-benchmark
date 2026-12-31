import pytest
from PIL import Image, ImageColor

from chartscope import render as render_module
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


def test_scatter_chart_preserves_numeric_x_spacing(tmp_path, monkeypatch) -> None:
    spec = {
        "chart_family": "scatter",
        "labels": ["0", "1", "100"],
        "values": [10, 20, 30],
        "style_family": "dev_clean",
        "axis_max": 40,
    }
    path = tmp_path / "numeric-x-spacing.png"
    label_positions = {}
    draw_text = render_module._text

    def record_labels(draw, xy, value, fill, size=18, anchor="la"):
        if value in spec["labels"] and bottom_label_start <= xy[1] < 580:
            label_positions[value] = xy
        draw_text(draw, xy, value, fill, size, anchor)

    bottom_label_start = 510
    monkeypatch.setattr(render_module, "_text", record_labels)
    render_chart(spec, path)

    left, right, top, bottom = 135, 900, 118, 510
    expected_xs = [left, left + round((right - left) / 100), right]
    expected_ys = [
        round(bottom - (bottom - top) * value / 40) for value in spec["values"]
    ]
    expected_color = ImageColor.getrgb(STYLES["dev_clean"]["palette"][0])
    with Image.open(path) as image:
        for x, y in zip(expected_xs, expected_ys, strict=True):
            assert image.getpixel((x, y)) == expected_color
    assert [label_positions[label][0] for label in spec["labels"]] == expected_xs
    assert label_positions["0"][1] != label_positions["1"][1]


def test_rotated_scatter_labels_with_long_close_values_do_not_overlap(
    tmp_path, monkeypatch
) -> None:
    spec = {
        "chart_family": "scatter",
        "labels": ["0.0000000000001", "0.0000000000002", "1"],
        "values": [10, 20, 30],
        "style_family": "eval_rotated",
        "axis_max": 40,
    }
    rotated_by_id = {}
    pasted_labels = []
    make_label = render_module._rotated_text_image
    paste = Image.Image.paste

    def record_label(value, fill, size):
        label_image = make_label(value, fill, size)
        rotated_by_id[id(label_image)] = label_image
        return label_image

    def record_paste(target, source, box=None, mask=None):
        if id(source) in rotated_by_id:
            pasted_labels.append((source, box))
        return paste(target, source, box, mask)

    monkeypatch.setattr(render_module, "_rotated_text_image", record_label)
    monkeypatch.setattr(Image.Image, "paste", record_paste)
    render_chart(spec, tmp_path / "long-rotated-scatter.png")

    assert len(pasted_labels) == len(spec["labels"])
    for index, (first, first_xy) in enumerate(pasted_labels):
        first_x, first_y = first_xy
        for second, second_xy in pasted_labels[index + 1 :]:
            second_x, second_y = second_xy
            overlaps_x = first_x < second_x + second.width and second_x < first_x + first.width
            overlaps_y = first_y < second_y + second.height and second_y < first_y + first.height
            assert not (overlaps_x and overlaps_y)


@pytest.mark.parametrize("label", ["not-a-number", "nan", "inf"])
def test_scatter_chart_rejects_non_numeric_or_non_finite_x_values(
    tmp_path, label
) -> None:
    spec = {
        "chart_family": "scatter",
        "labels": ["0", label],
        "values": [10, 20],
        "style_family": "dev_clean",
    }

    with pytest.raises(ValueError, match="scatter labels"):
        render_chart(spec, tmp_path / "invalid-scatter.png")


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
