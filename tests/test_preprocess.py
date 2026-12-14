import numpy as np
from PIL import Image, ImageDraw

from han2ids.infer import SIZE, _gray, variants


def test_variants_are_square_grayscale():
    image = Image.new("L", (120, 100), 255)
    ImageDraw.Draw(image).rectangle((30, 20, 90, 80), fill=0)
    choices = variants(image)
    assert [name for name, _ in choices] == ["em", "fit 0.03", "fit 0.08", "fit 0.15"]
    for _, picture in choices:
        assert picture.mode == "L"
        assert picture.size == (SIZE, SIZE)


def test_fit_variants_frame_the_ink():
    image = Image.new("L", (400, 400), 255)
    ImageDraw.Draw(image).rectangle((40, 250, 100, 310), fill=0)
    for name, picture in variants(image)[1:]:
        margin = float(name.split()[1])
        box = picture.point(lambda value: 255 if value < 128 else 0).getbbox()
        assert abs(box[0] - SIZE * margin) <= 2 and abs(box[2] - SIZE * (1 - margin)) <= 2


def test_gray_keeps_heavy_ink_with_a_single_white_margin():
    image = Image.new("L", (64, 64), 255)
    ImageDraw.Draw(image).rectangle((1, 1, 62, 62), fill=0)
    assert np.array_equal(_gray(image), image)


def test_gray_inverts_heavy_white_ink_on_black_paper():
    image = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(image).rectangle((4, 4, 59, 59), fill=255)
    assert np.array_equal(_gray(image), 255 - np.asarray(image))


def test_gray_handles_premultiplied_white_ink():
    image = Image.new("LA", (40, 40), (0, 0))
    ImageDraw.Draw(image).rectangle((10, 10, 29, 29), fill=(255, 255))
    result = np.asarray(_gray(image.convert("La")))
    assert result[0, 0] == 255 and result[20, 20] == 0


def test_gray_composites_palette_transparency_over_white():
    palette = Image.new("P", (40, 40), 0)
    palette.putpalette([0, 0, 0, 0, 0, 0] + [0] * 762)
    palette.info["transparency"] = 0
    ImageDraw.Draw(palette).rectangle((10, 10, 29, 29), fill=1)
    result = np.asarray(_gray(palette))
    assert result[0, 0] == 255 and result[20, 20] == 0


def test_gray_preserves_white_glyph_on_transparent_background():
    palette = Image.new("P", (40, 40), 0)
    palette.putpalette([0, 0, 0, 255, 255, 255] + [0] * 762)
    palette.info["transparency"] = 0
    ImageDraw.Draw(palette).rectangle((10, 10, 29, 29), fill=1)
    result = np.asarray(_gray(palette))
    assert result[0, 0] == 255 and result[20, 20] == 0


def test_gray_preserves_white_card_with_black_glyph_on_transparent():
    image = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, 89, 89), fill=(255, 255, 255, 255))
    draw.rectangle((40, 40, 59, 59), fill=(0, 0, 0, 255))
    result = np.asarray(_gray(image))
    assert result[0, 0] == 255 and result[20, 20] == 255 and result[50, 50] == 0


def test_gray_keeps_tight_cropped_box_outline():
    for width in (1, 2):
        image = Image.new("L", (16, 16), 255)
        ImageDraw.Draw(image).rectangle((0, 0, 15, 15), outline=0, width=width)
        result = np.asarray(_gray(image))
        assert result[0, 0] == 0 and result[8, 8] == 255


def test_gray_handles_empty_image_and_none_transparency():
    empty = Image.new("L", (0, 0), 255)
    assert _gray(empty).size == (0, 0)
    palette = Image.new("P", (16, 16), 0)
    palette.putpalette([255, 255, 255, 0, 0, 0] + [0] * 762)
    palette.info["transparency"] = None
    ImageDraw.Draw(palette).rectangle((4, 4, 11, 11), fill=1)
    result = np.asarray(_gray(palette))
    assert result[0, 0] == 255 and result[8, 8] == 0
