import struct
import tracemalloc
import zlib

import numpy as np
import pytest
from PIL import Image

from cvf_core.domain import mask_io
from cvf_core.domain.mask_io import read_mask, read_mask_size

W, H = 40, 30


def _save(path, array):
    Image.fromarray(array).save(path)
    return path


def _bomb_png(path, width, height, depth=8):
    """A tiny PNG whose header declares width x height (the pixel data is one short row).

    ``depth`` 16 makes a 16-bit grey PNG, which Pillow reads as mode I;16.
    """
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, depth, 0, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\0" * 10)) + chunk(b"IEND", b"")
    )
    return path


@pytest.fixture
def valid(tmp_path):
    mask = np.zeros((H, W), np.uint8)
    mask[5:10, 6:20] = 255
    return _save(tmp_path / "m.png", mask)


def test_a_valid_mask_is_read_unchanged(valid):
    mask = read_mask(valid)
    assert mask is not None and mask.shape == (H, W) and int(mask.sum()) == 255 * 5 * 14
    assert read_mask(valid, W, H) is not None
    assert read_mask_size(valid) == (W, H)


@pytest.mark.parametrize("mode", ["1", "P"])
def test_bilevel_and_palette_masks_are_usable(tmp_path, mode):
    image = Image.new(mode, (W, H))
    path = tmp_path / "m.png"
    image.save(path)
    assert read_mask(path) is not None


def test_an_oversized_header_in_a_small_file_is_refused_without_a_large_allocation(tmp_path):
    path = _bomb_png(tmp_path / "bomb.png", 7000, 7000)  # 49 M pixels
    assert path.stat().st_size < 1000
    tracemalloc.start()
    try:
        assert read_mask(path, max_pixels=1_000_000) is None
        assert read_mask_size(path, max_pixels=1_000_000) is None
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 5_000_000


def test_the_default_pixel_cap_refuses_a_header_over_it(tmp_path):
    side = int(mask_io.MAX_MASK_PIXELS**0.5) + 10
    path = _bomb_png(tmp_path / "bomb.png", side, side)
    assert read_mask(path) is None
    assert read_mask_size(path) is None


def test_the_default_cap_admits_8192_square_and_refuses_one_pixel_more(tmp_path):
    assert mask_io.MAX_MASK_PIXELS == 72_000_000
    full = tmp_path / "full.png"
    Image.fromarray(np.zeros((8192, 8192), dtype=np.uint8)).save(full)
    mask = read_mask(full)
    assert mask is not None and mask.shape == (8192, 8192)
    assert read_mask_size(full) == (8192, 8192)
    over = _bomb_png(tmp_path / "over.png", 72_000_001, 1)
    assert read_mask(over) is None
    assert read_mask_size(over) is None


def test_rgba_and_mode_i_masks_are_refused(tmp_path):
    rgba = tmp_path / "rgba.png"
    Image.new("RGBA", (W, H), (255, 255, 255, 255)).save(rgba)
    mode_i = _bomb_png(tmp_path / "i.png", W, H, depth=16)
    with Image.open(mode_i) as probe:
        assert probe.mode.startswith("I")
    for path in (rgba, mode_i):
        assert read_mask(path) is None
        assert read_mask_size(path) is None


def test_a_jpeg_renamed_to_png_is_refused(tmp_path):
    path = tmp_path / "m.png"
    Image.new("L", (W, H), 255).save(path, format="JPEG")
    assert read_mask(path) is None
    assert read_mask_size(path) is None


def test_a_truncated_file_is_refused(valid, tmp_path):
    cut = tmp_path / "cut.png"
    cut.write_bytes(valid.read_bytes()[:-30])
    assert read_mask(cut) is None


def test_missing_and_garbage_files_are_refused(tmp_path):
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    assert read_mask(tmp_path / "absent.png") is None
    assert read_mask(junk) is None
    assert read_mask_size(junk) is None


def test_a_file_over_the_byte_cap_is_refused_before_it_is_opened(valid, monkeypatch):
    assert read_mask(valid, max_bytes=valid.stat().st_size) is not None  # exactly at the cap
    monkeypatch.setattr(Image, "open", lambda *a, **k: pytest.fail("opened"))
    assert read_mask(valid, max_bytes=valid.stat().st_size - 1) is None
    assert read_mask_size(valid, max_bytes=valid.stat().st_size - 1) is None


def test_a_wrong_expected_size_is_refused(valid):
    assert read_mask(valid, W + 1, H) is None
    assert read_mask(valid, W, H + 1) is None
