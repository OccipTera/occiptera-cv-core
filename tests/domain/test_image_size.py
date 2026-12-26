"""Preview reads: an oversized or damaged image is unreadable, never an error (#607)."""

import struct
import zlib

from PIL import Image

from cvf_core.domain.image_size import first_image_size, read_image_size
from cvf_core.domain.quality_check import perform_quality_check
from cvf_core.domain.review_index import _preview_size
from cvf_core.domain.training_prep import preview_size


def _bomb(path, side=40000):
    """A tiny PNG whose header declares side x side pixels, far past Pillow's own bomb limit."""

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\0" * 10)) + chunk(b"IEND", b""))
    return path


def _jpg(path, size=(64, 48)):
    Image.new("RGB", size).save(path, "JPEG")
    return path


def test_a_normal_image_gives_its_size(tmp_path):
    assert read_image_size(_jpg(tmp_path / "a.jpg")) == (64, 48)


def test_an_oversized_damaged_or_missing_image_gives_none(tmp_path):
    damaged = tmp_path / "damaged.jpg"
    damaged.write_bytes(b"not an image")
    assert read_image_size(_bomb(tmp_path / "bomb.png")) is None
    assert read_image_size(damaged) is None
    assert read_image_size(tmp_path / "missing.jpg") is None


def test_the_first_readable_image_is_used(tmp_path):
    bomb = _bomb(tmp_path / "0.png")
    good = _jpg(tmp_path / "1.jpg")
    assert first_image_size([bomb, good]) == (64, 48)
    assert first_image_size([bomb]) is None
    assert first_image_size([]) is None


def _dataset_with_bomb_preview(tmp_path):
    (tmp_path / "previews").mkdir()
    _bomb(tmp_path / "previews" / "000000.jpg")
    return tmp_path


def test_the_review_index_treats_an_oversized_preview_as_unknown(tmp_path):
    assert _preview_size(_dataset_with_bomb_preview(tmp_path)) is None


def test_training_prep_treats_an_oversized_preview_as_unknown(tmp_path):
    assert preview_size(_dataset_with_bomb_preview(tmp_path)) == (0, 0)


def test_the_quality_check_runs_with_an_oversized_preview(tmp_path):
    root = _dataset_with_bomb_preview(tmp_path)
    (root / "labels").mkdir()
    result = perform_quality_check(root)
    assert "summary" in result
