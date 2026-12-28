"""The one reader for mask PNGs.

A mask file comes from a connector or a worker and is not trusted: it can be padded, declare an
enormous size in a tiny file, or be a different format or mode. Every check below runs before the
pixels are decoded (file size on disk, then the header: format, mode, size), so an unusable mask is
answered with ``None`` and never allocates a large array. Nothing here raises on bad input.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import numpy as np
from PIL import Image

# A mask file over this many bytes on disk is unusable.
MAX_MASK_BYTES = 80 * 1024 * 1024
# A mask declaring more pixels than this (72 million: 8192 x 8192 fits, about 8485 square at most) is unusable. Kept below Pillow's own
# bomb limit so that this explicit cap is the one that fires.
MAX_MASK_PIXELS = 72_000_000
# 1-bit, grey and palette: what the workers write is binary 0/255 ``L``.
MASK_MODES = frozenset({"1", "L", "P"})

_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning)


def _header_ok(image: Image.Image, max_pixels: int) -> bool:
    width, height = image.size
    return image.mode in MASK_MODES and 0 < width * height <= max_pixels


def _open(path: Path | str, max_bytes: int, max_pixels: int, width: int | None, height: int | None, decode: bool):
    """Size of (or the pixels of) a usable mask; one open file is checked and read, so it cannot be swapped."""
    try:
        with open(path, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
                return None
            with Image.open(handle, formats=["PNG"]) as image:
                if not _header_ok(image, max_pixels):
                    return None
                if width is not None and height is not None and image.size != (width, height):
                    return None
                return np.asarray(image) if decode else image.size
    except _ERRORS:
        return None


def read_mask_size(
    path: Path | str,
    *,
    max_bytes: int | None = None,
    max_pixels: int | None = None,
) -> tuple[int, int] | None:
    """``(width, height)`` of a usable mask from its header alone, or None. Never decodes pixels."""
    return _open(
        path,
        MAX_MASK_BYTES if max_bytes is None else max_bytes,
        MAX_MASK_PIXELS if max_pixels is None else max_pixels,
        None, None, False,
    )


def read_mask(
    path: Path | str,
    width: int | None = None,
    height: int | None = None,
    *,
    max_bytes: int | None = None,
    max_pixels: int | None = None,
) -> np.ndarray | None:
    """The mask as a 2-D array, or None when it is not a usable mask (of ``width`` x ``height``)."""
    return _open(
        path,
        MAX_MASK_BYTES if max_bytes is None else max_bytes,
        MAX_MASK_PIXELS if max_pixels is None else max_pixels,
        width, height, True,
    )
