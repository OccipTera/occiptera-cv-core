"""Frame size from a preview image, without trusting the file.

A preview is only opened for its dimensions. An oversized or damaged image is treated as unreadable (the
size is unknown) instead of raising, so one bad file cannot fail a run.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from PIL import Image

_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning)


def read_image_size(path: Path | str) -> tuple[int, int] | None:
    """``(width, height)`` from the image header, or None when the file cannot be read or is too large."""
    try:
        with Image.open(path) as image:
            return image.size
    except _ERRORS:
        return None


def first_image_size(paths: Iterable[Path]) -> tuple[int, int] | None:
    """The size of the first image that can be read; unreadable ones are skipped."""
    for path in paths:
        size = read_image_size(path)
        if size is not None:
            return size
    return None
