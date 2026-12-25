"""Class names as the result documents carry them.

A class name comes from a user's dataset or from a model's own label list, and it is shown in the web
app and written to files, so it is cleaned before it goes into a document: control characters, format
characters (such as the right-to-left override) and line separators are dropped, and the length is capped.
"""

from __future__ import annotations

import unicodedata

MAX_LABEL = 100
EMPTY_LABEL = "?"


def safe_class_label(name: object) -> str:
    """``name`` as a plain, printable label of 1 to ``MAX_LABEL`` characters, never empty.

    The text is normalised to NFC and only characters that ``str.isprintable()`` accepts are kept (this
    drops the control characters, the format characters such as U+202E and the line and paragraph
    separators). A name with nothing left reads ``"?"``. Anything that is not a string, a numpy string
    scalar for one, is turned into one with ``str``.
    """
    text = name if isinstance(name, str) else str(name)
    text = unicodedata.normalize("NFC", str(text))
    cleaned = "".join(c for c in text if c.isprintable())[:MAX_LABEL].strip()
    return cleaned or EMPTY_LABEL
