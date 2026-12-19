"""Safe, user-facing messages for worker training failures."""

from __future__ import annotations

TRAINING_FAILED = "Training failed. Please retry; contact support if it persists."

# Known worker failure signatures -> (substring, safe actionable message).
_TRAINING_ERROR_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("out of memory", "Training ran out of GPU memory. Reduce the batch size or image size and retry."),
    ("timed out", "Training timed out. Retry with fewer epochs or a smaller image size."),
    (
        "unsupported yolo task type",
        "This model needs a newer training component. Update the connector, or try again once the update is out.",
    ),
)


def classify_training_error(raw: object) -> str:
    """Map a raw worker error to a safe, user-facing message.

    The raw text may hold paths or library internals, so only a fixed set of
    known categories is surfaced; anything else becomes the generic message.
    """
    text = str(raw or "").lower()
    for needle, message in _TRAINING_ERROR_CATEGORIES:
        if needle in text:
            return message
    return TRAINING_FAILED
