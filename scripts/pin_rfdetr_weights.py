"""Pin the RF-DETR catalogue weights (owner-run, not part of CI).

Downloads every file twice over https, computes sha256 and md5, and fails unless both sha256 values agree and
the md5 equals the value the rfdetr package itself publishes (rfdetr/assets/model_weights.py, 1.13.2). Prints
the catalogue.yaml lines to commit. Standard library only.

    python scripts/pin_rfdetr_weights.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request

MODELS = [
    ("rfdetr-nano", "RF-DETR Nano", "rf-detr-nano.pth",
     "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth", "fb6504cce7fbdc783f7a46991f07639f"),
    ("rfdetr-small", "RF-DETR Small", "rf-detr-small.pth",
     "https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth", "fb37061c1af7bace359c91b723a8d5c1"),
    ("rfdetr-medium", "RF-DETR Medium", "rf-detr-medium.pth",
     "https://repo.roboflow.com/rfdetr/medium_coco/checkpoint_best_regular.pth", "7223f764a87b863f02eb8d52bf0ce2ee"),
    ("rfdetr-large", "RF-DETR Large", "rf-detr-large-2026.pth",
     "https://repo.roboflow.com/rfdetr/rf-detr-large-2026.pth", "5cb72153541cbcb9aa6efa26222acc75"),
]

# The segmentation sizes: (id, name, file, url, upstream md5, native input size in pixels).
SEGMENT_MODELS = [
    ("rfdetr-seg-nano", "RF-DETR Seg Nano", "rf-detr-seg-nano.pt",
     "https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth", "9995497791d0ff1664a1d9ddee9cfd20", 312),
    ("rfdetr-seg-small", "RF-DETR Seg Small", "rf-detr-seg-small.pt",
     "https://repo.roboflow.com/rfdetr/rf-detr-seg-s-ft.pth", "0a2a3006381d0c42853907e700eadd08", 384),
    ("rfdetr-seg-medium", "RF-DETR Seg Medium", "rf-detr-seg-medium.pt",
     "https://repo.roboflow.com/rfdetr/rf-detr-seg-m-ft.pth", "a49af1562c3719227ad43d0ca53b4c7a", 432),
    ("rfdetr-seg-large", "RF-DETR Seg Large", "rf-detr-seg-large.pt",
     "https://repo.roboflow.com/rfdetr/rf-detr-seg-l-ft.pth", "275f7b094909544ed2841c94a677d07e", 504),
    ("rfdetr-seg-xlarge", "RF-DETR Seg XLarge", "rf-detr-seg-xlarge.pt",
     "https://repo.roboflow.com/rfdetr/rf-detr-seg-xl-ft.pth", "3693b35d0eea86ebb3e0444f4a611fba", 624),
    ("rfdetr-seg-2xlarge", "RF-DETR Seg 2XLarge", "rf-detr-seg-xxlarge.pt",
     "https://repo.roboflow.com/rfdetr/rf-detr-seg-2xl-ft.pth", "040bc3412af840fa8a47e0ff69b552ba", 768),
]


def digest(url: str) -> tuple[str, str]:
    if not url.startswith("https://"):
        raise SystemExit(f"refusing a non-https url: {url}")
    sha, md5 = hashlib.sha256(), hashlib.md5()  # noqa: S324 - md5 only matches the vendor's published value
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - https checked above
        if not response.geturl().startswith("https://"):
            raise SystemExit(f"refusing a download that ended at a non-https address: {url}")
        while chunk := response.read(1 << 20):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def main() -> int:
    failed = False
    rows = [(*m, None, "rfdetr.detect") for m in MODELS] + [(*m, "rfdetr.segment") for m in SEGMENT_MODELS]
    for model_id, name, file, url, upstream_md5, input_size, family in rows:
        sha1, md5a = digest(url)
        sha2, _ = digest(url)
        if sha1 != sha2 or md5a != upstream_md5:
            print(f"FAILED {model_id}: sha256 {sha1} / {sha2}, md5 {md5a} (upstream {upstream_md5})", file=sys.stderr)
            failed = True
            continue
        print(f"  - id: {model_id}\n    name: {name}\n    family: {family}\n    weights:\n      file: {file}\n"
              f"      url: {url}\n      sha256: {sha1}")
        if input_size:
            print(f"    inputSize: {input_size}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
