"""Pin the timm catalogue weights (owner-run, not part of CI).

For each timm repository on the Hugging Face Hub this resolves the current commit through the Hub API, reads the
licence on the model card, downloads ``model.safetensors`` at that commit twice, and fails unless both digests
agree with each other and with the LFS object id the Hub lists for that file at that commit, and the card licence
is apache-2.0. Prints the catalogue.yaml entries to commit (the output goes in the pull request description).
Standard library only.

    python scripts/pin_timm_weights.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from datetime import date

HUB = "https://huggingface.co"
LICENCE = "apache-2.0"
MODELS = [
    ("timm-efficientnet-b0", "EfficientNet-B0 (timm)", "efficientnet_b0.ra_in1k"),
    ("timm-convnext-tiny", "ConvNeXt-Tiny (timm)", "convnext_tiny.fb_in22k_ft_in1k"),
    ("timm-vit-small", "ViT-Small (timm)", "vit_small_patch16_224.augreg_in21k_ft_in1k"),
]


def get_json(url: str):
    if not url.startswith(HUB + "/"):
        raise SystemExit(f"refusing an address outside the Hub: {url}")
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - https Hub address checked above
        return json.load(response)


def sha256_of(url: str) -> str:
    if not url.startswith(HUB + "/"):
        raise SystemExit(f"refusing an address outside the Hub: {url}")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - https Hub address checked above
        while chunk := response.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def lookup(repo: str) -> tuple[str, str, str]:
    """The commit, the card's licence and the LFS oid of model.safetensors at that commit."""
    info = get_json(f"{HUB}/api/models/timm/{repo}")
    commit = info["sha"]
    licence = (info.get("cardData") or {}).get("license") or ""
    tree = get_json(f"{HUB}/api/models/timm/{repo}/tree/{commit}")
    entry = next((e for e in tree if e.get("path") == "model.safetensors"), None)
    if entry is None or "lfs" not in entry:
        raise SystemExit(f"{repo}: no model.safetensors LFS file at {commit}")
    return commit, str(licence).lower(), entry["lfs"]["oid"]


def main() -> int:
    failed = False
    today = date.today().isoformat()
    for model_id, name, repo in MODELS:
        commit, licence, oid = lookup(repo)
        if licence != LICENCE:
            print(f"STOP {model_id}: the card of timm/{repo} says licence {licence!r}, not {LICENCE!r}", file=sys.stderr)
            failed = True
            continue
        url = f"{HUB}/timm/{repo}/resolve/{commit}/model.safetensors"
        first, second = sha256_of(url), sha256_of(url)
        if not first == second == oid:
            print(f"FAILED {model_id}: sha256 {first} / {second}, Hub LFS oid {oid}", file=sys.stderr)
            failed = True
            continue
        print(
            f"  - id: {model_id}\n    name: {name}\n    family: timm.classify\n    weights:\n      file: {repo}.safetensors\n"
            f"      url: {url}\n      sha256: {first}\n    licence: {{weights: Apache-2.0, source: {HUB}/timm/{repo}, checkedOn: {today}}}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
