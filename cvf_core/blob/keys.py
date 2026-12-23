"""Blob key layout — the single place every blob key is built or parsed.

Keys are **container-relative**: the container name (``source-videos``,
``tracking-datasets``, or ``training-artifacts``) is never part of the key.

The key scheme (job-anchored):

    {job_id}/{guid}.mp4                        # a job's active video
    {job_id}/{guid}.mp4.jpg                     # the video's first-frame thumbnail
    {job_id}/{guid}.mp4.sprite.jpg              # the timeline preview sprite
    {job_id}/{guid}.mp4.frames.json.gz          # the frame table (``domain.frame_table``)
    {job_id}/{guid}.mp4.playback.mp4            # the smaller playback copy
    {job_id}/removed/{guid}.mp4                # a job's replaced videos
    {job_id}/masks/000001_obj1.png             # dataset files
    {job_id}/labels/000001.txt
    {job_id}/previews/000001.jpg
    {job_id}/review/box_overrides.json
    {job_id}/objects.json
    {job_id}/annotations.xml
    {run_id}/input/...                          # prepared training dataset
    {run_id}/models/best.pt
    {run_id}/results/predictions/{index}.jpg    # sample prediction images

Videos are anchored to their job: the blob key is ``{job_id}/{guid}``
where ``guid`` is a random filename (the ``videos``-table RowKey and the job's
``videoFile``). The original upload filename is display metadata only — it is
never part of the key. A job's active video is always
``{job_id}/{job.video_file}``; a re-upload moves the old blob under
``{job_id}/removed/``.

Legacy rows (pre job-anchoring) stored a bare ``{video_id}`` key at the
container top level and a ``video_path`` on the job.
``normalize_video_id`` reduces a stored path/URL to its bare filename so the
one-time boot migration can relocate those blobs.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from urllib.parse import urlparse

# Sub-folder inside a job's video folder for replaced (superseded) videos.
REMOVED_DIR = "removed"


def video_key(job_id: str, video_file: str) -> str:
    """Container-relative key for a job's active video (``{job_id}/{video_file}``)."""
    return f"{job_id}/{video_file}"


def removed_video_key(job_id: str, video_file: str) -> str:
    """Container-relative key for a job's replaced video (``{job_id}/removed/{video_file}``)."""
    return f"{job_id}/{REMOVED_DIR}/{video_file}"


def thumbnail_key(job_id: str, video_file: str) -> str:
    """Container-relative key for a job's first-frame thumbnail (``{job_id}/{video_file}.jpg``).

    Mirrors :func:`video_key` so the thumbnail is trivially derivable from the
    job's ``video_file`` and dies with the video.
    """
    return f"{job_id}/{video_file}.jpg"


def scrub_key(job_id: str, video_file: str) -> str:
    """Container-relative key for the timeline preview sprite (``{job_id}/{video_file}.sprite.jpg``)."""
    return f"{job_id}/{video_file}.sprite.jpg"


def frame_table_key(job_id: str, video_file: str) -> str:
    """Container-relative key (``source-videos``) for the video's frame table (``{job_id}/{video_file}.frames.json.gz``)."""
    return f"{job_id}/{video_file}.frames.json.gz"


def playback_copy_key(job_id: str, video_file: str) -> str:
    """Container-relative key (``source-videos``) for the video's playback copy (``{job_id}/{video_file}.playback.mp4``)."""
    return f"{job_id}/{video_file}.playback.mp4"


def legacy_video_key(video_id: str) -> str:
    """Container-relative key for a pre job-anchoring upload (``{video_id}``).

    Used only by the boot migration to locate old blobs before moving them.
    """
    return video_id


def dataset_prefix(job_id: str) -> str:
    """Container-relative prefix for a job's dataset (``{job_id}/``)."""
    return f"{job_id}/"


def dataset_key(job_id: str, rel_path: str) -> str:
    """Container-relative key for one dataset file (``{job_id}/{rel_path}``)."""
    rel = rel_path.replace("\\", "/").lstrip("/")
    return f"{job_id}/{rel}"


_VERSION_ID = re.compile(r"dsv_[0-9a-f]{12}")


_PLAIN_SEGMENT = re.compile(r"[^\s\x00-\x1f\x7f/\\]+")


def _plain_id(value: str, what: str) -> str:
    """An id that is exactly one path segment: not empty, no ``/`` or ``\\``, no whitespace or control character, not ``..``."""
    if not isinstance(value, str) or not _PLAIN_SEGMENT.fullmatch(value) or value == "." or ".." in value:
        raise ValueError(f"Invalid {what}")
    return value


def _version_ids(job_id: str, version_id: str) -> None:
    _plain_id(job_id, "job id")
    _plain_id(version_id, "version id")
    if not _VERSION_ID.fullmatch(version_id):
        raise ValueError("Invalid version id")


def version_prefix(job_id: str, version_id: str) -> str:
    """Container-relative prefix of one frozen dataset version (``{job_id}/{version_id}/``).

    Both ids are checked (``ValueError``): the version id is ``dsv_`` and 12 hex characters.
    """
    _version_ids(job_id, version_id)
    return f"{job_id}/{version_id}/"


def version_key(job_id: str, version_id: str, rel_path: str) -> str:
    """Container-relative key for one file of a dataset version."""
    _version_ids(job_id, version_id)
    rel = rel_path.replace("\\", "/").lstrip("/")
    return f"{job_id}/{version_id}/{rel}"


def version_analysis_prefix(job_id: str, version_id: str) -> str:
    """Prefix of the analyses of one version, outside the frozen version folder (``{job_id}/analysis/{version_id}/``)."""
    _version_ids(job_id, version_id)
    return f"{job_id}/analysis/{version_id}/"


def version_health_key(job_id: str, version_id: str) -> str:
    """Key of a version's dataset-health document (``{job_id}/analysis/{version_id}/health.json``)."""
    return f"{version_analysis_prefix(job_id, version_id)}health.json"


def kept_video_key(job_id: str, video_file: str) -> str:
    """Key of the video copy kept with a published version (``{job_id}/source/{video_file}``), in the version container."""
    _plain_id(job_id, "job id")
    _plain_id(video_file, "video file")
    return f"{job_id}/source/{video_file}"


def training_prefix(run_id: str) -> str:
    """Container-relative prefix for a training run (``{run_id}/``)."""
    return f"{run_id}/"


def training_key(run_id: str, rel_path: str) -> str:
    """Container-relative key for one training artifact (``{run_id}/{rel_path}``)."""
    rel = rel_path.replace("\\", "/").lstrip("/")
    return f"{run_id}/{rel}"


def package_key(run_id: str, rel: str) -> str:
    """Container-relative key for one file of a run's model package (``{run_id}/models/package/{rel}``).

    ``rel`` is ``model.json`` or a path ``package_path_ok`` accepts (``weights/``, ``licence/`` or ``exports/``
    and one plain file name); anything else, and a run id that is not one path segment, raises ValueError.
    """
    from cvf_core.domain.model_package import MANIFEST_FILE, PACKAGE_DIR, package_path_ok

    if not isinstance(run_id, str) or not run_id or "/" in run_id or "\\" in run_id or run_id in (".", ".."):
        raise ValueError("a run id is one path segment")
    if rel != MANIFEST_FILE and not package_path_ok(rel):
        raise ValueError(f"not a model package path: {rel!r}")
    return training_key(run_id, PACKAGE_DIR + rel)


def training_results_key(run_id: str, document_type: str) -> str:
    """Container-relative key for a run's result document (``{run_id}/results/{document_type}.json``).

    ``document_type`` must be one the training contract lists; the key is built from the run id and that
    type only, never from anything a worker reports.
    """
    from cvf_core.domain.training_contract import load_training_contract

    if load_training_contract().document_type(document_type) is None:
        raise ValueError(f"unknown training result document type {document_type!r}")
    if not run_id or "/" in run_id or "\\" in run_id or run_id in (".", ".."):
        raise ValueError("a run id is one path segment")
    return f"{run_id}/results/{document_type}.json"


def training_prediction_key(run_id: str, index: int) -> str:
    """Container-relative key for one sample prediction image (``{run_id}/results/predictions/{index}.jpg``).

    ``index`` is the 1-based frame number from the sample-predictions document (1..``MAX_PREDICTIONS``);
    the key is built from the run id and that index only, never from anything a worker reports.
    """
    from cvf_core.domain.training_results import MAX_PREDICTIONS

    if not run_id or "/" in run_id or "\\" in run_id or run_id in (".", ".."):
        raise ValueError("a run id is one path segment")
    if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= MAX_PREDICTIONS:
        raise ValueError(f"an index is a whole number from 1 to {MAX_PREDICTIONS}")
    return f"{run_id}/results/predictions/{index}.jpg"


def normalize_video_id(path_or_url: str) -> str:
    """Reduce a stored video reference to its bare filename (the video_id).

    Accepts a bare filename, a local filesystem path (``/opt/uploads/clip.mp4``
    or ``C:\\uploads\\clip.mp4``), or an http(s) URL
    (``http://host/uploads/clip.mp4``). All reduce to the final path segment,
    which is the ``videos`` RowKey and the blob key suffix.
    """
    if not path_or_url:
        return ""
    value = path_or_url.strip()
    if value.startswith(("http://", "https://")):
        value = urlparse(value).path
    # PurePosixPath handles both / and \ separators and strips query/fragments
    # already removed by urlparse.
    name = PurePosixPath(value.replace("\\", "/")).name
    return name



__all__ = [
    "REMOVED_DIR",
    "video_key",
    "removed_video_key",
    "scrub_key",
    "frame_table_key",
    "playback_copy_key",
    "thumbnail_key",
    "legacy_video_key",
    "dataset_prefix",
    "version_prefix",
    "version_key",
    "dataset_key",
    "training_prefix",
    "package_key",
    "training_key",
    "training_results_key",
    "training_prediction_key",
    "normalize_video_id",
]
