"""Checkpoint files are fetched on first use, verified, and never half-written."""

import hashlib
import io

import pytest

from cvf_core.downloads import (
    DownloadError,
    DownloadRefused,
    DownloadTransportError,
    ensure_file,
    file_sha256,
)

PAYLOAD = b"not a real model" * 1000
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
URL = "https://example.test/model.pt"


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _opener(body: bytes, calls: list[str] | None = None):
    def opener(url, timeout=None):
        if calls is not None:
            calls.append(url)
        return _Response(body)

    return opener


def test_an_existing_file_is_used_without_any_download(tmp_path):
    target = tmp_path / "model.pt"
    target.write_bytes(b"already here")
    calls: list[str] = []
    assert ensure_file(str(target), URL, DIGEST, opener=_opener(PAYLOAD, calls)) == str(target)
    assert calls == []
    assert target.read_bytes() == b"already here"


def test_a_missing_file_is_downloaded_verified_and_kept(tmp_path):
    target = tmp_path / "ckpt" / "model.pt"
    calls: list[str] = []
    assert ensure_file(str(target), URL, DIGEST, opener=_opener(PAYLOAD, calls)) == str(target)
    assert calls == [URL]
    assert file_sha256(target) == DIGEST
    assert [p.name for p in target.parent.iterdir()] == ["model.pt"]  # no leftover partial file


def test_a_download_with_the_wrong_hash_is_discarded(tmp_path):
    target = tmp_path / "model.pt"
    with pytest.raises(DownloadRefused, match="SHA-256"):
        ensure_file(str(target), URL, DIGEST, opener=_opener(b"tampered"))
    assert list(tmp_path.iterdir()) == []


def test_a_failed_download_leaves_no_file_behind(tmp_path):
    def broken(url, timeout=None):
        raise OSError("connection reset")

    with pytest.raises(DownloadTransportError, match="Could not download"):
        ensure_file(str(tmp_path / "model.pt"), URL, DIGEST, opener=broken)
    assert list(tmp_path.iterdir()) == []


def test_a_missing_file_with_no_download_source_says_so(tmp_path):
    with pytest.raises(DownloadRefused, match="no download"):
        ensure_file(str(tmp_path / "model.pt"), "", "")


def test_only_https_downloads_are_allowed(tmp_path):
    with pytest.raises(DownloadRefused, match="non-https"):
        ensure_file(str(tmp_path / "model.pt"), "http://example.test/model.pt", DIGEST, opener=_opener(PAYLOAD))


def test_both_kinds_of_failure_are_still_download_errors(tmp_path):
    assert issubclass(DownloadRefused, DownloadError) and issubclass(DownloadTransportError, DownloadError)
    assert not issubclass(DownloadRefused, DownloadTransportError)


def test_a_server_error_is_a_transport_failure(tmp_path):
    import urllib.error

    def server_error(url, timeout=None):
        raise urllib.error.HTTPError(url, 503, "unavailable", {}, None)

    with pytest.raises(DownloadTransportError):
        ensure_file(str(tmp_path / "model.pt"), URL, DIGEST, opener=server_error)



def test_two_downloads_of_one_target_use_distinct_temporary_names(tmp_path, monkeypatch):
    import tempfile

    names: list[str] = []
    real = tempfile.mkstemp

    def spy(*args, **kwargs):
        descriptor, path = real(*args, **kwargs)
        names.append(path)
        return descriptor, path

    monkeypatch.setattr(tempfile, "mkstemp", spy)
    target = tmp_path / "model.pt"
    ensure_file(str(target), URL, DIGEST, opener=_opener(PAYLOAD))
    target.unlink()
    with pytest.raises(DownloadRefused):
        ensure_file(str(target), URL, DIGEST, opener=_opener(b"tampered"))
    assert len(names) == 2 and names[0] != names[1]
    assert all(n.endswith(".part") for n in names)
    assert list(tmp_path.iterdir()) == []



# ---------------------------------------------------------------------------------------------
# Redirects, size and time limits
# ---------------------------------------------------------------------------------------------


class _Redirecting:
    """A fake https handler: the first address answers 302 to ``location``, anything else serves the payload."""

    def __init__(self, location, payload=PAYLOAD):
        import urllib.request

        outer = self
        self.seen: list[str] = []
        self.location, self.payload = location, payload

        class Handler(urllib.request.HTTPSHandler):
            def https_open(self, req):
                import email.message
                import urllib.response

                outer.seen.append(req.full_url)
                headers = email.message.Message()
                first = len(outer.seen) == 1
                if first:
                    headers["Location"] = outer.location
                response = urllib.response.addinfourl(
                    io.BytesIO(b"" if first else outer.payload), headers, req.full_url, 302 if first else 200
                )
                response.msg = "Found" if first else "OK"
                return response

        self.handler = Handler()


def _through_the_real_redirect_handler(fake):
    from cvf_core.downloads import _https_opener

    director = _https_opener(fake.handler)
    return lambda url, timeout=None: director.open(url, timeout=timeout)


@pytest.mark.parametrize("location", ["http://example.test/model.pt", "ftp://example.test/model.pt", "file:///etc/passwd"])
def test_a_redirect_to_a_non_https_address_is_refused(tmp_path, location):
    fake = _Redirecting(location)
    # urllib itself stops a hop to file:, so that one reaches us as a failed fetch; http: and ftp: are ours to refuse.
    expected = DownloadError if location.startswith("file:") else DownloadRefused
    with pytest.raises(expected):
        ensure_file(str(tmp_path / "model.pt"), URL, DIGEST, opener=_through_the_real_redirect_handler(fake))
    assert fake.seen == [URL]
    assert list(tmp_path.iterdir()) == []


def test_an_https_redirect_to_another_host_is_followed(tmp_path):
    fake = _Redirecting("https://cdn.other.test/blob/model.pt")
    target = tmp_path / "model.pt"
    assert ensure_file(str(target), URL, DIGEST, opener=_through_the_real_redirect_handler(fake)) == str(target)
    assert fake.seen == [URL, "https://cdn.other.test/blob/model.pt"]
    assert file_sha256(target) == DIGEST


def test_the_default_opener_refuses_a_redirect_to_http(monkeypatch, tmp_path):
    import cvf_core.downloads as downloads

    fake = _Redirecting("http://example.test/model.pt")
    original = downloads._https_opener
    monkeypatch.setattr(downloads, "_https_opener", lambda *extra: original(fake.handler, *extra))
    with pytest.raises(DownloadRefused, match="not https"):
        ensure_file(str(tmp_path / "model.pt"), URL, DIGEST)
    assert list(tmp_path.iterdir()) == []


def test_a_body_over_the_size_limit_is_discarded(tmp_path):
    with pytest.raises(DownloadRefused, match="larger than"):
        ensure_file(str(tmp_path / "model.pt"), URL, DIGEST, opener=_opener(PAYLOAD), max_bytes=len(PAYLOAD) - 1)
    assert list(tmp_path.iterdir()) == []


def test_a_body_at_the_size_limit_is_kept(tmp_path):
    target = tmp_path / "model.pt"
    assert ensure_file(str(target), URL, DIGEST, opener=_opener(PAYLOAD), max_bytes=len(PAYLOAD)) == str(target)


def test_a_declared_length_over_the_limit_is_refused_before_reading(tmp_path):
    class Declared(_Response):
        headers = {"Content-Length": str(10 ** 12)}

        def read(self, *args):
            raise AssertionError("the body must not be read")

        read1 = read

    with pytest.raises(DownloadRefused, match="larger than"):
        ensure_file(str(tmp_path / "model.pt"), URL, DIGEST, opener=lambda url, timeout=None: Declared(b""))
    assert list(tmp_path.iterdir()) == []


def test_the_default_size_limit_is_a_gibibyte():
    import inspect

    assert inspect.signature(ensure_file).parameters["max_bytes"].default == 1024 ** 3
    assert inspect.signature(ensure_file).parameters["deadline_seconds"].default == 900


def test_the_deadline_stops_a_drip_fed_body(tmp_path, monkeypatch):
    import cvf_core.downloads as downloads

    now = [1000.0]
    monkeypatch.setattr(downloads.time, "monotonic", lambda: now[0])

    class Drip(_Response):
        def read1(self, size=-1):
            now[0] += 100.0  # every byte takes 100 seconds to arrive
            return b"x"

        read = read1

    with pytest.raises(DownloadRefused, match="took longer than 300"):
        ensure_file(str(tmp_path / "model.pt"), URL, DIGEST, opener=lambda url, timeout=None: Drip(b""), deadline_seconds=300)
    assert list(tmp_path.iterdir()) == []


def test_a_cached_file_with_a_wrong_digest_is_fetched_again_when_verifying(tmp_path):
    target = tmp_path / "model.pt"
    target.write_bytes(b"swapped on disk")
    calls: list[str] = []
    assert ensure_file(str(target), URL, DIGEST, opener=_opener(PAYLOAD, calls), verify_existing=True) == str(target)
    assert calls == [URL]
    assert file_sha256(target) == DIGEST


def test_a_cached_file_with_the_right_digest_is_kept_when_verifying(tmp_path):
    target = tmp_path / "model.pt"
    target.write_bytes(PAYLOAD)
    calls: list[str] = []
    ensure_file(str(target), URL, DIGEST, opener=_opener(b"other", calls), verify_existing=True)
    assert calls == []


def test_a_cached_file_with_a_wrong_digest_is_kept_without_verifying(tmp_path):
    target = tmp_path / "model.pt"
    target.write_bytes(b"swapped on disk")
    calls: list[str] = []
    ensure_file(str(target), URL, DIGEST, opener=_opener(PAYLOAD, calls))
    assert calls == [] and target.read_bytes() == b"swapped on disk"


def test_a_wrong_cached_file_that_cannot_be_fetched_again_is_refused(tmp_path):
    target = tmp_path / "model.pt"
    target.write_bytes(b"swapped on disk")
    with pytest.raises(DownloadRefused, match="pinned SHA-256"):
        ensure_file(str(target), "", DIGEST, verify_existing=True)


def test_a_failed_refetch_keeps_nothing_but_the_old_file(tmp_path):
    target = tmp_path / "model.pt"
    target.write_bytes(b"swapped on disk")
    with pytest.raises(DownloadRefused):
        ensure_file(str(target), URL, DIGEST, opener=_opener(b"tampered"), verify_existing=True)
    assert [p.name for p in tmp_path.iterdir()] == ["model.pt"]


def test_a_response_that_ended_at_an_http_address_is_refused(tmp_path):
    class Ended(_Response):
        def geturl(self):
            return "http://example.test/model.pt"

    with pytest.raises(DownloadRefused, match="not https"):
        ensure_file(str(tmp_path / "model.pt"), URL, DIGEST, opener=lambda url, timeout=None: Ended(PAYLOAD))
    assert list(tmp_path.iterdir()) == []
