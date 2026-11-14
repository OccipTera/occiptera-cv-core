"""Sanitization: allowlist filtering, secret/PII redaction, error categories.

Fixtures are realistic leakage scenarios — the prompt's strict requirement
is that these never reach an event.
"""

import pytest

from common_logging.logger import error_category_for
from common_logging.sanitize import (
    ERROR_CATEGORIES,
    SanitizationStats,
    allowed_metadata_keys,
    filter_metadata,
    redact,
    sanitize_event_fields,
)

AZURE_CS = (
    "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
    "BlobEndpoint=http://azurite:10000/devstoreaccount1;"
)


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def test_redacts_azure_connection_string():
    out = redact(f"Connecting with {AZURE_CS}")
    assert "Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1" not in out
    assert "AccountKey=" not in out
    assert "[REDACTED:azure_connection_string]" in out


def test_redacts_bearer_token():
    out = redact("header was Authorization: Bearer eyAbCdEfGh1234567890.x_y")
    assert "eyAbCdEfGh1234567890" not in out
    assert "[REDACTED:authorization_header]" in out


def test_redacts_jwt():
    jwt = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    out = redact(f"token {jwt} expired")
    assert jwt not in out
    assert "[REDACTED:jwt]" in out


def test_redacts_password_and_secret_assignments():
    assert "[REDACTED:connection_string_kv]" in redact("password=hunter2")
    assert "[REDACTED:connection_string_kv]" in redact("client_secret=abc123xyz")
    assert "[REDACTED:connection_string_kv]" in redact("connection_string=Server=db;User Id=sa")


def test_redacts_email():
    out = redact("contact madusanka@example.com for details")
    assert "madusanka@example.com" not in out
    assert "[REDACTED:email]" in out


def test_redacts_high_entropy_token():
    token = "a" * 48
    out = redact(f"key={token}")
    assert token not in out
    assert "[REDACTED:high_entropy_token]" in out


def test_redaction_counts_recorded():
    stats = SanitizationStats()
    redact("Bearer abc.def.ghi and x@y.com", stats)
    assert stats.redactions >= 2


def test_redact_leaves_clean_text_untouched():
    assert redact("Tracking job started") == "Tracking job started"
    assert redact("") == ""


def test_redacts_worker_stdout_style_line():
    # Untrusted worker output: a traceback-ish line leaking a connection string.
    line = "Error: azure.core.exceptions.HttpResponseError: conn DefaultEndpointsProtocol=https;AccountName=prod;AccountKey=Zm9vYmFyYmF6MTIzNDU2Nzg5MA==;BlobEndpoint=https://prod.blob.core.windows.net"
    out = redact(line)
    assert "Zm9vYmFyYmF6MTIzNDU2Nzg5MA==" not in out


# ---------------------------------------------------------------------------
# Allowlist
# ---------------------------------------------------------------------------


def test_allowlist_drops_unknown_keys_and_counts():
    stats = SanitizationStats()
    out = filter_metadata("job.started", {"model_id": "base_plus", "secret_field": "x"}, stats)
    assert out == {"model_id": "base_plus"}
    assert stats.dropped_keys == 1


def test_common_keys_allowed_everywhere():
    stats = SanitizationStats()
    out = filter_metadata("job.started", {"run_id": "r1", "error_category": "unknown"}, stats)
    assert out == {"run_id": "r1", "error_category": "unknown"}
    assert stats.dropped_keys == 0


def test_progress_metadata_allowlist():
    allowed = allowed_metadata_keys("tracking.progress")
    assert {"percent", "current_frame", "total_frames", "frames_per_second", "eta_seconds"} <= allowed


def test_full_pipeline_message_and_metadata():
    stats = SanitizationStats()
    message, metadata = sanitize_event_fields(
        "tracking.failed",
        f"worker died with Bearer tok1234567890ab",
        {"error_category": "worker_crash", "stack": "should be dropped"},
        stats,
    )
    assert "tok1234567890ab" not in message
    assert metadata == {"error_category": "worker_crash"}
    assert stats.dropped_keys == 1
    assert stats.redactions >= 1


# ---------------------------------------------------------------------------
# Error categories
# ---------------------------------------------------------------------------


def test_error_categories_stable_enum():
    assert "worker_crash" in ERROR_CATEGORIES
    assert "blob_error" in ERROR_CATEGORIES


def test_error_category_mapping():
    assert error_category_for(FileNotFoundError("x")) == "video_error"
    assert error_category_for(TimeoutError()) == "worker_timeout"
    assert error_category_for(ValueError("bad")) == "invalid_request"
    assert error_category_for(RuntimeError("boom")) == "unknown"


def test_azure_exception_maps_to_storage_category():
    class FakeAzureError(Exception):
        __module__ = "azure.core.exceptions"

    assert error_category_for(FakeAzureError()) == "table_error"
