"""The worker's liveness file drives the container health check."""

import os
import time

from cvf_core.worker import liveness


def test_a_touched_file_is_fresh_and_a_missing_one_is_not_alive(tmp_path, monkeypatch):
    path = tmp_path / "alive"
    monkeypatch.setenv("WORKER_LIVENESS_FILE", str(path))
    assert liveness.age_seconds() is None
    assert liveness.main(["--max-age", "60"]) == 1
    liveness.touch()
    assert liveness.age_seconds() < 5
    assert liveness.main(["--max-age", "60"]) == 0


def test_a_file_nobody_has_touched_for_too_long_means_the_worker_is_stuck(tmp_path, monkeypatch):
    path = tmp_path / "alive"
    monkeypatch.setenv("WORKER_LIVENESS_FILE", str(path))
    liveness.touch()
    old = time.time() - 600
    os.utime(path, (old, old))
    assert liveness.main(["--max-age", "180"]) == 1


def test_touching_never_raises_even_when_the_folder_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKER_LIVENESS_FILE", str(tmp_path / "no" / "such" / "dir" / "alive"))
    liveness.touch()  # must not raise


def test_the_runner_touches_the_file_each_poll_and_each_heartbeat():
    import inspect

    from cvf_core.worker import runner

    assert "touch()" in inspect.getsource(runner.Runner.run_forever)
    assert "touch()" in inspect.getsource(runner.Runner._heartbeat_loop)
