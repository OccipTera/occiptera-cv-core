"""The workload descriptors: the one declaration every offloadable workload is made of.

Covers the rules of the descriptor contract: every JobKind has exactly one descriptor
and the reverse, what an offloadable kind must declare, what a cloud-only kind must
not declare, and that a typo in the file fails loudly.
"""

import textwrap

import pytest

from cvf_core.domain import workloads
from cvf_core.domain.workloads import (
    WORKLOADS_PATH,
    descriptor,
    load_workloads,
    offloadable,
    parse_workloads,
    visible_offloadable,
)
from cvf_core.queue.messages import QUEUE_FOR_KIND, JobKind


def test_every_job_kind_has_a_descriptor_and_the_reverse():
    all_kinds = set(JobKind)
    assert set(load_workloads()) == all_kinds
    for kind in all_kinds:
        assert descriptor(kind).kind is kind
        assert descriptor(kind.value).kind is kind


def test_the_offloadable_kinds_are_tracking_reanchor_training_export_evaluate_and_predict():
    assert {kind for kind, d in load_workloads().items() if d.offloadable} == {
        JobKind.TRACKING_RUN,
        JobKind.REANCHOR_RUN,
        JobKind.TRAINING_RUN,
        JobKind.MODEL_EXPORT,
        JobKind.MODEL_EVALUATE,
        JobKind.MODEL_PREDICT,
        JobKind.COMPUTE_SELFTEST,
    }


def test_a_kind_without_machine_is_never_offloadable():
    for kind in (JobKind.MEDIA_PROBE, JobKind.MEDIA_PLAYBACK, JobKind.QUALITY_RUN, JobKind.DATASET_PREPARE, JobKind.DATASET_EXPORT, JobKind.DATASET_HEALTH):
        assert not offloadable(kind)
        assert "machine" not in descriptor(kind).targets


def test_a_machine_only_kind_has_no_queue_entry():
    d = descriptor(JobKind.COMPUTE_SELFTEST)
    assert d.targets == ("machine",)
    assert JobKind.COMPUTE_SELFTEST not in QUEUE_FOR_KIND


def test_every_cloud_kind_has_a_queue_entry():
    for kind, d in load_workloads().items():
        if "cloud" in d.targets:
            assert kind in QUEUE_FOR_KIND


def test_an_offloadable_kind_declares_resources_artifacts_limits_and_min_connector():
    for kind, d in load_workloads().items():
        if not d.offloadable:
            continue
        assert d.resources is not None
        assert d.artifacts is not None and (d.artifacts.read or d.artifacts.write)
        assert d.max_runtime_minutes is not None and d.max_runtime_minutes > 0
        assert d.cancel_grace_seconds is not None and d.cancel_grace_seconds >= 0
        assert d.min_connector is not None


def test_a_cloud_only_kind_declares_no_machine_fields():
    for kind, d in load_workloads().items():
        if d.offloadable:
            continue
        assert d.resources is None
        assert d.artifacts is None
        assert d.priority is None
        assert d.max_runtime_minutes is None
        assert d.min_connector is None


def test_the_canary_is_hidden_from_the_picker():
    assert not descriptor(JobKind.COMPUTE_SELFTEST).visible
    assert visible_offloadable() == (
        JobKind.TRACKING_RUN,
        JobKind.REANCHOR_RUN,
        JobKind.TRAINING_RUN,
        JobKind.MODEL_EXPORT,
        JobKind.MODEL_EVALUATE,
        JobKind.MODEL_PREDICT,
    )


def test_the_tracking_descriptor_matches_its_declaration():
    d = descriptor(JobKind.TRACKING_RUN)
    assert d.runtime == "tracking"
    assert d.targets == ("cloud", "machine")
    assert d.resources == workloads.Resources(1, 6000, "7.5", 8000, 20)
    assert d.priority == 5
    assert d.max_runtime_minutes == 240
    assert d.cancel_grace_seconds == 60
    assert d.min_connector == "0.1.0"
    assert d.machine_default is True
    assert d.artifacts.read == (
        workloads.ArtifactRule("videos", blob="{video_key}"),
        workloads.ArtifactRule("datasets", prefix="{job_id}/"),
    )
    assert d.artifacts.write == (workloads.ArtifactRule("datasets", prefix="{job_id}/"),)


def test_an_offloadable_kind_missing_a_required_field_is_refused():
    text = textwrap.dedent("""
        version: 1
        workloads:
          tracking.run:
            runtime: tracking
            targets: [cloud, machine]
            priority: 5
            max_runtime_minutes: 240
            min_connector: "0.1.0"
            artifacts: {read: [], write: [{container: datasets, prefix: "{job_id}/"}]}
          reanchor.run: {runtime: tracking, targets: [cloud, machine], priority: 1, max_runtime_minutes: 30,
                        cancel_grace_seconds: 30, min_connector: "0.1.0",
                        artifacts: {read: [], write: []}}
          training.run: {runtime: training, targets: [cloud, machine], priority: 5, max_runtime_minutes: 720,
                        cancel_grace_seconds: 120, min_connector: "0.1.0",
                        artifacts: {read: [], write: []}}
          compute.selftest: {runtime: tracking, targets: [machine], priority: 0, max_runtime_minutes: 5,
                            cancel_grace_seconds: 10, min_connector: "0.1.0",
                            artifacts: {read: [], write: []}}
          media.playback: {runtime: media, targets: [cloud]}
          media.probe: {runtime: media, targets: [cloud]}
          quality.run: {runtime: media, targets: [cloud]}
          dataset.prepare: {runtime: media, targets: [cloud]}
          dataset.export: {runtime: media, targets: [cloud]}
          model.export: {runtime: training, targets: [cloud]}
          model.evaluate: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "evaluate/{run_id}/"}]}}
          model.predict: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "predict/{run_id}/"}]}}
          dataset.health: {runtime: media, targets: [cloud]}
    """)
    with pytest.raises(ValueError, match="must declare \\['resources'\\]"):
        parse_workloads(text)


def test_a_cloud_only_kind_with_resources_is_refused():
    text = textwrap.dedent("""
        version: 1
        workloads:
          tracking.run: {runtime: tracking, targets: [cloud, machine], priority: 5, max_runtime_minutes: 240,
                        cancel_grace_seconds: 60, min_connector: "0.1.0",
                        resources: {gpus: 1, min_vram_mb: 6000, min_compute_capability: "7.0",
                                    min_ram_mb: 8000, scratch_gb: 20},
                        artifacts: {read: [], write: []}}
          reanchor.run: {runtime: tracking, targets: [cloud, machine], priority: 1, max_runtime_minutes: 30,
                        cancel_grace_seconds: 30, min_connector: "0.1.0",
                        resources: {gpus: 1, min_vram_mb: 6000, min_compute_capability: "7.0",
                                    min_ram_mb: 8000, scratch_gb: 10},
                        artifacts: {read: [], write: []}}
          training.run: {runtime: training, targets: [cloud, machine], priority: 5, max_runtime_minutes: 720,
                        cancel_grace_seconds: 120, min_connector: "0.1.0",
                        resources: {gpus: 1, min_vram_mb: 8000, min_compute_capability: "7.0",
                                    min_ram_mb: 16000, scratch_gb: 30},
                        artifacts: {read: [], write: []}}
          compute.selftest: {runtime: tracking, targets: [machine], priority: 0, max_runtime_minutes: 5,
                            cancel_grace_seconds: 10, min_connector: "0.1.0",
                            resources: {gpus: 1, min_vram_mb: 1000, min_compute_capability: "7.0",
                                        min_ram_mb: 2000, scratch_gb: 1},
                            artifacts: {read: [], write: []}}
          media.playback: {runtime: media, targets: [cloud]}
          media.probe: {runtime: media, targets: [cloud],
                       resources: {gpus: 0, min_vram_mb: 0, min_compute_capability: "0.0",
                                   min_ram_mb: 1000, scratch_gb: 1}}
          quality.run: {runtime: media, targets: [cloud]}
          dataset.prepare: {runtime: media, targets: [cloud]}
          dataset.export: {runtime: media, targets: [cloud]}
          model.export: {runtime: training, targets: [cloud]}
          model.evaluate: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "evaluate/{run_id}/"}]}}
          model.predict: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "predict/{run_id}/"}]}}
          dataset.health: {runtime: media, targets: [cloud]}
    """)
    with pytest.raises(ValueError, match="must not declare \\['resources'\\]"):
        parse_workloads(text)


def test_an_unknown_key_is_rejected():
    text = textwrap.dedent("""
        version: 1
        workloads:
          tracking.run: {runtime: tracking, targets: [cloud], priority: 5, gpu: 1}
          reanchor.run: {runtime: tracking, targets: [cloud], priority: 1}
          training.run: {runtime: training, targets: [cloud], priority: 5}
          compute.selftest: {runtime: tracking, targets: [machine], priority: 0, max_runtime_minutes: 5,
                            cancel_grace_seconds: 10, min_connector: "0.1.0",
                            artifacts: {read: [], write: []}}
          media.playback: {runtime: media, targets: [cloud]}
          media.probe: {runtime: media, targets: [cloud]}
          quality.run: {runtime: media, targets: [cloud]}
          dataset.prepare: {runtime: media, targets: [cloud]}
          dataset.export: {runtime: media, targets: [cloud]}
          model.export: {runtime: training, targets: [cloud]}
          model.evaluate: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "evaluate/{run_id}/"}]}}
          model.predict: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "predict/{run_id}/"}]}}
          dataset.health: {runtime: media, targets: [cloud]}
    """)
    with pytest.raises(ValueError, match="unknown keys"):
        parse_workloads(text)


def test_a_kind_without_a_descriptor_is_refused():
    text = textwrap.dedent("""
        version: 1
        workloads:
          tracking.run: {runtime: tracking, targets: [cloud]}
          reanchor.run: {runtime: tracking, targets: [cloud]}
          training.run: {runtime: training, targets: [cloud]}
          compute.selftest: {runtime: tracking, targets: [machine], priority: 0, max_runtime_minutes: 5,
                            cancel_grace_seconds: 10, min_connector: "0.1.0",
                            resources: {gpus: 1, min_vram_mb: 1000, min_compute_capability: "7.0",
                                        min_ram_mb: 2000, scratch_gb: 1},
                            artifacts: {read: [], write: [{container: requests, prefix: "selftest/{run_id}/"}]}}
          media.playback: {runtime: media, targets: [cloud]}
          media.probe: {runtime: media, targets: [cloud]}
          quality.run: {runtime: media, targets: [cloud]}
          dataset.export: {runtime: media, targets: [cloud]}
          model.export: {runtime: training, targets: [cloud]}
          model.evaluate: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "evaluate/{run_id}/"}]}}
          model.predict: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "predict/{run_id}/"}]}}
          dataset.health: {runtime: media, targets: [cloud]}
    """)
    with pytest.raises(ValueError, match="dataset.prepare"):
        parse_workloads(text)


def test_a_machine_only_kind_with_a_queue_entry_is_refused(monkeypatch):
    # compute.selftest is the canary: it never goes on a queue. Simulate a queue entry
    # for it and prove the validator refuses the file.
    monkeypatch.setitem(workloads.QUEUE_FOR_KIND, JobKind.COMPUTE_SELFTEST, "jobs-selftest")
    text = textwrap.dedent("""
        version: 1
        workloads:
          tracking.run: {runtime: tracking, targets: [cloud]}
          reanchor.run: {runtime: tracking, targets: [cloud]}
          training.run: {runtime: training, targets: [cloud]}
          compute.selftest: {runtime: tracking, targets: [machine], priority: 0, max_runtime_minutes: 5,
                            cancel_grace_seconds: 10, min_connector: "0.1.0",
                            resources: {gpus: 1, min_vram_mb: 1000, min_compute_capability: "7.0",
                                        min_ram_mb: 2000, scratch_gb: 1},
                            artifacts: {read: [], write: [{container: requests, prefix: "selftest/{run_id}/"}]}}
          media.playback: {runtime: media, targets: [cloud]}
          media.probe: {runtime: media, targets: [cloud]}
          quality.run: {runtime: media, targets: [cloud]}
          dataset.prepare: {runtime: media, targets: [cloud]}
          dataset.export: {runtime: media, targets: [cloud]}
          model.export: {runtime: training, targets: [cloud]}
          model.evaluate: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "evaluate/{run_id}/"}]}}
          model.predict: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "predict/{run_id}/"}]}}
          dataset.health: {runtime: media, targets: [cloud]}
    """)
    with pytest.raises(ValueError, match="never runs in the cloud but has a queue entry"):
        parse_workloads(text)


def test_a_prefix_template_must_end_in_a_slash():
    text = textwrap.dedent("""
        version: 1
        workloads:
          tracking.run: {runtime: tracking, targets: [cloud, machine], priority: 5, max_runtime_minutes: 240,
                        cancel_grace_seconds: 60, min_connector: "0.1.0",
                        resources: {gpus: 1, min_vram_mb: 6000, min_compute_capability: "7.0",
                                    min_ram_mb: 8000, scratch_gb: 20},
                        artifacts: {read: [], write: [{container: datasets, prefix: "{job_id}"}]}}
          reanchor.run: {runtime: tracking, targets: [cloud, machine], priority: 1, max_runtime_minutes: 30,
                        cancel_grace_seconds: 30, min_connector: "0.1.0",
                        resources: {gpus: 1, min_vram_mb: 6000, min_compute_capability: "7.0",
                                    min_ram_mb: 8000, scratch_gb: 10},
                        artifacts: {read: [], write: []}}
          training.run: {runtime: training, targets: [cloud, machine], priority: 5, max_runtime_minutes: 720,
                        cancel_grace_seconds: 120, min_connector: "0.1.0",
                        resources: {gpus: 1, min_vram_mb: 8000, min_compute_capability: "7.0",
                                    min_ram_mb: 16000, scratch_gb: 30},
                        artifacts: {read: [], write: []}}
          compute.selftest: {runtime: tracking, targets: [machine], priority: 0, max_runtime_minutes: 5,
                            cancel_grace_seconds: 10, min_connector: "0.1.0",
                            resources: {gpus: 1, min_vram_mb: 1000, min_compute_capability: "7.0",
                                        min_ram_mb: 2000, scratch_gb: 1},
                            artifacts: {read: [], write: []}}
          media.playback: {runtime: media, targets: [cloud]}
          media.probe: {runtime: media, targets: [cloud]}
          quality.run: {runtime: media, targets: [cloud]}
          dataset.prepare: {runtime: media, targets: [cloud]}
          dataset.export: {runtime: media, targets: [cloud]}
          model.export: {runtime: training, targets: [cloud]}
          model.evaluate: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "evaluate/{run_id}/"}]}}
          model.predict: {runtime: training, targets: [machine], priority: 3, max_runtime_minutes: 20,
                          cancel_grace_seconds: 30, min_connector: "0.1.0",
                          resources: {gpus: 1, min_vram_mb: 2000, min_compute_capability: "7.0",
                                      min_ram_mb: 8000, scratch_gb: 10},
                          artifacts: {read: [], write: [{container: requests, prefix: "predict/{run_id}/"}]}}
          dataset.health: {runtime: media, targets: [cloud]}
    """)
    with pytest.raises(ValueError, match="end in '/'"):
        parse_workloads(text)


def test_the_shipped_file_is_valid_and_cached():
    parsed = parse_workloads(WORKLOADS_PATH.read_text(encoding="utf-8"))
    assert parsed == load_workloads()
    assert load_workloads() is load_workloads()


def test_dataset_health_runs_on_the_media_queue_in_the_cloud_only():
    assert JobKind.DATASET_HEALTH.value == "dataset.health"
    assert QUEUE_FOR_KIND[JobKind.DATASET_HEALTH] == "jobs-media"
    d = descriptor(JobKind.DATASET_HEALTH)
    assert d.runtime == "media" and d.targets == ("cloud",)
    assert not offloadable(JobKind.DATASET_HEALTH)
