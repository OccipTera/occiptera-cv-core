import pytest

from cvf_core.domain.state_machine import Event, InvalidTransition, RunState, apply


def test_retarget_keeps_a_queued_run_queued() -> None:
    assert apply(RunState.QUEUED, Event.RETARGET) is RunState.QUEUED


@pytest.mark.parametrize("state", [s for s in RunState if s is not RunState.QUEUED])
def test_retarget_is_refused_in_every_other_state(state: RunState) -> None:
    with pytest.raises(InvalidTransition):
        apply(state, Event.RETARGET)


def test_release_puts_a_starting_run_back_in_line() -> None:
    assert apply(RunState.STARTING, Event.RELEASE) is RunState.QUEUED


@pytest.mark.parametrize("state", [s for s in RunState if s is not RunState.STARTING])
def test_release_is_refused_unless_the_run_is_starting(state: RunState) -> None:
    with pytest.raises(InvalidTransition):
        apply(state, Event.RELEASE)
