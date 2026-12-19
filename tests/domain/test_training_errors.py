from cvf_core.domain.training_errors import TRAINING_FAILED, classify_training_error

NEWER = "This model needs a newer training component. Update the connector, or try again once the update is out."


def test_an_old_training_component_asked_for_segmentation_gets_a_clear_message():
    assert classify_training_error("ValueError: Unsupported YOLO task type: segment") == NEWER
    assert classify_training_error("unsupported yolo task type: segment") == NEWER


def test_other_errors_keep_their_messages():
    assert "GPU memory" in classify_training_error("CUDA out of memory")
    assert classify_training_error("/secret/path boom") == TRAINING_FAILED
    assert classify_training_error(None) == TRAINING_FAILED
