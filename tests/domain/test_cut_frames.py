"""cut_frames: a given list of frames cut from a video in one pass."""

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from cvf_core.domain.training_images import cut_frames  # noqa: E402

FRAMES = 12


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not writer.isOpened():
        pytest.skip("no MJPG writer in this OpenCV build")
    for index in range(FRAMES):
        writer.write(np.full((48, 64, 3), index * 20, dtype=np.uint8))
    writer.release()
    return path


def test_the_wanted_frames_are_cut_by_frame_number(tmp_path, video):
    ticks = []
    written = cut_frames(video, [7, 2, 11], tmp_path / "images", lambda done, total: ticks.append((done, total)))
    assert written == 3
    assert sorted(p.name for p in (tmp_path / "images").iterdir()) == ["000002.jpg", "000007.jpg", "000011.jpg"]
    assert ticks == [(1, 3), (2, 3), (3, 3)]
    image = cv2.imread(str(tmp_path / "images" / "000007.jpg"))
    assert image.shape[:2] == (48, 64) and abs(int(image.mean()) - 140) < 12


def test_it_works_without_a_progress_callback(tmp_path, video):
    assert cut_frames(video, [0], tmp_path / "out") == 1


def test_a_frame_past_the_end_is_named(tmp_path, video):
    with pytest.raises(RuntimeError, match="missing frame indices: 99"):
        cut_frames(video, [1, 99], tmp_path / "out")


def test_missing_ok_leaves_out_the_frames_past_the_end(tmp_path, video):
    ticks = []
    written = cut_frames(video, [1, 99], tmp_path / "out", lambda done, total: ticks.append((done, total)), missing_ok=True)
    assert written == 1
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["000001.jpg"]
    assert ticks == [(1, 2)]


def test_missing_ok_changes_nothing_when_every_frame_is_there(tmp_path, video):
    assert cut_frames(video, [0, FRAMES - 1], tmp_path / "out", missing_ok=True) == 2


def test_missing_ok_still_refuses_a_bad_frame_list(tmp_path, video):
    with pytest.raises(ValueError):
        cut_frames(video, [1, 1], tmp_path / "out", missing_ok=True)
    assert not (tmp_path / "out").exists()


def test_a_video_that_cannot_be_opened(tmp_path):
    with pytest.raises(RuntimeError, match="Could not open"):
        cut_frames(tmp_path / "nope.avi", [0], tmp_path / "out")


@pytest.mark.parametrize("frames", [[], [-1], [True], [1.5], ["1"], [1, 1], None, (1, 2)])
def test_a_bad_frame_list_is_refused(tmp_path, video, frames):
    with pytest.raises(ValueError):
        cut_frames(video, frames, tmp_path / "out")
    assert not (tmp_path / "out").exists()
