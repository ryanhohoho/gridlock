import cv2
import numpy as np
import pytest

from gridlock import chamber, sources

FR = chamber.CHAMBERS["fuchs-rosenthal"]


def test_sim_source_reports_truth():
    src = sources.SimSource(FR, seed=3)
    frames = [src.read() for _ in range(5)]
    assert frames[0].shape == (512, 640, 3) and frames[0].dtype == np.uint8
    x, y = src.truth
    assert 0 <= x < FR.width_um and 0 <= y < FR.height_um


def test_sim_source_follows_the_keys():
    src = sources.SimSource(FR, seed=3, drive=True, start=(1000.0, 1000.0))
    src.read()
    assert src.truth == (1000.0, 1000.0)
    src.move(50, 0)
    for _ in range(20):
        src.read()
    x, y = src.truth
    assert 1100 < x < 1200 and y == 1000.0


def test_sim_source_keeps_going_past_a_chunk():
    src = sources.SimSource(FR, seed=1)
    src.CHUNK = 4
    for _ in range(10):
        src.read()
    assert src.chunks == 3


def test_video_source(tmp_path):
    path = str(tmp_path / "clip.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (320, 240))
    for i in range(6):
        w.write(np.full((240, 320, 3), i * 40, np.uint8))
    w.release()
    src = sources.VideoSource(path)
    assert src.fps == pytest.approx(12.0)
    got = []
    while (f := src.read()) is not None:
        got.append(f)
    src.close()
    assert len(got) == 6


def test_missing_video_is_a_plain_error(tmp_path):
    with pytest.raises(sources.SourceError, match="Could not open"):
        sources.VideoSource(str(tmp_path / "nope.mp4"))


def test_analysis_size():
    assert sources.analysis_size((1024, 1280, 3)) == (640, 512)
    assert sources.analysis_size((1080, 1920, 3)) == (640, 360)
    assert sources.analysis_size((481, 641)) == (640, 480)
    gray = sources.to_analysis(np.zeros((1024, 1280, 3), np.uint8), (640, 512))
    assert gray.shape == (512, 640)
