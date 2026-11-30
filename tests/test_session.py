import csv
import os

import pytest

from gridlock import chamber, session

FR = chamber.CHAMBERS["fuchs-rosenthal"]


def new(tmp_path, **kw):
    return session.Session(FR, str(tmp_path / "s"), **kw)


def test_marks_dedupe_and_undo(tmp_path):
    s = new(tmp_path)
    assert s.add(100, 100) is not None
    assert s.add(103, 101) is None          # same cell clicked twice
    assert s.add(130, 100) is not None
    assert s.add(-5, 10) is None            # outside the ruled area
    assert len(s.marks) == 2
    assert s.undo().x_um == 130
    assert s.remove_near(105, 98).x_um == 100
    assert s.remove_near(105, 98) is None


def test_same_spot_different_kinds(tmp_path):
    s = new(tmp_path, kinds=("ciliate", "flagellate"))
    assert s.add(100, 100, "ciliate")
    assert s.add(100, 100, "flagellate")
    with pytest.raises(ValueError, match="unknown kind"):
        s.add(50, 50, "diatom")


def test_top_left_rule(tmp_path):
    s = new(tmp_path)
    # just left of the line between columns 0 and 1, touching it, counts for column 1
    assert s.square_of(249.0, 100) == (1, 0)
    assert s.square_of(251.0, 100) == (1, 0)
    assert s.square_of(240.0, 100) == (0, 0)
    assert s.square_of(100, 249.0) == (0, 1)


def test_counts_only_done_squares(tmp_path):
    s = new(tmp_path)
    for x in (50, 100, 150):
        s.add(x, 50)
    s.add(300, 50)
    assert s.counts() == {}
    s.toggle_square(0, 0)
    assert s.counts() == {"A1": 3}
    s.toggle_square(1, 0)
    assert s.counts() == {"A1": 3, "A2": 1}
    assert s.toggle_square(1, 0) is False
    assert s.volume_ml() == pytest.approx(FR.square_ml)


def test_field_counting(tmp_path):
    s = new(tmp_path, field_um=(450, 450))
    s.add(1000, 1000)
    s.add(1220, 1000)       # inside, right edge at 1225
    s.add(1226, 1000)       # outside
    s.finish_field(1000, 1000, "field 1")
    assert s.counts() == {"field 1": 2}
    assert s.unit_ml() == pytest.approx(450 * 450 * 200 / 1e12)


def test_report_numbers(tmp_path):
    s = new(tmp_path)
    for col in range(4):
        s.toggle_square(col, 0)
        for i in range(5):
            s.add(col * 250 + 20 + i * 30, 100)
    row = s.report()[0]
    assert row["count"] == 20
    assert row["per_ml"] == pytest.approx(20 / (4 * FR.square_ml))
    assert row["low"] < row["per_ml"] < row["high"]
    assert row["dispersion"] == pytest.approx(0.0)
    text = s.save_report()
    assert "4 squares counted" in text and "95% CI" in text
    assert os.path.exists(tmp_path / "s" / "report.txt")


def test_clumping_is_flagged(tmp_path):
    s = new(tmp_path)
    for col in range(8):
        s.toggle_square(col, 0)
    for i in range(20):
        s.add(10 + i * 11, 30)
        s.add(760 + i * 11, 30)
    assert "clumped" in s.report_text()


def test_reopen_carries_on(tmp_path):
    s = new(tmp_path, kinds=("a", "b"), seed=7)
    s.add(10, 10, "a")
    s.add(20, 20, "b")
    s.toggle_square(0, 0)
    s.add_capture("capture-0001.png", 125, 125, "A1", 0.9, True)
    again = new(tmp_path, kinds=("a",))
    assert [m.kind for m in again.marks] == ["a", "b"]
    assert again.kinds == ["a", "b"]
    assert again.done == ["A1"]
    assert again.captures[0].locked is True
    assert again.next_capture_name() == "capture-0002.png"
    assert again.add(40, 40, "a").id == 3


def test_reopen_with_another_chamber_is_refused(tmp_path):
    new(tmp_path).add(10, 10)
    with pytest.raises(ValueError, match="Pick another folder"):
        session.Session(chamber.CHAMBERS["sedgewick-rafter"], str(tmp_path / "s"))


def test_files_are_plain_csv(tmp_path):
    s = new(tmp_path)
    s.add(10, 10)
    with open(tmp_path / "s" / "marks.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["kind"] == "cell" and float(rows[0]["x_um"]) == 10
    assert not any(n.endswith(".tmp") for n in os.listdir(tmp_path / "s"))


def test_open_folder_rebuilds_the_session(tmp_path):
    custom = chamber.get("custom", pitch_um=100, depth_um=100, cols=10, rows=10)
    s = session.Session(custom, str(tmp_path / "c"), kinds=("x", "y"), field_um=(50, 50), seed=3)
    s.add(40, 40, "y")
    s.finish_field(40, 40, "field 1")
    again = session.open_folder(str(tmp_path / "c"))
    assert again.chamber.pitch_um == 100 and again.chamber.cols == 10
    assert again.field_um == (50, 50) and again.seed == 3
    assert again.counts() == {"field 1": 1}
    with pytest.raises(ValueError, match="not a gridlock session"):
        session.open_folder(str(tmp_path))


def test_open_folder_keeps_the_triple_lines(tmp_path):
    new(tmp_path).add(10, 10)
    assert session.open_folder(str(tmp_path / "s")).chamber == FR


def test_report_before_any_square_is_done(tmp_path):
    s = new(tmp_path)
    s.add(10, 10)
    s.add(300, 10)
    row = s.report()[0]
    assert row["count"] == 0 and row["marked"] == 2
    assert "2 marked, no squares finished yet" in s.report_text()
