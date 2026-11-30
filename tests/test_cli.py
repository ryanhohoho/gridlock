from gridlock import __main__ as cli
from gridlock import bench, chamber, session

FR = chamber.CHAMBERS["fuchs-rosenthal"]


def test_plan_prints_a_repeatable_list(capsys):
    assert cli.main(["plan", "--squares", "5", "--seed", "12"]) == 0
    first = capsys.readouterr().out
    cli.main(["plan", "--squares", "5", "--seed", "12"])
    assert capsys.readouterr().out == first
    assert "seed 12" in first and len(first.strip().splitlines()) == 6


def test_field_plan_needs_a_size(capsys):
    assert cli.main(["plan", "--fields", "5"]) == 1
    assert "--field-um" in capsys.readouterr().err
    assert cli.main(["plan", "--fields", "3", "--field-um", "450", "--seed", "1"]) == 0
    assert "x " in capsys.readouterr().out


def test_custom_chamber_needs_its_sizes(capsys):
    assert cli.main(["plan", "--chamber", "custom", "--squares", "2"]) == 1
    assert "--pitch-um" in capsys.readouterr().err


def test_report_on_a_saved_session(tmp_path, capsys):
    s = session.Session(FR, str(tmp_path / "s"))
    s.add(100, 100)
    s.toggle_square(0, 0)
    assert cli.main(["report", str(tmp_path / "s")]) == 0
    out = capsys.readouterr().out
    assert "1 squares counted" in out and "per mL" in out
    assert cli.main(["report", str(tmp_path)]) == 1


def test_field_size():
    assert cli.field_size("450") == (450.0, 450.0)
    assert cli.field_size("450x300") == (450.0, 300.0)


def test_bench_short_run():
    r = bench.run(FR, frames=60, seed=2, slews=False)
    s = r.summary()
    assert s["median_um"] < 3 and r.lost == 0
    assert r.estimate.shape == (60, 2)
