import pytest

from gridlock import chamber


def test_fuchs_rosenthal_square_volume():
    fr = chamber.CHAMBERS["fuchs-rosenthal"]
    # 0.25 x 0.25 x 0.2 mm = 0.0125 uL
    assert fr.square_ml == pytest.approx(0.0125e-3)
    assert fr.width_um == 4000


def test_sedgewick_rafter_holds_one_ml():
    sr = chamber.CHAMBERS["sedgewick-rafter"]
    assert sr.square_ml * sr.cols * sr.rows == pytest.approx(1.0)


def test_labels_round_trip():
    sr = chamber.CHAMBERS["sedgewick-rafter"]
    for col, row in [(0, 0), (11, 2), (49, 19)]:
        assert sr.parse(sr.label(col, row)) == (col, row)
    assert sr.label(11, 2) == "C12"
    assert sr.label(50, 0) is None


def test_row_letters_past_z():
    assert chamber.row_letters(25) == "Z"
    assert chamber.row_letters(26) == "AA"
    assert chamber.row_letters(27) == "AB"


def test_bad_labels():
    fr = chamber.CHAMBERS["fuchs-rosenthal"]
    for bad in ["12", "C", "C1x", "Q1", "A17"]:
        with pytest.raises(ValueError):
            fr.parse(bad)


def test_custom_needs_every_size():
    with pytest.raises(ValueError, match="custom chamber"):
        chamber.get("custom", pitch_um=100)
    c = chamber.get("custom", pitch_um=100, depth_um=100, cols=10, rows=10)
    assert c.square_ml == pytest.approx(1e-6)
