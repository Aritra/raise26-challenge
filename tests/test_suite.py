import pytest

from raise26_challenge import suite


def _row(level, placement, steps):
    return dict(level=level, placement=placement, compactness=placement, steps=steps,
                efficiency=10.0, smoothness=0.01, penalty=0.0)


def test_summary_per_level_and_level_weighted():
    rows = [_row(1, 1.0, 1000), _row(1, 0.0, 3000), _row(2, 0.5, 5000), _row(3, 0.2, 8000)]
    s = suite.summarise(rows)
    assert s["L1"]["n"] == 2 and s["L1"]["placement"] == 0.5 and s["L1"]["steps"] == 2000
    assert s["weighted"]["placement"] == pytest.approx(0.2 * 0.5 + 0.3 * 0.5 + 0.5 * 0.2)
    s3 = suite.summarise([_row(3, 0.4, 1)])                      # missing levels: renormalised
    assert s3["weighted"]["placement"] == pytest.approx(0.4)
    assert "placement" in suite.format_summary(s)


def test_practice_set_mirrors_the_evaluation_mix():
    lv = [sc["level"] for sc in suite.PRACTICE_60]
    assert len(lv) == 60 and lv.count(1) == 12 and lv.count(2) == 12 and lv.count(3) == 36
