from urdutok.eval.urblimp import UrBLiMPItem, load, score

FIXTURE = "tests/fixtures/urblimp_sample.jsonl"


def test_score_uses_good_minus_bad():
    items = load(FIXTURE)
    acc = score(lambda s: -len(s), items)
    assert 0.0 <= acc["overall"] <= 1.0
    assert set(acc) >= {"overall", items[0].phenomenon}


def test_load_returns_real_urdu_pairs():
    items = load(FIXTURE)
    assert items and all(isinstance(item, UrBLiMPItem) for item in items)
    assert len({item.phenomenon for item in items}) > 1
    for item in items:
        assert item.good != item.bad
        assert any("\u0600" <= ch <= "\u06ff" for ch in item.good)
        assert any("\u0600" <= ch <= "\u06ff" for ch in item.bad)


def test_score_reports_every_phenomenon_and_counts_strict_win():
    items = load(FIXTURE)
    perfect = score(lambda s: 1.0 if s in {i.good for i in items} else 0.0, items)
    assert perfect["overall"] == 1.0
    assert set(perfect) == {"overall"} | {item.phenomenon for item in items}
    assert all(value == 1.0 for value in perfect.values())

    tied = score(lambda s: 0.0, items)
    assert tied["overall"] == 0.0
