from src.build_features import USABLE, LEAKAGE, LABEL_SOURCE, RENAME_MAP


def test_no_column_is_both_usable_and_leaking():
    assert set(USABLE).isdisjoint(LEAKAGE)


def test_label_is_never_a_feature():
    assert set(LABEL_SOURCE).isdisjoint(USABLE)


def test_every_kept_column_gets_renamed():
    for col in USABLE + LABEL_SOURCE:
        assert col in RENAME_MAP


def test_renamed_columns_are_unique():
    assert len(set(RENAME_MAP.values())) == len(RENAME_MAP)
