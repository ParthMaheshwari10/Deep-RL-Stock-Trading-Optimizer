import pytest

from src.data_loader import generate_sample_data
from src.walk_forward import create_walk_forward_splits


def test_create_walk_forward_splits_respects_window_sizes():
    df = generate_sample_data(rows=120)
    splits = create_walk_forward_splits(
        df,
        train_size=50,
        validation_size=10,
        test_size=20,
        step_size=20,
        max_folds=2,
    )

    assert len(splits) == 2
    assert len(splits[0]["train"]) == 50
    assert len(splits[0]["validation"]) == 10
    assert len(splits[0]["test"]) == 20
    assert splits[1]["train_start"] == df.index[20]


def test_create_walk_forward_splits_rejects_short_data():
    df = generate_sample_data(rows=50)
    with pytest.raises(ValueError):
        create_walk_forward_splits(
            df,
            train_size=40,
            validation_size=10,
            test_size=10,
            step_size=10,
        )
