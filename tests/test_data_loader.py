from src.data_loader import generate_sample_data, train_validation_test_split


def test_train_validation_test_split_sizes_sum_to_input():
    df = generate_sample_data(rows=100)
    train_df, validation_df, test_df = train_validation_test_split(df, 0.7, 0.15)
    assert len(train_df) + len(validation_df) + len(test_df) == 100
    assert len(train_df) == 70
    assert len(validation_df) == 15

