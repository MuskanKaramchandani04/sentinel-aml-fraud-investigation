from app.data.generator import generate_transactions


def test_generator_is_reproducible_and_contains_fraud():
    first = generate_transactions(1000, seed=7)
    second = generate_transactions(1000, seed=7)
    assert first["transaction_id"].tolist() == second["transaction_id"].tolist()
    assert first["label"].sum() > 0
    assert first["amount"].min() > 0

