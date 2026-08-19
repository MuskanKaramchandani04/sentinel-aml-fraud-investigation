from app.services.policy_retrieval import PolicyRetriever


def test_policy_retrieval_returns_relevant_section():
    results = PolicyRetriever().retrieve("new device new beneficiary high value transfer")
    assert results
    assert "beneficiar" in results[0]["section"].lower() or "device" in results[0]["section"].lower()

