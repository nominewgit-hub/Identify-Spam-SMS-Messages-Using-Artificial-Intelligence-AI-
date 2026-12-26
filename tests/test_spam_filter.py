from spam_filter import build_model, clean_text, load_messages


def test_links_money_and_numbers_become_shared_words():
    cleaned = clean_text("WIN £500! Call 09061701461 or visit www.example.com")
    for word in ("moneytoken", "longnumbertoken", "urltoken"):
        assert word in cleaned.split()


def test_messages_are_unique_and_labelled():
    messages, labels = load_messages()
    assert not messages.duplicated().any()
    assert set(labels) == {0, 1}


def test_model_separates_obvious_examples():
    model = build_model().fit(*load_messages())
    spam = "URGENT! You have won a £1000 prize. Call 09061701461 now to claim"
    normal = "Are we still meeting after class today?"
    assert list(model.predict([spam, normal])) == [1, 0]
