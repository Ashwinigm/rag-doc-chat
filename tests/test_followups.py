from app.prompts import HISTORY_TURNS, build_rewrite_messages, clean_rewrite


def test_rewrite_prompt_contains_recent_history_and_follow_up():
    history = [
        {"role": "user", "content": "What is the meal limit for domestic travel?"},
        {"role": "assistant", "content": "It is $75 per day [1]."},
    ]
    system, user = build_rewrite_messages("what about international?", history)
    assert "standalone" in system["content"]
    assert "User: What is the meal limit for domestic travel?" in user["content"]
    assert "Assistant: It is $75 per day [1]." in user["content"]
    assert user["content"].endswith("Follow-up question: what about international?")


def test_rewrite_prompt_keeps_only_recent_turns_and_trims_answers():
    history = []
    for i in range(HISTORY_TURNS + 2):
        history += [{"role": "user", "content": f"question {i}"},
                    {"role": "assistant", "content": "x" * 2000}]
    body = build_rewrite_messages("and then?", history)[1]["content"]
    assert "question 0" not in body and "question 1" not in body
    assert f"question {HISTORY_TURNS + 1}" in body
    assert "x" * 501 not in body


def test_clean_rewrite():
    assert clean_rewrite('  "What is the international meal limit?" ', "q") == "What is the international meal limit?"
    assert clean_rewrite("Standalone question: What is X?", "q") == "What is X?"
    assert clean_rewrite("   ", "original?") == "original?"
