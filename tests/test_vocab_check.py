import time

from inference.vocab_check import VocabChecker

V = {"where", "toilet", "towel", "hello", "doctor", "pain"}


def test_phrase_prior_flips_a_close_call_but_not_a_clear_one() -> None:
    vc = VocabChecker(V, phrases=["where | toilet"])
    assert vc.check([("where", 0.9)]).word == "where"
    c = vc.check([("towel", 0.45), ("toilet", 0.40)])  # close call: context decides
    assert c.label == "toilet" and c.changed
    vc.reset()
    vc.check([("where", 0.9)])
    assert vc.check([("towel", 0.9), ("toilet", 0.05)]).label == "towel"  # model is sure


def test_unsure_or_unknown_signs_are_not_spoken() -> None:
    vc = VocabChecker(V)
    assert vc.check([("doctor", 0.1), ("pain", 0.05)]) is None
    assert vc.check([("banana", 0.99)]) is None


def test_spoken_form_and_speed() -> None:
    vc = VocabChecker(V | {"callonphone"}, spoken={"callonphone": "call on phone"})
    assert vc.check([("callonphone", 0.8)]).word == "call on phone"
    t = time.perf_counter()
    for _ in range(1000):
        vc.check([("where", 0.5), ("toilet", 0.3), ("hello", 0.2)])
    assert (time.perf_counter() - t) / 1000 < 1e-3  # well under 1 ms per sign
