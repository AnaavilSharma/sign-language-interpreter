import json

import numpy as np

from inference.reference import trim
from inference.reverse import add_typed
from inference.sign_player import SIZE, compose
from inference.text_to_gloss import TextToGloss, match

V = {"hello", "how are you", "thank you", "good morning"}


def test_match_prefers_longest_phrase_and_fingerspells_unknown() -> None:
    assert match("Good morning Ravi, how are you?", V) == ["good morning", "#RAVI", "how are you"]
    assert match("the and is", V) == []


def test_everyday_words_show_the_sign_of_a_differently_named_label() -> None:
    lib = add_typed({"store or shop": np.zeros((2, 73, 2))}, {"shop": "store or shop", "x": "gone"})
    assert match("the shop near Ravi", set(lib)) == ["shop", "#NEAR", "#RAVI"]
    assert "x" not in lib


def test_llm_may_only_reorder() -> None:
    def reply(plan):
        return lambda url, body, timeout: json.dumps({"glosses": plan})

    t = TextToGloss(V, transport=reply(["how are you", "hello"]))
    assert t.convert("hello, how are you") == (["how are you", "hello"], "llm")
    for bad in (["hello", "hello", "how are you"], ["hello"], ["hello", "#BOB"], "x"):
        assert TextToGloss(V, transport=reply(bad)).convert("hello how are you")[1] == "match"
    assert TextToGloss(V, use_llm=False).convert("thank you")[0] == ["thank you"]


def _clip(n: int) -> np.ndarray:
    p = np.zeros((n, 73, 2), np.float32)
    p[:, 43] = [-0.5, 0]  # shoulders, so normalisation works
    p[:, 44] = [0.5, 0]
    return p


def test_compose_joins_signs_and_shows_letter_cards() -> None:
    frames = compose(["hello", "#AB", "thank you"], {"hello": _clip(10), "thank you": _clip(8)})
    assert len(frames) == 10 + 2 * 12 + 8
    assert frames[0].shape == (SIZE, SIZE, 3)
    joined = compose(["hello", "thank you"], {"hello": _clip(10), "thank you": _clip(8)})
    assert len(joined) == 10 + 5 + 8  # 5 transition frames between signs


def test_trim_keeps_hand_frames_with_margin() -> None:
    p = np.full((20, 73, 2), np.nan, np.float32)
    p[8:12, 21:42] = 0.5
    assert len(trim(p, margin=2)) == 8
