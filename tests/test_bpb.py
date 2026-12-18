import math

from urdutok.model.bpb import bits_per_byte, bpb_by_source


def test_bpb_known_value():
    assert abs(bits_per_byte(math.log(2), tokens=4, n_bytes=8) - 0.5) < 1e-12


def test_bpb_is_tokenizer_invariant_for_same_bytes():
    a = bits_per_byte(1.0, tokens=10, n_bytes=100)
    b = bits_per_byte(2.0, tokens=10, n_bytes=100)
    assert b == 2 * a


def test_bpb_by_source_aggregates_per_source():
    docs = [("wikipedia", "xx"), ("flores", "yyy"), ("wikipedia", "x")]
    scores = bpb_by_source(
        docs,
        tokenize=lambda text: [ord(char) for char in text],
        evaluate=lambda ids: (1.0, len(ids)),
    )
    assert set(scores) == {"wikipedia", "flores"}
    assert scores["wikipedia"] == bits_per_byte(1.0, 4, len(b"xx\nx"))
    assert scores["flores"] == bits_per_byte(1.0, 3, 3)


def test_bpb_by_source_omits_sources_without_tokens():
    docs = [("empty", ""), ("no-tokens", "z")]
    scores = bpb_by_source(
        docs,
        tokenize=lambda text: [ord(char) for char in text],
        evaluate=lambda ids: (0.0, 0),
    )
    assert scores == {}
    scores = bpb_by_source([("ok", "z")], tokenize=lambda text: [1], evaluate=lambda ids: (1.0, 1))
    assert scores == {"ok": bits_per_byte(1.0, 1, 1)}
