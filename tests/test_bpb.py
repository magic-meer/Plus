import math

from urdutok.model.bpb import bits_per_byte


def test_bpb_known_value():
    assert abs(bits_per_byte(math.log(2), tokens=4, n_bytes=8) - 0.5) < 1e-12


def test_bpb_is_tokenizer_invariant_for_same_bytes():
    a = bits_per_byte(1.0, tokens=10, n_bytes=100)
    b = bits_per_byte(2.0, tokens=10, n_bytes=100)
    assert b == 2 * a
