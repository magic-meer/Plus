from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers

from urdutok.tokenizer.metrics import fertility, flores_premium, renyi_efficiency

FIXTURES = Path(__file__).parent / "fixtures" / "flores_toy"


def char_tok():
    tok = Tokenizer(models.WordLevel(vocab={c: i for i, c in enumerate("abcd ")}, unk_token=" "))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    return tok


def test_fertility_is_tokens_per_word():
    assert fertility(char_tok(), ["ab c"]) == 4 / 2


def test_renyi_of_uniform_is_one():
    tok = Tokenizer(models.WordLevel(vocab={"a": 0, "b": 1, "c": 2, "d": 3}, unk_token="a"))
    assert abs(renyi_efficiency(tok, ["a", "b", "c", "d"], alpha=2.0) - 1.0) < 1e-9


def test_premium_from_toy_flores():
    assert abs(flores_premium(char_tok(), FIXTURES) - 2.0) < 1e-9
