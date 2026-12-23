from urdutok.data.clean import NormalizePolicy
from urdutok.tokenizer.train import (
    TokenizerSpec,
    load_specs,
    mix_multilingual,
    train_tokenizer,
)

SENTENCES = [
    "اردو پاکستان کی قومی زبان ہے۔",
    "آج موسم بہت خوشگوار ہے۔",
    "کتاب میز پر رکھی ہے۔",
    "بچے باغ میں کھیل رہے ہیں۔",
    "استاد نے سبق سمجھایا۔",
    "شام کو ہم چائے پیتے ہیں۔",
    "کمپیوٹر سائنس کا شعبہ دلچسپ ہے۔",
    "زبان سیکھنے کے لیے مشق ضروری ہے۔",
    "دریا کا پانی ٹھنڈا تھا۔",
    "اس نے نئی غزل لکھی۔",
    "ہماری ٹیم میچ جیت گئی۔",
    "بارش کی وجہ سے سڑکیں گیلی ہیں۔",
    "یہ نظم بہت پرانی ہے۔",
    "میں نے خط پڑھ کر جواب لکھا۔",
    "سردیوں میں دن چھوٹے ہوتے ہیں۔",
    "بلی چھت پر بیٹھی ہے۔",
    "مرزا غالب کا کلام مشہور ہے۔",
    "ہسپتال شہر کے بیچ میں ہے۔",
    "ریل گاڑی وقت پر پہنچی۔",
    "ہوا میں پرندے اڑ رہے ہیں۔",
    "اس کے پاس دو قلم ہیں۔",
    "ہم نے پرانا گھر بیچ دیا۔",
    "پھول کھلتے ہی باغ خوبصورت لگتا ہے۔",
    "رقم گنتی میں احتیاط چاہیے۔",
]

WORDS = " ".join(SENTENCES).split()
SUFFIXES = [
    "",
    "وں",
    "یں",
    "ی",
    "ے",
    "ات",
    "کا",
    "کی",
    "کے",
    "نے",
    "میں",
    "سے",
    "پر",
    "ہو",
    "ہے",
    "تھا",
    "تھی",
    "گا",
    "گی",
]
FIXTURE = "\n".join(
    SENTENCES * 5 + [word + suffix for word in WORDS for suffix in SUFFIXES]
)


def test_bpe_training_roundtrip_and_determinism(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(FIXTURE)
    spec = TokenizerSpec("toy-bpe", "bpe", 512, "urdu", NormalizePolicy())
    p1 = train_tokenizer(spec, corpus, tmp_path / "a")
    p2 = train_tokenizer(spec, corpus, tmp_path / "b")
    assert p1.read_bytes() == p2.read_bytes()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(p1))
    assert tok.get_vocab_size() == 512
    text = "یہ ایک جملہ ہے"
    assert tok.decode(tok.encode(text).ids) == text


def test_roundtrip_lossless_on_tricky_urdu(tmp_path):
    from tokenizers import Tokenizer

    from urdutok.data.clean import normalize_urdu

    corpus = tmp_path / "corpus.txt"
    corpus.write_text(FIXTURE)
    policy = NormalizePolicy()
    spec = TokenizerSpec("toy-bpe", "bpe", 512, "urdu", policy)
    tok = Tokenizer.from_file(str(train_tokenizer(spec, corpus, tmp_path / "rt")))
    samples = [
        "اردو زبان بہت خوبصورت ہے",
        "قیمت ₹500 ہے 🙂",
        "mixed English اور اردو 123",
        "چاہیے اور چاہئے",
        "علامات: ۔،؟!",
    ]
    unk = 0
    total = 0
    for s in samples:
        enc = tok.encode(s)
        unk += enc.tokens.count("<unk>")
        total += len(enc.tokens)
        assert tok.decode(enc.ids) == normalize_urdu(s, policy)
    assert unk == 0, f"unk rate {unk}/{total}"


def test_unigram_arm(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(FIXTURE)
    spec = TokenizerSpec("toy-uni", "unigram", 512, "urdu", NormalizePolicy())
    p = train_tokenizer(spec, corpus, tmp_path / "u")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(p))
    assert 260 <= tok.get_vocab_size() <= 512
    text = "یہ ایک جملہ ہے"
    assert tok.decode(tok.encode(text).ids) == text


def test_byte_arm(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(FIXTURE)
    spec = TokenizerSpec("toy-byte", "byte", 256, "urdu", NormalizePolicy())
    p = train_tokenizer(spec, corpus, tmp_path / "b")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(p))
    assert tok.get_vocab_size() == 256
    assert tok.decode(tok.encode("اردو").ids) == "اردو"


def test_load_specs(tmp_path):
    config = tmp_path / "tokenizers.yaml"
    config.write_text(
        "specs:\n"
        "  - name: urdu-bpe\n"
        "    algorithm: bpe\n"
        "    vocab_size: 512\n"
        "    corpus: urdu\n"
        "    policy: {zwnj: drop}\n"
        "  - name: multi\n"
        "    algorithm: byte\n"
        "    vocab_size: 256\n"
        "    corpus: multilingual\n"
        "    pretokenizer: gpt4\n"
    )
    specs = load_specs(config)
    assert [spec.name for spec in specs] == ["urdu-bpe", "multi"]
    assert specs[0].policy.zwnj == "drop"
    assert specs[0].pretokenizer == "urdu"
    assert specs[1].pretokenizer == "gpt4"


def test_mix_multilingual_interleaves_equal_bytes(tmp_path):
    urdu = tmp_path / "urdu.txt"
    english = tmp_path / "english.txt"
    urdu.write_text("اردو لائن\n" * 40)
    english.write_text("english line\n" * 10)
    out = mix_multilingual(urdu, {"en": english}, tmp_path / "mix.txt")
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("اردو")
    assert lines[1] == "english line"
    assert len([line for line in lines if line == "english line"]) == 10
