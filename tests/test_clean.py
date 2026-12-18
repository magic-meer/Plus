from urdutok.data.clean import NormalizePolicy, clean_docs, is_urdu_doc, normalize_urdu
from urdutok.data.types import Doc


def test_codepoint_unification():
    assert normalize_urdu("\u0643") == "\u06a9"
    assert normalize_urdu("\u064a") == "\u06cc"


def test_presentation_form_folding():
    assert normalize_urdu("\ufe91") == "\u0628"


def test_diacritics_removed():
    assert (
        normalize_urdu("\u0645\u064f\u062d\u064e\u0628\u0651\u064e\u062a")
        == "\u0645\u062d\u0628\u062a"
    )


def test_zwnj_policies():
    src = "\u0628\u200c\u0627"
    assert normalize_urdu(src, NormalizePolicy(zwnj="space")) == "\u0628 \u0627"
    assert normalize_urdu(src, NormalizePolicy(zwnj="drop")) == "\u0628\u0627"
    assert normalize_urdu(src, NormalizePolicy(zwnj="keep")) == src


def test_urdu_ratio_filter():
    assert is_urdu_doc("یہ اردو متن ہے") is True
    assert is_urdu_doc("Hello world this is English") is False


def test_clean_docs_normalizes_and_filters():
    docs = [Doc("1", "Hello world", "x"), Doc("2", "\u0643\u062a\u0627\u0628", "x")]
    out = list(clean_docs(docs, NormalizePolicy()))
    assert [(d.id, d.text) for d in out] == [("2", "\u06a9\u062a\u0627\u0628")]
