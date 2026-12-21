from __future__ import annotations

from sanskritrag.text import (
    detect_scheme,
    is_garbled,
    loose_key,
    normalize,
    sentences,
    to_devanagari,
    word_coverage,
)

# What pypdf returns for page 1 of data/sanskrit.pdf (font without a Unicode map).
BROKEN = (
    'मूखŊभृȑ˟ "अरे शंखनाद, गǅापणम्, शकŊ राम् आनय ।" इित ˢभृȑम् शंखनादम् गोवधŊनदासः आिदशित । '
    "ततः शंखनादः आपणम् गǅित, शकŊ राम् जीणő व˓े Ɋ˟ित च । त˝ात् जीणŊव˓ात् मागő एव सवाŊिप शकŊ रा ˓वित ।"
)
GOOD = (
    '"अरे शंखनाद, गच्छापणम्, शर्कराम् आनय ।" इति स्वभृत्यम् शंखनादम् गोवर्धनदासः आदिशति । ततः शंखनादः '
    "आपणम् गच्छति, शर्कराम् जीर्णे वस्त्रे न्यस्यति च । तस्मात् जीर्णवस्त्रात् मार्गे एव सर्वापि शर्करा स्रवति ।"
)


def test_broken_text_layer_is_detected():
    assert is_garbled(BROKEN)
    assert not is_garbled(GOOD)


def test_normalize_cleans_ocr_artifacts():
    raw = "शर्कराम्\u200c आनय | इति ||  राम॑ः"
    assert normalize(raw) == "शर्कराम् आनय । इति ॥ रामः"


def test_all_spellings_meet_at_one_key():
    keys = {loose_key(s) for s in ["कालीदास", "कालिदास", "kālidāsa", "kAlidAsa", "kalidasa", "Kalidasa"]}
    assert len(keys) == 1


def test_scheme_detection_and_transliteration():
    assert detect_scheme("शंखनादः") == "devanagari"
    assert detect_scheme("bādhati bādhate") == "iast"
    assert detect_scheme("kAlidAsa pAlakhI") == "hk"
    assert detect_scheme("Who rang the bell?") == "latin"
    assert to_devanagari("kAlidAsa") == "कालिदास"
    assert to_devanagari("rāmaḥ") == "रामः"
    assert to_devanagari("What is this?") is None


def test_coverage_tolerates_inflection_and_compounds():
    passage = "घोषितं कदाचित् भोजराज्ञा, यदि कोऽपि कविः मम दरबारे नूतनं काव्यं पठति"
    assert word_coverage("भोजराजः नूतनकाव्याय", passage) > 0.9
    assert word_coverage("What is the capital of France?", passage) == 0.0


def test_sentences_split_on_danda_and_full_stop():
    text = "सिंहः वने वसति । सः खादति ॥ The hare won. शशकः हसति ।"
    assert sentences(text) == ["सिंहः वने वसति ।", "सः खादति ॥", "The hare won.", "शशकः हसति ।"]
