import json

import pytest

from conjugo.lexicon import compile_lexicon
from conjugo.validation import LexiconError


def test_regular_verbs_compile_to_unescaped_json_in_input_order():
    doc = ('{"lemma": "hablar", "class": "first"}\n'
           '{"lemma": "comer", "class": "second"}\n')
    assert compile_lexicon(doc) == (
        '{"hablar": {"1sg": "hablo", "2sg": "hablas", "3sg": "habla", '
        '"1pl": "hablamos", "2pl": "habláis", "3pl": "hablan"}, '
        '"comer": {"1sg": "como", "2sg": "comes", "3sg": "come", '
        '"1pl": "comemos", "2pl": "coméis", "3pl": "comen"}}'
    )


def test_stressed_stem_and_irregular_forms_are_applied():
    doc = ('{"lemma": "tener", "class": "second", "stem": "tien", "irregular": {"1sg": "tengo"}}\n'
           '{"lemma": "dormir", "class": "third", "stem": "duerm"}\n')
    assert json.loads(compile_lexicon(doc)) == {
        "tener": {"1sg": "tengo", "2sg": "tienes", "3sg": "tiene",
                  "1pl": "tenemos", "2pl": "tenéis", "3pl": "tienen"},
        "dormir": {"1sg": "duermo", "2sg": "duermes", "3sg": "duerme",
                   "1pl": "dormimos", "2pl": "dormís", "3pl": "duermen"},
    }


def test_comments_and_blank_lines_are_skipped_and_indent_is_used():
    doc = '# third conjugation\n\n{"lemma": "vivir", "class": "third"}\n'
    assert compile_lexicon(doc, indent=2) == (
        '{\n  "vivir": {\n    "1sg": "vivo",\n    "2sg": "vives",\n    "3sg": "vive",\n'
        '    "1pl": "vivimos",\n    "2pl": "vivís",\n    "3pl": "viven"\n  }\n}'
    )


def test_wrong_class_ending_reports_code_and_source_line():
    doc = '{"lemma": "hablar", "class": "first"}\n\n{"lemma": "comer", "class": "first"}\n'
    with pytest.raises(LexiconError) as info:
        compile_lexicon(doc)
    assert info.value.code == "LX04"
    assert info.value.line == 3
    assert str(info.value) == "LX04 line 3: 'comer' does not end in -ar"


def test_duplicate_lemma_names_the_line_that_first_defined_it():
    doc = ('# verbs\n'
           '{"lemma": "hablar", "class": "first"}\n'
           '{"lemma": "comer", "class": "second"}\n'
           '{"lemma": "hablar", "class": "first"}\n')
    with pytest.raises(LexiconError) as info:
        compile_lexicon(doc)
    assert info.value.code == "LX07"
    assert str(info.value) == "LX07 line 4: 'hablar' already defined on line 2"


def test_unknown_irregular_slot_is_rejected():
    doc = '{"lemma": "hacer", "class": "second", "irregular": {"yo": "hago"}}'
    with pytest.raises(LexiconError) as info:
        compile_lexicon(doc)
    assert (info.value.code, info.value.line) == ("LX06", 1)


def test_line_that_is_not_json_raises_the_decoder_error():
    doc = '{"lemma": "hablar", "class": "first"}\n{"lemma": "comer",\n'
    with pytest.raises(json.JSONDecodeError):
        compile_lexicon(doc)


def test_empty_lexicon_compiles_to_empty_object():
    assert compile_lexicon("") == "{}"
    assert compile_lexicon("\n# nothing yet\n") == "{}"
