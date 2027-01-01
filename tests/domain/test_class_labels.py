"""Class names are cleaned before they go into a result document."""

import numpy as np
import pytest

from cvf_core.domain.class_labels import MAX_LABEL, safe_class_label


@pytest.mark.parametrize(
    "name",
    ["../x", "a\nb", "a\x00b", "abc\u202edef", "x" * 101, "", "000", np.str_("car"), "\u2028\u2029", "tab\there", "e\u0301"],
)
def test_a_label_is_printable_short_and_never_empty(name):
    label = safe_class_label(name)
    assert type(label) is str
    assert label.isprintable() and 1 <= len(label) <= MAX_LABEL


def test_known_inputs_give_known_labels():
    assert safe_class_label("car") == "car"
    assert safe_class_label("a\nb") == "ab"
    assert safe_class_label("a\x00b") == "ab"
    assert safe_class_label("abc\u202edef") == "abcdef"
    assert safe_class_label("x" * 101) == "x" * 100
    assert safe_class_label("") == "?"
    assert safe_class_label("\u2028\u2029\x00") == "?"
    assert safe_class_label("000") == "000"
    assert safe_class_label("../x") == "../x"  # a label is shown, never used as a path
    assert safe_class_label(np.str_("bus")) == "bus"
    assert safe_class_label(np.int64(7)) == "7"
    assert safe_class_label(None) == "None"


def test_a_label_is_normalised_to_nfc():
    assert safe_class_label("e\u0301") == "\u00e9"
