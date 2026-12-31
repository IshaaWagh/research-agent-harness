"""Query de-duplication and the unseen-terms check."""

from questbunny_harness.queries import similar, unseen_terms, words


def test_words_ignore_case_and_filler():
    assert words("The History of Lighthouse Keepers") == {"history", "lighthouse", "keepers"}


def test_reordered_queries_are_similar():
    assert similar("history of lighthouse keepers", "lighthouse keepers history")


def test_an_added_specific_term_makes_a_different_query():
    assert not similar("Smalls lighthouse 1801", "Smalls lighthouse 1801 keepers")


def test_empty_queries_are_never_similar():
    assert not similar("the of", "the of")


def test_terms_not_in_anything_seen_are_flagged():
    seen = ["Henry Hall wrote about the Smalls lighthouse in 1801."]
    assert unseen_terms("Smalls Griffith Howell 1801", seen) == ["griffith", "howell"]


def test_terms_seen_anywhere_are_not_flagged():
    assert unseen_terms("Eddystone 1759", ["Smeaton built Eddystone in 1759"]) == []


def test_plain_lowercase_words_are_not_checked():
    assert unseen_terms("why do lamps flicker", []) == []
