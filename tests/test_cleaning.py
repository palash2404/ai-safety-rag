from ai_safety_rag.cleaning import clean_page, dehyphenate, drop_noise_lines, strip_references


def test_dehyphenate_joins_lowercase_split():
    assert dehyphenate("increasing atten-\ntion to") == "increasing attention to"


def test_dehyphenate_keeps_hyphen_before_capital():
    assert dehyphenate("SL-CAI and RL-\nCAI models") == "SL-CAI and RL-CAI models"


def test_ligatures_and_whitespace():
    assert clean_page("artiﬁcial   intel-\nligence\n\n  is  here") == "artificial intelligence is here"


def test_drops_arxiv_stamp_page_number_and_toc():
    lines = [
        "This is a real sentence of body text that is long enough.",
        "1",
        "arXiv:1606.06565v2  [cs.AI]  25 Jul 2016",
        "B.2 Reducing salience . . . . . . . . . . . . 23",
    ]
    assert drop_noise_lines(lines) == [lines[0]]


def test_drops_runs_of_short_figure_labels_but_keeps_single_heading():
    body = "This line is clearly long body text from the paper, not a figure."
    lines = ["Introduction", body, "0%", "100%", "Before", "After", "RL Safety", "SFT", body]
    # "0%"/"100%" have letters? no -> dropped; the remaining 4 short lines form a run -> dropped
    assert drop_noise_lines(lines) == ["Introduction", body, body]


def test_strip_references_until_appendix():
    pages = [
        "Body text page one.",
        "Conclusion text.\nReferences\n[1] Smith, J. (2020). A paper.",
        "[2] Doe, A. (2021). Another paper.",
        "A\nSample critiques and revisions\nAppendix body.",
    ]
    out = strip_references(pages)
    assert out[0] == "Body text page one."
    assert out[1] == "Conclusion text."
    assert out[2] == ""
    assert out[3].startswith("A\nSample critiques")


def test_strip_references_ignores_author_initial_line():
    pages = ["References\nA\nSmith, J., and Doe, A. 2020.", "more refs"]
    assert strip_references(pages) == ["", ""]
