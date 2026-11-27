# Text cleaning

Code: [`src/ai_safety_rag/cleaning.py`](../src/ai_safety_rag/cleaning.py). Tests: [`tests/test_cleaning.py`](../tests/test_cleaning.py).

## Steps

Per page (`clean_page`):

1. **Unicode NFKC**: ligatures such as `ﬁ`, `ﬀ` become `fi`, `ff`, so words like "artificial" match queries.
2. **Noise lines dropped**: the arXiv stamp in the margin of page 1, bare page numbers,
   table-of-contents lines with dot leaders (`. . . .`), and lines without any letter (axis ticks such as `0.5`, `100%`).
3. **Runs of short lines dropped**: 4 or more consecutive lines that each have fewer than 40 characters
   and at most 5 words. These are almost always figure labels, legends or author/affiliation blocks.
   A single short line (a section heading) is kept.
4. **De-hyphenation**: `atten-\ntion` becomes `attention`. If the next part starts with a capital letter the hyphen
   is kept (`RL-\nCAI` becomes `RL-CAI`).
5. **Whitespace**: remaining line breaks become spaces, repeated whitespace is collapsed.

Per paper (`strip_references`): everything after a `References` heading is removed until an appendix heading
(`Appendix`, `A Datasets`, or a lone `A` followed by a title line). Pages stay in place, so page numbers remain correct.

Page numbers are 1-based PDF page numbers. For these four arXiv PDFs they equal the printed page numbers.

## Result on the corpus

| Paper | PDF pages | Pages with text after cleaning | Reference pages removed |
|---|---|---|---|
| Concrete Problems | 29 | 22 | 22 (partly) – 29 |
| Constitutional AI | 34 | 34 | 17 (partly) – 18 (partly) |
| Sleeper Agents | 71 | 66 | 41 (partly) – 46 |
| Alignment Faking | 137 | 126 | 54 (partly) – 62; 111, 113, 115 are figure-only pages |

## Example (Concrete Problems, page 1)

Before (raw PyMuPDF text, shortened):

```
Concrete Problems in AI Safety\nDario Amodei∗\nGoogle Brain\nChris Olah∗\nGoogle Brain\n ... Dan Man´e\nGoogle Brain\n
Abstract\nRapid progress in machine learning and artiﬁcial intelligence (AI) has brought increasing atten-\ntion to the
potential impacts of AI technologies on society. In this paper we discuss one such\npotential impact: the problem of
accidents in machine learning systems, deﬁned as unintended\nand harmful behavior ...
```

After:

```
Rapid progress in machine learning and artificial intelligence (AI) has brought increasing attention to the potential
impacts of AI technologies on society. In this paper we discuss one such potential impact: the problem of accidents in
machine learning systems, defined as unintended and harmful behavior ...
```

## Known side effects

- The short-line rule also removes the paper title, the author list and the "Abstract" heading on page 1
  (they are a run of short lines). The title is kept in the chunk metadata, so citations still work.
- Tables are flattened to text in reading order; numbers lose their row/column context.
- Formulas come out as loose symbols. There are few formulas in these papers, mostly in Concrete Problems.
- Long example transcripts in the appendices (Alignment Faking, Sleeper Agents) are kept: they are real paper content,
  but they make up a large part of the corpus and can crowd out the main text in retrieval.
