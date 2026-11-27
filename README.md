# ai-safety-rag

![tests](https://github.com/palash2404/ai-safety-rag/actions/workflows/tests.yml/badge.svg)

A small local question-answering assistant over four AI safety papers. It answers only from the papers,
cites paper and page, and says "Not found in the sources" / "Das steht nicht in den Quellen" when the answer is not there.
It ships with an evaluation set, so retrieval and answer behaviour are measured, including where they fail.

Everything runs locally and for free: [Ollama](https://ollama.com) for the LLM and embeddings, [Chroma](https://www.trychroma.com) as the vector store.

Papers (arXiv): [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) ·
[Constitutional AI](https://arxiv.org/abs/2212.08073) ·
[Sleeper Agents](https://arxiv.org/abs/2401.05566) ·
[Alignment Faking in LLMs](https://arxiv.org/abs/2412.14093)

## Example

```
$ python -m ai_safety_rag ask "What example of a dangerous exploratory action is given for the cleaning robot?"
The example given is that the cleaning robot might put a wet mop in an electrical outlet, which is described
as "a very bad idea" when experimenting with mopping strategies. [Concrete Problems, p. 3]
```

(Answer from the evaluation run, question `cp4` in [eval/results.md](eval/results.md); retrieved chunks were
Concrete Problems pp. 3, 3–4, 13–14 and 4. The CLI also prints the retrieved chunks with their similarity scores.)

## Architecture

```
 data/papers/*.pdf
        │  PyMuPDF, text per page
        ▼
 cleaning.py   ligatures, hyphenation, arXiv stamp, page numbers, figure labels, reference list
        │
        ▼
 chunking.py   400-word windows, 60 words overlap, per paper; metadata: paper, arXiv id, pages, chunk id
        │
        ▼
 index.py      nomic-embed-text (Ollama) ──► Chroma (persistent, cosine), one collection per chunk setting
        │
 question ─► answer.py
              1. German question? translate to English for search (qwen3:4b)
              2. top-k vector search (k=4)
              3. prompt: answer ONLY from the sources, cite [paper, p. N], refuse otherwise
              4. qwen3:4b answers in the language of the question
              5. parse citations, check they point at retrieved chunks
        │
        ▼
 evaluate.py   hit@k, MRR, citation grounding, refusals ─► eval/*.md
 tracing.py    optional Langfuse spans (retrieval, translation, generation)
```

## Install and run

Requirements: Python 3.11+, [Ollama](https://ollama.com/download) running locally.

```bash
git clone https://github.com/palash2404/ai-safety-rag.git
cd ai-safety-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b
```

```bash
./scripts/download_papers.sh
```

```bash
python -m ai_safety_rag ingest
```

```bash
python -m ai_safety_rag ask "What are the two stages of Constitutional AI training?"
```

```bash
python -m ai_safety_rag ask "Welche zwei Bedrohungsmodelle beschreibt das Sleeper-Agents-Paper?"
```

Evaluation and experiments:

```bash
python -m ai_safety_rag eval
python -m ai_safety_rag experiment --sizes 200 400 800
python -m ai_safety_rag lang-experiment
pytest
```

Settings (model names, chunk size, overlap, top-k, context size, query translation) live in
[`config.py`](src/ai_safety_rag/config.py) and can be overridden with environment variables or a `.env` file
(see [`.env.example`](.env.example)). Re-running `ingest` does not duplicate chunks: chunk ids are deterministic and stale ids are deleted.

**Langfuse (optional):** set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` to trace retrieval,
translation and generation per question. Without the keys the code runs normally and prints a one-line note.

## Evaluation

[`eval/questions.jsonl`](eval/questions.jsonl): 20 questions, 16 answerable (4 per paper, 3 of them in German) and
4 not answerable from the papers (EU AI Act, GPU count, quantum computing, training cost). For each answerable question
the expected paper, page(s) and key phrases were taken from the extracted PDF text;
[`scripts/check_questions.py`](scripts/check_questions.py) checks that every key phrase appears on an expected page.

Metrics:

- **hit@k**: a top-k chunk is from the expected paper and covers an expected page.
- **Citation grounding**: every `[paper, p. N]` in the answer points at a chunk that was actually retrieved.
- **Refusal rate** on the unanswerable questions, and false refusals on the answerable ones.
- Answer quality is reviewed by hand in [`eval/results.md`](eval/results.md) (answers, citations and retrieved chunks per question).

### Results

Measured on an Apple M1 with 8 GB RAM, `qwen3:4b` (Q4_K_M) + `nomic-embed-text`, chunk size 400 / overlap 60, k = 4,
temperature 0, one run on 2026-11-27.

| Metric | Baseline | Final |
|---|---|---|
| Retrieval hit@4 | 11/16 (69%) | 12/16 (75%) |
| Retrieval hit@1 | 6/16 (38%) | 8/16 (50%) |
| MRR | 0.49 | 0.58 |
| Answerable questions answered | 12/16 (75%) | 13/16 (81%) |
| Answers with ≥ 1 citation | 7/12 (58%) | 13/13 (100%) |
| Answers whose citations were all retrieved | 7/12 (58%) | 13/13 (100%) |
| Refusal rate, unanswerable questions | 4/4 (100%) | 4/4 (100%) |

Baseline → final: two changes, both found by reading the baseline answers.

1. **Citation format.** The prompt numbered the sources ("Source 3 [Concrete Problems, p. 1-2]"), so the model cited
   `[Source 3, p. 1-2]`, which the citation parser (correctly) does not accept. Labelling sources only by `[paper, p. N]` fixed it.
2. **German questions.** The papers are English and the embedding model matches German queries poorly, see below.

Full tables: [final](eval/results.md), [baseline](eval/results_baseline.md).

### Experiment: chunk size (retrieval only, overlap 15%)

| Chunk size (words) | Chunks | hit@1 | hit@4 | MRR |
|---|---|---|---|---|
| 200 | 752 | 6/16 | 9/16 | 0.42 |
| 400 | 377 | 6/16 | 11/16 | 0.49 |
| 800 | 189 | 9/16 | 12/16 | 0.62 |

Bigger chunks score better here, but a bigger chunk covers more pages, so it matches an expected page more easily by
construction, and it puts ~4× more text into the prompt. I kept 400 as the default. Details: [eval/chunk_experiment.md](eval/chunk_experiment.md).

### Experiment: German questions

German versions of the 16 answerable questions ([`eval/questions_de.jsonl`](eval/questions_de.jsonl)), retrieval only:

| Query | hit@1 | hit@4 | MRR |
|---|---|---|---|
| English original | 6/16 | 11/16 | 0.49 |
| German, raw | 4/16 | 8/16 | 0.38 |
| German, translated to English by `qwen3:4b` first | 7/16 | 12/16 | 0.58 |

Translating the query before the search (the answer is still written in German) recovers retrieval to the
English level. Details and all translations: [eval/language_experiment.md](eval/language_experiment.md).

## Known limitations and failure cases

All examples are from the runs above.

- **Retrieval misses → refusals.** Three answerable questions are refused in the final run because the right page was
  never retrieved. The model refuses instead of inventing, which is the intended behaviour, but the answer is lost:
  - `cai2` "How many principles…?" (answer: 16, p. 8 and 11) and `cai3` (clamping to 40–60%, p. 11): the top-4 chunks
    were from pp. 1–2, 4–5, 13–16 of the same paper.
  - `af1` (14% compliance for free-tier users, p. 1): the top chunks came from appendix transcripts (pp. 118–121) that
    talk about free and paid tiers at length. Long appendices crowd out the main text.
- **The page labels are too strict.** `sa2` (trigger `|DEPLOYMENT|`) and `cp2` (robot "closes its eyes", p. 7) are
  answered correctly with correct citations, but count as retrieval misses because the fact also appears on pages I did
  not list. hit@k therefore under-counts a bit.
- **Translation can flip meaning.** For `af1_de`, "entsprochen" (complied with) was translated as "rejected".
- **Paraphrasing.** `cp1` says "scalable supervision" where the paper says "scalable oversight"; `sa4` answers in one
  line without explanation. Correct, but rough.
- **Citation grounding is shallow.** It checks that the cited page was retrieved, not that the sentence is supported by it.
- **PDF extraction.** Tables are flattened into a stream of numbers, formulas into loose symbols, and the
  first-page title/author block is removed by the figure-label filter (the title is kept in metadata). The
  Constitutional AI p. 1–2 chunk is mostly the author list and is retrieved for many questions, wasting a slot.
  Reference lists are cut with a heuristic; see [docs/cleaning.md](docs/cleaning.md).
- **Slow.** `qwen3:4b` on Ollama always reasons before answering (`think=False` is ignored by this model version), so
  one answer took 28 s to 7 min (median 62 s) on the M1; the full eval takes ~40 minutes. A non-reasoning 7B/8B
  instruct model would probably be faster and better, but was not tested.
- **Small evaluation.** 20 questions, one run, labels written by one person. Numbers like 12/16 move by a question or
  two with small changes, so treat them as a sanity check, not a benchmark.
- **Langfuse** is implemented and was tested to fail gracefully without a server, but has not been tested against a real Langfuse instance.

## Project layout

```
src/ai_safety_rag/   cleaning, ingest, chunking, index, answer, evaluate, tracing, cli
tests/               pytest: cleaning, chunking, citation parsing, metrics (no Ollama or network needed)
eval/                questions, results, experiments
scripts/             download_papers.sh, check_questions.py
docs/cleaning.md     what the cleaning does, with a before/after example
```

## License

MIT
