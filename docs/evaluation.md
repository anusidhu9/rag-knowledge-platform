# Evaluation

How well does the platform find the right passages, and how good are its answers? This report has two parts, because no single dataset can answer both questions:

| Part | Data | Measures |
|---|---|---|
| **1. Retrieval at scale** | [BEIR SciFact](https://github.com/beir-cellar/beir): 5,183 scientific abstracts, 300 expert-labeled test queries | Ranking quality of TF-IDF (baseline), BM25, semantic and hybrid search |
| **2. End-to-end answers** | Own labeled set (`eval/`): 11 documents incl. a 3-page PDF, 63 answerable + 13 unanswerable questions | Correctness, citations, faithfulness, relevance, refusals |

Everything is reproducible with one script; raw per-question results are in [`eval/results/`](../eval/results/).

```powershell
python scripts/evaluate.py beir        # Part 1 (downloads SciFact once into data/, ~10 min first indexing)
python scripts/evaluate.py retrieval   # retrieval on the own set
python scripts/evaluate.py answers     # Part 2 (needs an LLM in .env; ~140 requests, ~25 min on Groq's free tier)
```

Setup for all results: `all-MiniLM-L6-v2` embeddings, chunks of 800 characters with 120 overlap, hybrid = Reciprocal Rank Fusion (k=60) of semantic and BM25, CPU-only laptop. Run on 2026-12-04.

---

## Part 1: Retrieval on BEIR SciFact

All 5,183 abstracts went through the real pipeline (cleaning → chunking → embedding → ChromaDB), giving 17,339 chunks; indexing took 10.3 minutes on CPU. Search returns chunks; as in BEIR, results are scored per *document* (chunks mapped back to their abstract, duplicates removed). Relevance filtering is off, so methods are compared on ranking alone.

| Method | nDCG@10 | Recall@10 | MRR@10 | Hit@1 | Time/query |
|---|---|---|---|---|---|
| **hybrid** | **0.705** | **0.845** | **0.667** | **0.567** | 23 ms |
| semantic | 0.689 | 0.830 | 0.648 | 0.557 | 19 ms |
| bm25 | 0.630 | 0.770 | 0.592 | 0.493 | 2 ms |
| tfidf (baseline) | 0.573 | 0.727 | 0.528 | 0.410 | 5 ms |

Is the difference real? Paired bootstrap over the 300 queries (5,000 resamples):

| Comparison | nDCG@10 difference | 95% interval | Conclusion |
|---|---|---|---|
| hybrid − tfidf | +0.132 | [+0.104, +0.160] | Hybrid clearly better |
| hybrid − bm25 | +0.075 | [+0.049, +0.100] | Hybrid clearly better |
| hybrid − semantic | +0.016 | [−0.008, +0.039] | **Not significant** on this data |

**Findings**
- **Hybrid improves nDCG@10 by 23% over the TF-IDF baseline** (0.573 → 0.705) and by 12% over BM25. Fusing keyword and semantic rankings never hurt on average.
- Over semantic search alone the gain (+0.016) is within noise on SciFact. Scientific claims are paraphrased rather than quoted, which favours semantic matching. Hybrid's main benefit appears with exact names and codes (see Part 2 and the "Aldus Manutius" example in [methodology](methodology.md#phase-4-semantic-and-hybrid-retrieval)), which SciFact has few of.
- **Sanity check against published results:** the BEIR paper reports BM25 nDCG@10 = 0.665 on SciFact ([Thakur et al., 2021](https://arxiv.org/abs/2104.08663)); Anserini's regression runs report 0.672 with title+text indexed together ([regression page](https://github.com/Jasonwu-0803/anserini/blob/master/docs/regressions-beir-v1.0.0-scifact-flat-wp.md), a mirror of the [Anserini](https://github.com/castorini/anserini) docs). Our 0.630 is in the same range and lower for known reasons: no stemming (Lucene/Anserini stem words), abstracts split into chunks, and a document scored by its best chunk. This confirms the BM25 implementation behaves as expected rather than being broken.
- **Speed:** all methods answer in under 25 ms per query on CPU over 17k chunks, far below LLM generation time (~2.5 s), so hybrid's extra cost is irrelevant to users.

---

## Part 2: End-to-end answers on the own labeled set

### Dataset design
The own set exists to test what a public benchmark cannot: answers, citations, PDF page numbers and refusals. It was made deliberately harder than the Phase 4 version:

| Type | n | What makes it hard |
|---|---|---|
| paraphrase | 31 | Wording differs from the document |
| keyword | 18 | Exact names and codes (`F-27`, `HR-112`, `Cai Lun`) |
| distractor | 8 | A similar document states a *different* fact (espresso 1:2 vs. pour-over 1:16; string inverters 10-15 years vs. microinverters 20-25) |
| multi_doc | 6 | The answer needs facts from two documents |
| unanswerable | 13 | No supporting text; most are near-topic ("How much does a home battery cost?", "grind size for a French press?") |

Labels are evidence phrases (plus page numbers for the PDF), so they survive changes to chunking; a unit test verifies that every phrase exists on the labeled page. Each answerable question lists the facts a correct answer must state (e.g. `"1:16"`, or alternatives like `"three"` / `"3"`).

### Metrics
- **Correct**: the answer states *all* expected facts (deterministic match; numbers must match whole: "14" does not match "140").
- **Citation accuracy**: at least one cited excerpt is a labeled relevant chunk (right document and right page).
- **Faithfulness / relevance**: LLM-as-judge (`openai/gpt-oss-120b`), deliberately a *different* model from the generator to limit self-preference. Asked to judge only against the excerpts.
- **Refusal rate**: unanswerable questions must end as "insufficient evidence".

### Results

Generator `qwen/qwen3.8-27b` (the app's configured model), hybrid retrieval, top 5 passages:

| Answerable questions (63) | qwen3.8-27b | gpt-oss-20b |
|---|---|---|
| **Correct** (all expected facts) | **100%** | **100%** |
| False refusals | 0% | 0% |
| Citation accuracy | 97% (61/63) | 100% |
| Faithful (judge) | 100% (63/63) | not judged |
| Relevant (judge) | 98% (62/63) | not judged |
| **Unanswerable questions (13)** | | |
| **Correctly refused** | **100%** (13/13) | **100%** (13/13) |
| ...by the retrieval filter (no LLM call) | 3 | 3 |
| ...by the model's grounding instructions | 10 | 10 |
| Median time per question | 2.6 s | 2.4 s |

Per type, both models answered every paraphrase, keyword, distractor and multi-document question correctly.

**Retrieval on the own set** (`python scripts/evaluate.py retrieval`): every method finds a relevant passage in its top 5 for 62-63 of 63 questions, and the paired bootstrap shows no significant difference between methods. With 25 chunks in total, the top 5 already covers a fifth of the corpus, which is exactly why Part 1 uses SciFact for comparing methods. Two numbers from this set still matter:

| Relevance filter as configured | Answerable: relevant passage kept | Unanswerable: nothing returned |
|---|---|---|
| hybrid | **63/63** | 3/13 |
| semantic only | 59/63 | 3/13 |

Semantic filtering alone would have dropped 4 answerable questions (exact names/codes with low similarity); hybrid's keyword-coverage rule keeps them all.

### Findings
1. **Refusing is a two-layer job.** The retrieval filter rejects only 3 of 13 unanswerable questions (the clearly off-topic ones); the other 10 are near-topic and retrieve plausible passages. The grounding prompt makes the model refuse all 10. Neither layer alone would be enough: a looser filter loses answerable questions, and the prompt alone costs an LLM call per off-topic question.
2. **Distractors and multi-document questions were answered correctly**, e.g. for "What brew ratio should I use for pour-over coffee?" both coffee guides were in the prompt, and the model answered 1:16 (pour-over), not 1:2 (espresso).
3. **Invalid citation numbers (2/63, Qwen).** For q39 and q44 only one excerpt was retrieved, but the model cited `[2]` and `[3]`. The answers were correct, and the pipeline's citation check flagged them with a visible warning, which is why that check exists. gpt-oss-20b made no such error.
4. **One judged "partly relevant"** (q38): "Why can shade on one panel reduce the whole system's output?" was answered with the fact but not the reason; the judge is right that it doesn't fully explain *why*.

### Validating the evaluation itself
A metric is only useful if it is trustworthy, so the scorer was checked too:
- **Scorer false negatives found and fixed.** The first gpt-oss-20b run scored 97%. Inspection showed the three "wrong" answers were right: the model writes `1 : 16` and `4 – 5` with narrow no-break spaces, and `90–96 °C` (a range). The fact matcher now normalizes these; regression tests cover each case. A first fix was too loose and wrongly rejected `pytest.mark.parametrize`; also caught and fixed.
- **Scorer false positives measured.** Scoring each question against every *other* question's answer (3,906 mismatched pairs), the scorer accepted 1.2%, mostly pairs that genuinely share a fact (q01/q04 are both about the 14-character password rule). So the 100% is not an artifact of a lenient matcher.
- Saved answers are re-scored without new LLM calls, so scorer fixes never require re-running the models.

### Limitations of this evaluation
- **The own set is small and was written by the developer**, alongside the system. It tests specific behaviours (distractors, pages, refusals), not general quality, and 100% here does not mean 100% on real documents. Statistically, 63/63 correct only shows that the true accuracy *on questions like these* is above ~95% (95% confidence, "rule of three": 1 − 3/63).
- **LLM-as-judge is itself a model**: it may miss subtle unsupported claims. It was only one of four checks, and its verdicts agreed with manual reading of the failures above.
- **SciFact is one domain** (scientific claims). BEIR datasets with more exact-term queries would likely show a larger hybrid-vs-semantic gap; not tested.
- **Free-tier models change**: Groq may update or retire these models, so exact numbers may not reproduce later. Raw answers are kept in `eval/results/` for that reason.
- Not evaluated: chunk-size variations, scanned PDFs (unsupported), and multi-turn conversations.
