# Pre-registration: matching patient notes to trial eligibility criteria

Written before any retrieval method was run. Changes after that are listed under
*Amendments*.

## Why this task

An operations agent often has to match a patient's documents against long criteria
written by someone else (a payer policy, a referral pathway, a trial protocol). Trial
eligibility is the open, labelled version of that problem: TREC Clinical Trials gives
free-text patient notes and graded judgements of which trials each patient is
**eligible** for, **excluded** from, or for which the trial is **not relevant**.

## Data

- Corpus: ClinicalTrials.gov snapshot of 2021-04-27, distributed by the TREC
  Clinical Trials track (used for both the 2021 and 2022 tracks).
- **Development set:** TREC CT 2021, 75 topics, 35,832 judgements. Every choice
  (chunking, models, weights, thresholds) is made here.
- **Test set:** TREC CT 2022, 50 topics. Run **once**, after the pipeline is frozen
  in a commit, for the methods named below.
- Ranking universe: for each year, all trials judged for any topic of that year
  (26,162 for 2021). A trial judged only for other topics counts as not relevant.
  This is a re-ranking setting over a judged pool, not full-collection retrieval;
  absolute scores are not comparable with full-collection TREC runs.

## Metrics (TREC CT official definitions)

- **nDCG@10** with gains eligible = 2, excluded = 1, not relevant = 0 (primary).
- **P@10** and **MRR** counting only *eligible* trials.
- **Recall@100** of eligible trials (for first-stage retrievers).
- **Excluded share@10:** excluded / (eligible + excluded) among the top 10. A
  retriever that matches the disease but ignores exclusion criteria scores high here.
- Latency per query (wall clock, this laptop's CPU) and API cost where an LLM is used.
- Paired two-sided randomisation test over topics, 10,000 permutations.

## Methods to compare on the development set

1. **BM25** over the whole trial text (`bm25s`, default k1 = 1.5, b = 0.75, English
   stemming and stopwords).
2. **Dense, whole document:** `BAAI/bge-small-en-v1.5`, trial text truncated at the
   model's 512 tokens.
3. **Dense, passages:** each trial is cut into three fields, summary / inclusion /
   exclusion (split at the first "Exclusion Criteria" heading), and each field into
   200-word windows with a 150-word stride; score = max over all passages.
4. **Dense, criteria-aware:** the same passages, but score = max(summary, inclusion)
   - lambda * max(exclusion), lambda in {0, 0.25, 0.5, 1}. With lambda = 0 this only
   drops exclusion passages from the max. Methods 3 and 4 share one set of
   embeddings, so they differ only in the scoring rule.
5. **Hybrid:** reciprocal-rank fusion (k = 60) of BM25 and the best dense variant.
6. **Demographic filter:** drop trials whose minimum/maximum age or gender exclude the
   patient. Age and sex are extracted from the note by a regex, checked by hand on all
   125 notes.
7. **LLM query extraction:** `gpt-oss-20b` (Groq) rewrites the note as a short list of
   the conditions that matter for enrolment; used as the query for 1-5.
8. **Cross-encoder re-ranking** of the top 30 (CPU budget) of the best first stage
   with `BAAI/bge-reranker-base` and with `ncbi/MedCPT-Cross-Encoder`, using either the
   note or the LLM query as the query side.

Selection rule: the **Final** pipeline is whichever configuration above has the
highest development nDCG@10 (`python -m trialmatch.run dev` writes it to
`results/frozen.json`). Demographic filtering can be combined with any first stage;
the hybrid uses the best dense variant for the same query type.

## Test-set comparisons (fixed now)

- **Baseline:** BM25 (1).
- **Final:** the single pipeline with the best development nDCG@10.
- **Primary (H1):** on 2022, Final beats BM25 on nDCG@10 by at least **0.03** absolute
  and the randomisation test gives p < 0.05.
- **Secondary (H2):** criteria-aware chunking with the dev-chosen lambda lowers
  excluded share@10 relative to dense passages on 2022 (descriptive, with the
  randomisation p).
- Everything else on 2022 is reported, but only H1 and H2 are tests.

## Amendments

**Amendment 1 (2026-12-05, after the development grid and before any 2022 run).**
The criteria-aware score as pre-registered, max(summary, inclusion) - lambda x
max(exclusion), treats a trial that has **no exclusion text** as if its exclusion
similarity were 0. Every trial that does have exclusion text gets a penalty of
lambda x (cosine around 0.5-0.8), so the 5.6% of 2021 trials without exclusion text
jump ahead of all the others. On 2021, at every lambda > 0, 99.9-100% of the
note-query top-10 are such trials (8.7% at lambda = 0), and nDCG@10 falls from 0.428
to 0.189. This is a missing-value bug in the method, not evidence about exclusion
criteria.

- The pre-registered rule is kept: lambda is chosen on dev, which picks lambda = 0
  (summary and inclusion passages only, exclusion passages ignored). H1 and H2 are run
  exactly as written.
- **Exploratory only:** a relative penalty, pos - lambda x max(0, neg - pos), with no
  penalty when a trial has no exclusion text (`dense_rel`, `python -m trialmatch.run
  explore`). It penalises only exclusion text that matches the patient better than the
  trial's own description. Its lambda is chosen on 2021, it is run once on 2022 next to
  the frozen pipelines, and it is kept out of `results.json` so it cannot become Final.

**Amendment 2 (2026-12-05, after the single 2022 run).** Per-topic error analysis of
the saved 2022 runs showed the LLM query rewrite causing most of the large losses: it
named diagnoses the note does not state (topics 17, 43; 28 was plausible but the
assessors judged those trials not relevant) and padded the query with background
conditions (hypertension on topic 4, fatigue on topic 3).

- **Exploratory only:** a second prompt, `llm_sym`, that names a diagnosis only when the
  note states it, otherwise describes symptoms, signs and findings, and leaves out
  background conditions (`python -m trialmatch.run rewrite`). It is run on 2021 only,
  inside the frozen Final pipeline, and written to `results/dev/rewrite.json` so it
  cannot become Final.
- It is not run on 2022: the idea came from looking at 2022 failures, so 2022 cannot
  give it an unbiased score. The 2022 result stays 0.615 as judged.
- 2021 notes state the main diagnosis more often than 2022 notes (the frozen rewrite's
  first condition appears verbatim in 42/75 2021 notes vs 18/50 in 2022), so 2021 is a
  weaker test of the "no guessing" rule than of the "no side conditions" rule.

*Result (2021 dev, run 2026-12-05, 69,990 Groq tokens):* the full Final pipeline with
`llm_sym` scores nDCG@10 0.426 vs 0.535 with the frozen rewrite (paired difference
-0.109, p = 0.004; better on 29 topics, worse on 44). Almost all of the loss is on the 42
topics whose note states the diagnosis (-0.192): in 22 of them the new query dropped
the stated diagnosis and described symptoms instead. On the other 33 topics the change
is -0.004. `llm_sym` is not adopted.

*Third version, `llm_dx` (2021 dev, 2026-12-05, 81,251 Groq tokens):* keep diagnoses the
note states, do not infer ones it does not, drop unrelated history. Full pipeline
nDCG@10 0.535, the same as the frozen rewrite (paired difference -0.000, p = 0.999;
better on 38 topics, worse on 37). The model still dropped or buried the stated
diagnosis in 7 of 42 notes (Wilson disease on topic 55: 1.00 -> 0.00), and still named an
unstated diagnosis on some others (haemolytic uraemic syndrome on topic 32, major
depressive disorder on topic 70), which were among its largest gains. No version beat
the frozen rewrite on dev; neither is adopted, and the prompt was not tuned further.
