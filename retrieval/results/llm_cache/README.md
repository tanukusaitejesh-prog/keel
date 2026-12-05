# LLM query caches

The exact Groq answers every reported run used. Model calls are not reproducible even at
temperature 0, so these files, not a fresh call, are what the results depend on.
`trialmatch.llm.extract` reads them from `$TRIALS_DATA/cache/`; to restore, copy them there.

- `llm_queries_2021.json`, `llm_queries_2022.json`: the frozen `llm` rewrite (dev grid and the single 2022 test run).
- `llm_sym_queries_2021.json`, `llm_dx_queries_2021.json`: PREREG amendment 2 rewrites, 2021 dev only.
