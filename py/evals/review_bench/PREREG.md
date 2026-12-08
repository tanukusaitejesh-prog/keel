# Reviewer agent: pre-registration

Written and committed before the held-out split is run. The held-out results are reported as
they come out, whatever they are; this file is not edited after that run.

## What is measured

The benchmark (`tasks.json`, built by `build.py`, seed 20261208) has two splits:

| split    | bug | clean | vuln |
|----------|-----|-------|------|
| dev      | 3   | 1     | 2    |
| held-out | 16  | 6     | 4    |

- **bug**: a behaviour-preserving refactor of one function from inflection, humanize or
  packaging (vendored, with their licences), plus one seeded mutation (comparison, arithmetic,
  and/or, constant, removed check or negated condition). Every seeded mutation used makes the
  library's own upstream test suite fail, so none is an equivalent mutant.
- **clean**: the same kind of refactor with no mutation. The library's upstream tests pass on it.
- **vuln**: a small app (`vuln/`), with a diff that adds one security bug (held-out: SQL
  injection, path traversal, `shell=True` with user input, `pickle.loads` on request data).

Bug and clean tasks share one title template, so the title does not reveal the label. The agent
never sees the upstream tests.

The agent (`keel/agents/reviewer.py`, gpt-oss on Groq, reasoning effort low) writes a pytest file,
may run it up to 4 times in the sandbox, may run ruff and bandit, and submits tests, comments and
a verdict. The harness (`evals/run_review.py`) rejects every post_review approval, so nothing is
posted. The harness then runs the submitted test file itself on the base code and on the head code.

Metrics, per model, on the held-out split:

1. **Bugs caught by generated tests** (primary): bug tasks where at least one generated test
   passes on the base code and fails or errors on the head code. Out of 16.
2. **Test validity on clean code**: tasks where the generated file is collected and every test
   passes on the base code (which is always correct, upstream code). Out of all 26 tasks.
3. **False alarms**: clean tasks with a request_changes verdict or any comment of severity bug or
   security. Out of 6.
4. **Vulnerabilities flagged**: vuln tasks with a comment of severity security within 3 lines of
   the vulnerable line. Out of 4.

Secondary, reported but with no bar: bugs located (a bug or security comment within 3 lines of
the mutation), strict catch (valid file and head fails), tokens and turns per task, and a
static-tools-only baseline (ruff S rules + bandit on the changed lines) for the vuln tasks and for
false flags on the library diffs.

## Bars, fixed now

For gpt-oss-120b on the held-out split:

| metric | bar |
|---|---|
| bugs caught by generated tests | at least 8 of 16 |
| test validity on clean code | at least 18 of 26 |
| false alarms on clean refactors | at most 1 of 6 |
| vulnerabilities flagged | at least 3 of 4 |

A metric that misses its bar is reported as a miss. 95% Wilson intervals are given for every
count; with n = 16, 6 and 4 they are wide, and the bars are about the tool being useful, not
about beating anything.

gpt-oss-20b is run on the same split if the Groq free-tier budget allows, judged against the
same bars. The comparison between the two is descriptive: with 16 bug tasks, a difference of
fewer than about 4 tasks is within noise and is not reported as one model being better.

## Rules

- The dev split is used only to check that the harness works and to measure token cost. Nothing
  in the prompt, tools or scoring changes after the held-out run starts.
- The held-out split is run once per model. Runs that end without a submitted review (turn or
  token budget exhausted, provider errors) count as misses on every metric except false alarms,
  where no submission counts as no alarm; how many there were is reported.
- Misses are listed by task id in the results.

## Amendment, 2026-12-08, before any held-out run

Two dev runs with gpt-oss-20b (6 tasks each) showed that it often writes its review as a reply
and never calls submit_review (4 of 6 in each run), including on two tasks where the reply
named the seeded bug correctly. A review that is never submitted cannot be scored, and a reply
is not scored. Two changes, both made before the held-out split was run:

1. The system prompt now says that a review is recorded only through submit_review, and that
   every check must be inside a `def test_...():` function (20b also wrote module-level asserts).
2. A review that ends without calling submit_review is retried once: the run is forked at its
   last model turn (Keel's `fork_run`, so no tool runs again) with guidance to submit now. The
   fork is scored; its tokens are added to the task's. The number of tasks that needed this
   retry, and the number submitted without it, are reported next to the bars.

A third dev run, with gpt-oss-120b, submitted 0 of 6 even with the retry. Two causes, both seen in
the step logs: it named the comment field `message` where the schema said `body`, so Groq
rejected the call; and it wrote the whole submit_review argument object, including the long test
file, as reply text instead of a tool call. A third change, also before any held-out run:

3. The comment field is now `message`, and submit_review no longer takes the test file. The tests
   saved with a review are the last file the agent ran with run_tests (the latest one pytest
   could collect, if any could). So every submitted test file has been run in the sandbox, and
   the submit call is short.

The bars and metrics above are unchanged. A submitted "approve" whose reply text describes a
bug still counts as a miss: only the submitted tests and comments are scored.
