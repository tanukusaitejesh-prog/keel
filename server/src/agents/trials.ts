import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineAgent, defineTool } from "../core/define.js";
import { ToolError } from "../core/types.js";

/**
 * Trial eligibility screening. The agent reads one trial's criteria and decides whether
 * the patient in the note is eligible, excluded, or the trial is not relevant to them.
 *
 * Trials come from a JSON file written by retrieval/trialmatch/screening.py (TREC CT judged
 * trials, ClinicalTrials.gov 2021 snapshot). Override with KEEL_TRIALS_FILE.
 */
interface TrialDoc {
  nct: string;
  title: string;
  conditions: string[];
  gender: string;
  min_age: number | null;
  max_age: number | null;
  inclusion: string;
  exclusion: string;
}

const here = path.dirname(fileURLToPath(import.meta.url));
let trials: Map<string, TrialDoc> | null = null;
function trialStore(): Map<string, TrialDoc> {
  if (!trials) {
    const file = process.env.KEEL_TRIALS_FILE ?? path.resolve(here, "../../../retrieval/results/screening/trials.json");
    const docs = JSON.parse(readFileSync(file, "utf8")) as TrialDoc[];
    trials = new Map(docs.map((d) => [d.nct, d]));
  }
  return trials;
}

const age = (y: number | null) => (y === null ? "none" : y < 1 ? `${Math.round(y * 12)} months` : `${Math.round(y * 10) / 10} years`);

export const readTrial = defineTool({
  name: "read_trial",
  description: "Read a clinical trial's title, conditions, age and sex limits, and its full inclusion and exclusion criteria.",
  effect: "read",
  maxOutputChars: 9000,
  input: z.object({ nct: z.string().regex(/^NCT\d{8}$/).describe("The trial id, e.g. NCT01234567") }),
  async run(_ctx, { nct }) {
    const t = trialStore().get(nct);
    if (!t) throw new ToolError(`No trial ${nct} in the screening set.`);
    return [
      `${t.nct}: ${t.title}`,
      `Conditions: ${t.conditions.join("; ") || "(none listed)"}`,
      `Sex: ${t.gender}. Minimum age: ${age(t.min_age)}. Maximum age: ${age(t.max_age)}.`,
      `INCLUSION CRITERIA:\n${t.inclusion || "(none listed)"}`,
      `EXCLUSION CRITERIA:\n${t.exclusion || "(none listed)"}`,
    ].join("\n");
  },
});

/**
 * v2, written after reading v1's errors on the first 30 cases: v1 called 5 of 10 "not
 * relevant" trials "excluded", because it stopped at the first exclusion criterion the
 * patient matched without checking that the trial studies the patient's condition at
 * all. v2 makes relevance an explicit first step. Compared on a held-out set of 30 cases
 * from topics v1's errors were not read on (evals/screening.ts --cases ...cases_heldout.json).
 */
export const SCREENER_SYSTEM = `You screen patients for clinical trials.
You get a patient note and one trial id. Call read_trial once, then work in two steps.

Step 1, relevance. From the trial's title, conditions and inclusion criteria, name the condition the trial enrols people for.
Does the patient have that condition (or the exact population the trial targets)? Having some other condition that appears in the exclusion list does not make a trial relevant.
If the patient does not have it, the answer is "not relevant" and you stop.

Step 2, only for a relevant trial: check age and sex limits and the criteria.
- eligible: no inclusion criterion is clearly unmet and no exclusion criterion clearly applies.
- excluded: an inclusion criterion is clearly not met or an exclusion criterion clearly applies.

Judge only from facts in the note. If the note says nothing about a criterion, do not count it against the patient.
Reply in at most four lines: the condition the trial enrols for and whether the patient has it, the decisive criterion quoted from the trial (if step 2 was reached), then a final line "Answer: eligible", "Answer: excluded" or "Answer: not relevant".`;

/** v1, kept unchanged for the comparison. */
export const SCREENER_SYSTEM_V1 = `You screen patients for clinical trials.
You get a patient note and one trial id. Call read_trial once, then compare the note with the trial.

Decide one label:
- eligible: the patient has the condition the trial studies, fits its age and sex limits, and no exclusion criterion clearly applies.
- excluded: the trial is about the patient's condition, but an inclusion criterion is clearly not met or an exclusion criterion clearly applies.
- not relevant: the trial does not study any condition the patient has.

Judge only from facts in the note. If the note says nothing about a criterion, do not count it against the patient.
Reply in at most four lines: the decisive criterion quoted from the trial, one line of reasoning, then a final line "Answer: eligible", "Answer: excluded" or "Answer: not relevant".`;

export const trialScreener = defineAgent({
  name: "trial_screener",
  description: "Decides whether a patient is eligible for, excluded from, or not relevant to one clinical trial.",
  model: "groq:openai/gpt-oss-120b",
  reasoningEffort: "low",
  maxTurns: 4,
  maxTokens: 20_000,
  maxOutputTokens: 1024,
  system: SCREENER_SYSTEM,
  tools: [readTrial],
});

export const trialScreenerV1 = defineAgent({
  name: "trial_screener_v1",
  description: "First version of trial_screener (no explicit relevance step), kept for comparison.",
  model: "groq:openai/gpt-oss-120b",
  reasoningEffort: "low",
  maxTurns: 4,
  maxTokens: 20_000,
  maxOutputTokens: 1024,
  system: SCREENER_SYSTEM_V1,
  tools: [readTrial],
});

/** Parse "Answer: ..." into a TREC CT grade: 2 eligible, 1 excluded, 0 not relevant. */
export function screeningGrade(text: string): 0 | 1 | 2 | null {
  const m = [...text.matchAll(/answer\s*:\s*(.+)/gi)].at(-1);
  const a = (m?.[1] ?? "").toLowerCase();
  if (a.includes("not relevant")) return 0;
  if (a.includes("excluded")) return 1;
  if (a.includes("eligible")) return 2;
  return null;
}
