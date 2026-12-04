import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

process.env.KEEL_TRIALS_FILE = path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures", "trials.json");
const { readTrial, screeningGrade } = await import("../src/agents/trials.js");

describe("trial screening", () => {
  it("maps the final answer line to a TREC CT grade", () => {
    expect(screeningGrade("Criterion: ...\nAnswer: eligible")).toBe(2);
    expect(screeningGrade("Answer: Excluded")).toBe(1);
    expect(screeningGrade("answer: not relevant")).toBe(0);
    expect(screeningGrade("I think eligible?\nAnswer: not relevant")).toBe(0);
    expect(screeningGrade("no answer line")).toBeNull();
  });

  it("reads a trial with readable age limits and both criteria sections", async () => {
    const out = (await readTrial.run!({} as never, { nct: "NCT00000001" })) as string;
    expect(out).toContain("Minimum age: 18 years");
    expect(out).toContain("Maximum age: 6 months");
    expect(out).toContain("EXCLUSION CRITERIA:\nPregnancy");
  });

  it("tells the model when a trial is not in the set", async () => {
    await expect(readTrial.run!({} as never, { nct: "NCT99999999" })).rejects.toThrow(/No trial/);
  });
});
