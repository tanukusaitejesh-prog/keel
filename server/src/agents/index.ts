import { AgentRegistry } from "../core/define.js";
import { analyst } from "./analyst.js";
import { docsAgent } from "./docs.js";
import { researcher, wikiResearcher } from "./research.js";
import { trialScreener, trialScreenerV1 } from "./trials.js";

export const registry = () => new AgentRegistry([analyst, researcher, wikiResearcher, docsAgent, trialScreener, trialScreenerV1]);
