import { AgentRegistry } from "../core/define.js";
import { analyst } from "./analyst.js";
import { researcher, wikiResearcher } from "./research.js";
import { trialScreener, trialScreenerV1 } from "./trials.js";

export const registry = () => new AgentRegistry([analyst, researcher, wikiResearcher, trialScreener, trialScreenerV1]);
