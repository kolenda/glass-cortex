import assert from "node:assert/strict";
import { softmaxDistribution, top5FromDistribution } from "./distribution.ts";

const logits = Array.from({ length: 512 }, (_, i) => (i === 42 ? 4 : -1));
const d = softmaxDistribution(logits);
let sum = 0;
for (let i = 0; i < d.probs.length; i++) sum += d.probs[i];
assert.ok(Math.abs(sum - 1) < 1e-10);
const top = top5FromDistribution(d, (id) => `t${id}`);
assert.equal(top[0].id, 42);