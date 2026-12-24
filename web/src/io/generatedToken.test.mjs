import { test } from "node:test";
import assert from "node:assert/strict";
import { generatedFollowToken } from "./generatedToken.ts";

const branch = "bA";
function chip(position, tokenId, zone, nodeId = `n${position}`) {
  return { position, tokenId, zone, address: { runId: 7, branchId: branch, nodeId } };
}
function base(over = {}) {
  return {
    shellMode: "generate",
    stage: "prediction",
    dataSide: "A",
    inspectPos: 6,
    source: { kind: "generate", runId: 7, branchId: branch, nodeId: "n6", p: 6 },
    timeline: {
      runId: 7,
      phase: "ready",
      playback: "paused",
      stepInFlight: false,
      side: {
        branchId: branch,
        promptLength: 7,
        chips: [
          chip(5, 100, "prompt", "n5"),
          chip(6, 419, "prompt", "n6"),
          chip(7, 42, "past", "n7"),
        ],
      },
    },
    ...over,
  };
}

test("prompt continuation is never labeled sampled", () => {
  const input = base({
    inspectPos: 5,
    source: { kind: "generate", runId: 7, branchId: branch, nodeId: "n5", p: 5 },
  });
  assert.equal(generatedFollowToken(input), null);
});

test("first generated child after the prompt is accepted", () => {
  assert.equal(generatedFollowToken(base()), 42);
});

test("argmax is never inferred when the next chip is missing", () => {
  const input = base();
  input.timeline.side.chips = input.timeline.side.chips.filter((c) => c.position !== 7);
  assert.equal(generatedFollowToken(input), null);
});

test("compare mode and wrong branch stay unmarked", () => {
  assert.equal(generatedFollowToken(base({ shellMode: "compare" })), null);
  const other = base();
  other.timeline.side.branchId = "bOther";
  assert.equal(generatedFollowToken(other), null);
});
