import test from "node:test";
import assert from "node:assert/strict";
import { scrubRange, formatEndNote, terminationLabel } from "./timelineUiFormat.ts";

test("scrubRange uses frozen bounds while scrubbing", () => {
  const snap = {
    kMin: -3,
    K: 10,
    scrub: { frozenKMin: -1, frozenKMax: 4 },
  };
  assert.deepEqual(scrubRange(snap), { min: -1, max: 4 });
});

test("scrubRange falls back to live kMin and K", () => {
  const snap = { kMin: -2, K: 7, scrub: null };
  assert.deepEqual(scrubRange(snap), { min: -2, max: 7 });
});

test("formatEndNote translates controller Polish note", () => {
  assert.equal(formatEndNote("koniec przy k=3"), "ended at k=3");
  assert.equal(formatEndNote("custom"), "custom");
});

test("terminationLabel covers eos limit and stop", () => {
  assert.equal(terminationLabel({ reason: "eos", atNodeId: "x" }), "EOS");
  assert.equal(terminationLabel({ reason: "stop", atNodeId: "x" }), "Stop");
  assert.equal(
    terminationLabel({ reason: "limit", atNodeId: "x", limitCause: "context" }),
    "Context limit",
  );
  assert.equal(
    terminationLabel({ reason: "limit", atNodeId: "x", limitCause: "user" }),
    "Token limit",
  );
});