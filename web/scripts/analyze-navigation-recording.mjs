/**
 * Summarize exported navigation JSON for GC.3.4A diagnostics.
 * Usage: node scripts/analyze-navigation-recording.mjs path/to/recording.json
 */
import { readFileSync } from "fs";

const path = process.argv[2];
if (!path) {
  console.error("Usage: node scripts/analyze-navigation-recording.mjs <recording.json>");
  process.exit(1);
}

const data = JSON.parse(readFileSync(path, "utf8"));
if (data.format !== "glasscortex.navigationRecording") {
  console.warn("Unexpected format:", data.format);
}

const version = data.version ?? 1;
const events = data.events ?? [];
const lodSeq = [];
const selections = new Set();
const expandAttempts = [];
const rejected = [];
let signChanges = 0;
let lastSign = 0;
let autoFits = 0;
const oscillation = [];

for (const ev of events) {
  if (ev.kind === "meta" && ev.name === "initialState") {
    console.warn("v1 legacy: initialState also emitted as meta event at t=", ev.t);
  }
  if (ev.kind === "state" && ev.field === "lod") {
    lodSeq.push(ev.to);
    if (lodSeq.length >= 4) {
      const tail = lodSeq.slice(-4).join(",");
      if (/(^|,)1,2,1,2($|,)|(^|,)2,3,2,3($|,)/.test(tail)) oscillation.push(tail);
    }
  }
  if (ev.kind === "state" && ev.field === "selection" && ev.to) selections.add(String(ev.to));
  if (ev.kind === "decision" || ev.kind === "navigation") {
    const outcome = ev.outcome ?? ev.decision;
    const reason = ev.reason;
    if (/expand|enter/i.test(outcome)) expandAttempts.push({ t: ev.t, decision: outcome, reason });
    if (/blocked|ignored|hold/i.test(outcome)) rejected.push({ t: ev.t, decision: outcome, reason });
    if (String(outcome).startsWith("up")) expandAttempts.push({ t: ev.t, decision: outcome, reason });
  }
  if (ev.kind === "input") {
    const dir = ev.wheel?.direction ?? ev.input?.direction;
    const s = dir === "in" ? 1 : dir === "out" ? -1 : 0;
    if (s && lastSign && s !== lastSign) signChanges++;
    if (s) lastSign = s;
  }
  if (ev.kind === "camera" && (ev.event === "fit" || ev.phase?.includes("fit"))) autoFits++;
  if (ev.kind === "marker") expandAttempts.push({ t: ev.t, decision: `marker:${ev.label}`, reason: null });
}

const initHdr = data.initialState;
const initMeta = events.find((e) => e.kind === "meta" && e.name === "initialState");

console.log("=== Navigation recording summary ===");
console.log("Version:", version, "exported:", data.exportedAt);
console.log("Replay fidelity:", data.replay?.fidelity ?? "unknown", data.replay?.droppedEvents ? `dropped=${data.replay.droppedEvents}` : "");
if (initMeta && initHdr) {
  console.warn("initialState header differs from meta@t0:", JSON.stringify(initMeta.payload) !== JSON.stringify(initHdr));
}
console.log("finalState present:", Boolean(data.finalState));
const cameraEvents = events.filter((e) => e.kind === "camera").length;
console.log("Camera events:", cameraEvents);
console.log("Events:", events.length, "bytes~", data.byteEstimate);
console.log("\nLOD sequence:", lodSeq.join(" → ") || "(none)");
console.log("Selections:", [...selections].sort().join(", ") || "(none)");
console.log("Expand / enter attempts:", expandAttempts.length);
console.log("Rejected gestures:", rejected.length);
if (rejected.slice(0, 8).length) {
  console.log("  sample rejections:");
  for (const r of rejected.slice(0, 8)) console.log(`  - ${r.t.toFixed(0)}ms ${r.decision}: ${r.reason}`);
}
console.log("Wheel direction changes:", signChanges);
console.log("Automatic cameraFit calls:", autoFits);
console.log("Potential oscillations (4-step):", oscillation.length ? oscillation.join("; ") : "none");