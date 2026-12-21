import { assetBaseUrl } from "../assetUrl.ts";
/**
 * GC.4.3R3 — production inference.worker embind audit (Compare, capture, KV/weights via ops, FD).
 * R3.2: embind ledger balance when instrumentation is patched into the worker module.
 */
const PROMPT_A = "Once upon a time there was a little dog named Max.";
const PROMPT_B = "Hello.";

type Row = { pass: boolean; name: string; detail: string };
type LedgerSnap = {
  live: number;
  doubleDelete: number;
  deleteErrors: number;
  balance: number;
  liveKinds: Record<string, number>;
};

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

function waitFor(match: (data: Record<string, unknown>) => boolean, timeoutMs = 120_000): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => reject(new Error("worker timeout")), timeoutMs);
    const onMsg = (ev: MessageEvent) => {
      const data = ev.data as Record<string, unknown>;
      if (data?.type === "error") {
        worker.removeEventListener("message", onMsg);
        clearTimeout(timer);
        reject(new Error(String(data.message)));
        return;
      }
      if (match(data)) {
        worker.removeEventListener("message", onMsg);
        clearTimeout(timer);
        resolve(data);
      }
    };
    worker.addEventListener("message", onMsg);
  });
}

const worker = new Worker(new URL("./inference.worker.ts", import.meta.url), { type: "module" });
let ledgerEnabled = false;

async function ledgerSnap(): Promise<LedgerSnap | null> {
  const requestId = (Math.random() * 1e9) | 0;
  const pending = waitFor(
    (d) => d.type === "__gcLedgerSnap" && d.requestId === requestId,
    10_000,
  );
  worker.postMessage({ type: "__gcLedgerSnap", requestId });
  try {
    const msg = await pending;
    return msg.snap as LedgerSnap;
  } catch {
    return null;
  }
}

function expectLedger(checks: Row[], name: string, snap: LedgerSnap | null, opts?: { require?: boolean }) {
  if (!snap) {
    if (opts?.require) checks.push({ pass: false, name, detail: "ledger not installed" });
    return;
  }
  const ok = snap.live === 0 && snap.doubleDelete === 0 && snap.deleteErrors === 0;
  checks.push({
    pass: ok,
    name,
    detail: `live=${snap.live} balance=${snap.balance} dd=${snap.doubleDelete} de=${snap.deleteErrors} kinds=${JSON.stringify(snap.liveKinds)}`,
  });
}

async function runCompare(runId: number, requestId = runId) {
  worker.postMessage({ type: "compare", runId, requestId, promptA: PROMPT_A, promptB: PROMPT_B });
  const cmp = await waitFor((d) => d.type === "compare" && d.requestId === requestId);
  assert(cmp.ok === true, String(cmp.error ?? "compare failed"));
  return cmp;
}

async function runAudit() {
  const checks: Row[] = [];
  const cycles: unknown[] = [];
  const ledger: { points: { name: string; snap: LedgerSnap }[] } = { points: [] };

  worker.postMessage({ type: "init", assetBase: assetBaseUrl() });
  await waitFor((d) => d.type === "ready");

  const probe = await ledgerSnap();
  ledgerEnabled = probe != null;
  if (probe) ledger.points.push({ name: "after init", snap: probe });

  let lastCompare: Record<string, unknown> | null = null;
  let baselineFloatCount: number | null = null;
  let posA = 15;
  let posB = 4;

  const ledgerCompare = await runCompare(4100, 4100);
  expectLedger(checks, "ledger after Compare", await ledgerSnap(), { require: ledgerEnabled });
  posA = ledgerCompare.positionA as number;
  posB = ledgerCompare.positionB as number;

  for (let cycle = 1; cycle <= 20; cycle++) {
    const runId = 5000 + cycle;
    const requestId = runId;
    try {
      const cmp = await runCompare(runId, requestId);
      const snapA = cmp.snapshotA as { floatCount: number; values: Float32Array };
      assert(snapA && snapA.values?.length > 0, "missing snapshot A");
      if (baselineFloatCount == null) baselineFloatCount = snapA.floatCount;
      assert(snapA.floatCount === baselineFloatCount, `floatCount drift cycle ${cycle}`);
      lastCompare = cmp;
      posA = cmp.positionA as number;
      posB = cmp.positionB as number;
      cycles.push({ cycle, runId, floatCount: snapA.floatCount });
      checks.push({ pass: true, name: `compare cycle ${cycle}`, detail: `floatCount=${snapA.floatCount}` });
    } catch (err) {
      checks.push({
        pass: false,
        name: `compare cycle ${cycle}`,
        detail: err instanceof Error ? err.message : String(err),
      });
      break;
    }
  }

  if (lastCompare) {
    const lastRunId = (cycles.at(-1) as { runId: number }).runId;

    try {
      worker.postMessage({
        type: "capturePosition",
        runId: lastRunId,
        requestId: 9001,
        revision: 1,
        sessionId: lastCompare.sessionIdA as number,
        position: posA,
      });
      const cap = await waitFor((d) => d.type === "capturePosition" && d.requestId === 9001);
      assert(cap.ok === true, String(cap.error));
      checks.push({ pass: true, name: "capturePosition", detail: `p=${posA}` });
    } catch (err) {
      checks.push({
        pass: false,
        name: "capturePosition",
        detail: err instanceof Error ? err.message : String(err),
      });
    }

    try {
      worker.postMessage({ type: "runOperationsVerify", runId: lastRunId, requestId: 9002 });
      const ops = await waitFor((d) => d.type === "runOperationsVerify" && d.requestId === 9002, 180_000);
      assert(ops.ok === true, "runOperationsVerify failed");
      checks.push({
        pass: true,
        name: "runOperationsVerify",
        detail: `cases=${(ops.report as { cases?: unknown[] })?.cases?.length ?? "?"}`,
      });
    } catch (err) {
      checks.push({
        pass: false,
        name: "runOperationsVerify",
        detail: err instanceof Error ? err.message : String(err),
      });
    }

    try {
      worker.postMessage({
        type: "computeFibers",
        runId: lastRunId,
        positionA: posA,
        positionB: posB,
        sides: "AB",
      });
      const fd = await waitFor((d) => d.type === "sensitivityDone" && d.runId === lastRunId, 300_000);
      assert(fd.ok === true, String(fd.error));
      const lenA = (fd.sensitivityA as Float32Array | undefined)?.length ?? 0;
      assert(lenA > 0, "empty sensitivity");
      checks.push({ pass: true, name: "computeFibers", detail: `lenA=${lenA}` });
      expectLedger(checks, "ledger after FD complete", await ledgerSnap(), { require: ledgerEnabled });
    } catch (err) {
      checks.push({
        pass: false,
        name: "computeFibers",
        detail: err instanceof Error ? err.message : String(err),
      });
    }

    try {
      const cancelRunId = 5999;
      await runCompare(cancelRunId, cancelRunId);
      worker.postMessage({
        type: "computeFibers",
        runId: cancelRunId,
        positionA: posA,
        positionB: posB,
        sides: "AB",
      });
      worker.postMessage({ type: "cancel", runId: cancelRunId });
      const fdCancel = await waitFor(
        (d) => d.type === "sensitivityDone" && d.runId === cancelRunId,
        300_000,
      );
      assert(fdCancel.ok === false || fdCancel.error === "cancelled", "cancel not honoured");
      checks.push({ pass: true, name: "FD cancel", detail: String(fdCancel.error ?? "ok=false") });
      expectLedger(checks, "ledger after FD cancel", await ledgerSnap(), { require: ledgerEnabled });
    } catch (err) {
      checks.push({
        pass: false,
        name: "FD cancel",
        detail: err instanceof Error ? err.message : String(err),
      });
    }

    for (let i = 1; i <= 20; i++) {
      const runId = 7000 + i;
      try {
        await runCompare(runId, runId);
        worker.postMessage({
          type: "computeFibers",
          runId,
          positionA: posA,
          positionB: posB,
          sides: "AB",
        });
        worker.postMessage({ type: "cancel", runId });
        await waitFor((d) => d.type === "sensitivityDone" && d.runId === runId, 300_000);
        const snap = await ledgerSnap();
        if (snap) ledger.points.push({ name: `fd+cancel ${i}`, snap });
        expectLedger(checks, `ledger FD+cancel cycle ${i}`, snap, { require: ledgerEnabled });
      } catch (err) {
        checks.push({
          pass: false,
          name: `FD+cancel cycle ${i}`,
          detail: err instanceof Error ? err.message : String(err),
        });
        break;
      }
    }

    try {
      const recoveryRunId = 7999;
      await runCompare(recoveryRunId, recoveryRunId);
      worker.postMessage({
        type: "computeFibers",
        runId: recoveryRunId,
        positionA: posA,
        positionB: posB,
        sides: "AB",
      });
      const fd2 = await waitFor((d) => d.type === "sensitivityDone" && d.runId === recoveryRunId, 300_000);
      assert(fd2.ok === true, String(fd2.error));
      const len = (fd2.sensitivityA as Float32Array | undefined)?.length ?? 0;
      assert(len > 0, "recovery FD empty");
      checks.push({ pass: true, name: "FD after cancels", detail: `lenA=${len}` });
      expectLedger(checks, "ledger after FD recovery", await ledgerSnap(), { require: ledgerEnabled });
    } catch (err) {
      checks.push({
        pass: false,
        name: "FD after cancels",
        detail: err instanceof Error ? err.message : String(err),
      });
    }

    try {
      const staleRunId = 8888;
      await runCompare(staleRunId, staleRunId);
      worker.postMessage({
        type: "computeFibers",
        runId: staleRunId - 1,
        positionA: posA,
        positionB: posB,
        sides: "AB",
      });
      const stale = await waitFor((d) => d.type === "sensitivityDone" && d.runId === staleRunId - 1, 30_000);
      assert(stale.ok === false, "stale should fail");
      checks.push({ pass: true, name: "stale FD error", detail: String(stale.error) });
      expectLedger(checks, "ledger after stale FD error", await ledgerSnap(), { require: ledgerEnabled });
    } catch (err) {
      checks.push({
        pass: false,
        name: "stale FD error",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  }

  const finalSnap = await ledgerSnap();
  if (finalSnap) ledger.points.push({ name: "final", snap: finalSnap });

  worker.terminate();
  return { checks, cycles, baselineFloatCount, ledger, ledgerEnabled };
}

const pending = runAudit();
(window as unknown as { __gcWorkerEmbindAudit: Promise<unknown> }).__gcWorkerEmbindAudit = pending;