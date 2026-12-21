import { assetBaseUrl } from "../assetUrl.ts";
/**
 * GC.4.3B — live worker coordinator audit.
 */
import { createTimelineController } from "../generation/timelineController.ts";
import { createInspectionCoordinator, frameIsConsistent } from "./inspectionCoordinator.ts";

type Check = { id: string; name: string; pass: boolean; detail: string };

function assert(cond: unknown, message: string): asserts cond {
  if (!cond) throw new Error(message);
}

async function runChecked(list: Check[], id: string, name: string, fn: () => Promise<string>): Promise<void> {
  try {
    list.push({ id, name, pass: true, detail: await fn() });
  } catch (err) {
    list.push({ id, name, pass: false, detail: err instanceof Error ? err.message : String(err) });
  }
}

function consistent(coord: ReturnType<typeof createInspectionCoordinator>) {
  for (const frame of coord.publishedFrames()) {
    if (!frameIsConsistent(frame)) throw new Error(`inconsistent frame ${frame.frameId}`);
  }
}

async function runAudit() {
  const checks: Check[] = [];
  const worker = new Worker(new URL("../worker/inference.worker.ts", import.meta.url), { type: "module" });
  const listeners = new Set<(msg: Record<string, unknown>) => void>();
  worker.onmessage = (ev: MessageEvent<Record<string, unknown>>) => {
    for (const fn of listeners) fn(ev.data);
  };
  const transport = {
    post(message: Record<string, unknown>) {
      worker.postMessage(message);
    },
    subscribe(listener: (message: Record<string, unknown>) => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    now: () => performance.now(),
    schedule(callback: () => void, delayMs: number) {
      const id = setTimeout(callback, delayMs);
      return () => clearTimeout(id);
    },
  };

  worker.postMessage({ type: "init", assetBase: assetBaseUrl() });
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("ready timeout")), 30000);
    const onReady = (msg: Record<string, unknown>) => {
      if (msg.type !== "ready") return;
      clearTimeout(timer);
      listeners.delete(onReady);
      resolve();
    };
    listeners.add(onReady);
  });

  const timeline = createTimelineController(transport, { vocabSize: 512 });
  const coord = createInspectionCoordinator({ transport, timeline });

  try {
    await runChecked(checks, "B1", "Live generate frames stay consistent through play and pause", async () => {
      timeline.dispatch({
        type: "editDraft",
        patch: {
          promptA: "Once upon a time there was a little dog.",
          promptB: "Hello.",
          sides: "AB",
          temperature: 0.8,
          topK: 0,
          topP: 0.9,
          seedHex: "0000000000000001",
          maxNewTokens: 4,
        },
      });
      coord.setMode("generate");
      timeline.dispatch({ type: "generate" });
      const start = performance.now();
      while (performance.now() - start < 20000) {
        const snap = timeline.getSnapshot();
        if (snap.phase === "ready" || snap.phase === "finished") break;
        await new Promise((r) => setTimeout(r, 30));
      }
      timeline.dispatch({ type: "setRate", tokensPerSecond: 20 });
      timeline.dispatch({ type: "play" });
      await new Promise((r) => setTimeout(r, 1200));
      timeline.dispatch({ type: "pause" });
      coord.noteManualTime();
      const waitSnap = performance.now();
      while (performance.now() - waitSnap < 8000) {
        if (coord.store.getSnapshot().displayed?.A.snapshot) break;
        await new Promise((r) => setTimeout(r, 40));
      }
      consistent(coord);
      const stats = coord.getStats();
      assert(stats.inconsistent === 0, "inconsistent frames");
      assert(stats.published >= 1, "no frames published");
      const displayed = coord.store.getSnapshot().displayed;
      assert(displayed, "no displayed frame");
      assert(displayed.A.snapshot, `missing A snapshot pending=${coord.store.getSnapshot().pending} err=${coord.store.getSnapshot().error}`);
      return `published ${stats.published} rejected ${stats.rejected} skipped ${stats.skipped} forwards ${stats.forwards} hits ${stats.cacheHits}`;
    });

    await runChecked(checks, "B2", "Manual rewind publishes the last chosen k", async () => {
      coord.noteManualTime();
      timeline.dispatch({ type: "previous" });
      const want = timeline.getSnapshot().k;
      const waitPrev = performance.now();
      while (performance.now() - waitPrev < 8000) {
        const frame = coord.store.getSnapshot().displayed;
        if (frame && (frame.target.k === want || frame.lag.displayedK === want) && frame.A.snapshot) break;
        await new Promise((r) => setTimeout(r, 40));
      }
      consistent(coord);
      const k = timeline.getSnapshot().k;
      const frame = coord.store.getSnapshot().displayed;
      assert(frame, "missing frame after previous");
      assert(frame.target.k === k || frame.lag.displayedK === k, `frame k ${frame.target.k} vs ${k}`);
      return `k=${k} frame=${frame.frameId}`;
    });

    await runChecked(checks, "B3", "Detail change keeps snapshot and fills traces from cache", async () => {
      const before = coord.store.getSnapshot().displayed;
      const forwardsBefore = coord.getStats().forwards;
      coord.setDetail({ layer: 2, stage: 10, outputIndex: 28, lod: 4 });
      await new Promise((r) => setTimeout(r, 600));
      consistent(coord);
      const after = coord.store.getSnapshot().displayed;
      assert(after?.detail.address?.outputIndex === 28, "detail not applied");
      if (before?.A.snapshot && after?.A.snapshot) {
        assert(before.A.snapshot.position === after.A.snapshot.position, "detail change moved snapshot");
      }
      return `forwards ${forwardsBefore} -> ${coord.getStats().forwards} hits ${coord.getStats().cacheHits}`;
    });

    await runChecked(checks, "B4", "Cancel drops generate frames and Compare can return", async () => {
      timeline.dispatch({ type: "cancel" });
      await new Promise((r) => setTimeout(r, 300));
      coord.setMode("compare");
      const requestId = 9001;
      worker.postMessage({
        type: "compare",
        requestId,
        runId: 21,
        promptA: "Once upon a time there was a little dog.",
        promptB: "Hello.",
      });
      const compared = await new Promise<Record<string, unknown>>((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error("compare timeout")), 60000);
        const onMsg = (msg: Record<string, unknown>) => {
          if (msg.type === "compare" && msg.requestId === requestId) {
            clearTimeout(timer);
            listeners.delete(onMsg);
            resolve(msg);
          }
        };
        listeners.add(onMsg);
      });
      assert(compared.ok, String(compared.error ?? "compare failed"));
      const a = compared.a as { ids: number[]; tokenLabels: string[] };
      const b = compared.b as { ids: number[]; tokenLabels: string[] };
      coord.setCompare({
        runId: 21,
        sessionIdA: Number(compared.sessionIdA),
        sessionIdB: Number(compared.sessionIdB),
        positionA: Number(compared.positionA),
        positionB: Number(compared.positionB),
        snapshotA: compared.snapshotA as never,
        snapshotB: compared.snapshotB as never,
        idsA: a.ids,
        idsB: b.ids,
        labelsA: a.tokenLabels,
        labelsB: b.tokenLabels,
      });
      await new Promise((r) => setTimeout(r, 500));
      consistent(coord);
      const frame = coord.store.getSnapshot().displayed;
      assert(frame?.target.mode === "compare", "not compare");
      assert(frame?.A.snapshot && frame?.B.snapshot, "compare snapshots missing");
      return `compare frame ${frame?.frameId} pA=${frame?.A.source && frame.A.source.kind === "compare" ? frame.A.source.p : "?"}`;
    });
  } finally {
    coord.dispose();
    timeline.dispose();
    worker.terminate();
  }

  return { checks, stats: coord.getStats() };
}

const pending = runAudit();
(window as unknown as { __gcCoordinatorAudit: Promise<{ checks: Check[]; stats: unknown }> }).__gcCoordinatorAudit = pending;
