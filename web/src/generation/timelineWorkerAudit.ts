import { assetBaseUrl } from "../assetUrl.ts";
import { GC41B_FIXTURE } from "./fixture.ts";
import { createTimelineController } from "./timelineController.ts";

type Msg = Record<string, unknown> & { type?: string; kind?: string; command?: string; requestId?: number };

function waitMessage(worker: Worker, pred: (msg: Msg) => boolean, timeoutMs = 30000): Promise<Msg> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      worker.removeEventListener("message", onMessage);
      reject(new Error("timeout"));
    }, timeoutMs);
    const onMessage = (ev: MessageEvent<Msg>) => {
      if (!pred(ev.data)) return;
      clearTimeout(timer);
      worker.removeEventListener("message", onMessage);
      resolve(ev.data);
    };
    worker.addEventListener("message", onMessage);
  });
}

async function audit(): Promise<{ pass: boolean; detail: string }[]> {
  const checks: { pass: boolean; detail: string }[] = [];
  const worker = new Worker(new URL("../worker/inference.worker.ts", import.meta.url), { type: "module" });
  const posts: Msg[] = [];
  const listeners = new Set<(msg: Msg) => void>();
  worker.onmessage = (ev: MessageEvent<Msg>) => {
    for (const fn of listeners) fn(ev.data);
  };
  const fail = (detail: string) => checks.push({ pass: false, detail });
  const ok = (detail: string) => checks.push({ pass: true, detail });
  try {
    worker.postMessage({ type: "init", assetBase: assetBaseUrl() });
    const ready = await waitMessage(worker, (msg) => msg.type === "ready");
    const vocab = Number(ready.vocabSize);
    if (vocab !== 512) fail(`vocab ${vocab}`);
    else ok(`ready vocab ${vocab}`);

    let request = 1;
    const runId = 70;
    worker.postMessage({
      type: "genStart",
      runId,
      requestId: request++,
      side: "A",
      prompt: GC41B_FIXTURE.prompt,
      seedHex: "0000000000000001",
      sampler: { temperature: 0, topK: 0, topP: 1, vocabSize: vocab },
      expectedTipId: null,
      maxNewTokens: 1,
      orderedRequests: true,
    });
    const started = await waitMessage(worker, (msg) => msg.type === "genAck" && msg.command === "genStart");
    const branch = started.branch as { tipId: string; promptLength: number };
    worker.postMessage({
      type: "genStep",
      runId,
      requestId: request++,
      lastRevision: 0,
      expectedTips: { A: branch.tipId },
    });
    const token = await waitMessage(worker, (msg) => msg.type === "genDelta" && msg.kind === "token");
    worker.postMessage({
      type: "genStep",
      runId,
      requestId: request++,
      lastRevision: token.revision,
      expectedTips: { A: token.nodeId },
    });
    const limit = await waitMessage(worker, (msg) => msg.type === "genDelta" && msg.kind === "limit");
    if (limit.limitCause !== "user" || limit.tokenId != null) fail(`limit ${JSON.stringify(limit)}`);
    else ok("worker limit is one user delta and no extra token");
    worker.postMessage({ type: "genCancel", runId, requestId: request++ });
    await waitMessage(worker, (msg) => msg.type === "genAck" && msg.command === "genCancel");

    const seen: Msg[] = [];
    listeners.add((msg) => seen.push(msg));
    const ctrl = createTimelineController(
      {
        post(message) {
          posts.push(message as Msg);
          worker.postMessage(message);
        },
        subscribe(fn) {
          const wrapped = (msg: Msg) => fn(msg);
          listeners.add(wrapped);
          return () => listeners.delete(wrapped);
        },
        now: () => performance.now(),
        schedule(callback, delayMs) {
          const id = setTimeout(callback, delayMs);
          return () => clearTimeout(id);
        },
      },
      { vocabSize: vocab },
    );
    let frames = 0;
    ctrl.subscribeFrame(() => {
      frames += 1;
    });
    ctrl.dispatch({
      type: "editDraft",
      patch: {
        promptA: GC41B_FIXTURE.prompt,
        promptB: "",
        sides: "A",
        temperature: 0,
        topK: 0,
        topP: 1,
        seedHex: "0000000000000001",
        maxNewTokens: 4,
      },
    });
    const before = posts.length;
    ctrl.dispatch({ type: "generate" });
    const deadline = performance.now() + 20000;
    while (performance.now() < deadline && ctrl.getSnapshot().K < 4 && ctrl.getSnapshot().phase !== "finished") {
      await new Promise((resolve) => setTimeout(resolve, 30));
    }
    const first = ctrl.getSnapshot();
    const generatedIds = (snap: typeof first) =>
      snap.sides.A?.chips.filter((chip) => chip.position >= (snap.sides.A?.promptLength ?? 0)).map((chip) => chip.tokenId) ?? [];
    const firstTokens = generatedIds(first);
    const firstRng = first.sides.A?.rngAfterHex;
    if (firstTokens.length !== 4) fail(`expected 4 tokens, got ${firstTokens.join(",")}`);
    else ok(`generated ${firstTokens.join(",")}`);
    const stepsBeforeReplay = posts.slice(before).filter((msg) => msg.type === "genStep").length;
    while (ctrl.getSnapshot().actions.previous) ctrl.dispatch({ type: "previous" });
    ctrl.dispatch({ type: "play" });
    const replayDeadline = performance.now() + 10000;
    while (performance.now() < replayDeadline && ctrl.getSnapshot().k < ctrl.getSnapshot().K) {
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
    const stepsAfter = posts.slice(before).filter((msg) => msg.type === "genStep").length;
    if (stepsAfter !== stepsBeforeReplay) fail(`replay posted ${stepsAfter - stepsBeforeReplay} steps`);
    else ok("replay posted no genStep");
    const replayTokens = generatedIds(ctrl.getSnapshot());
    if (replayTokens.join(",") !== firstTokens.join(",") || ctrl.getSnapshot().sides.A?.rngAfterHex !== firstRng) {
      fail("replay changed ids or rng");
    } else ok("replay kept token ids and rng");
    ctrl.dispatch({ type: "cancel" });
    const cancelDeadline = performance.now() + 5000;
    while (performance.now() < cancelDeadline && ctrl.getSnapshot().phase !== "idle") {
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
    const mark = posts.length;
    ctrl.dispatch({ type: "generate" });
    const secondDeadline = performance.now() + 20000;
    while (performance.now() < secondDeadline && ctrl.getSnapshot().K < 4) {
      await new Promise((resolve) => setTimeout(resolve, 30));
    }
    const second = generatedIds(ctrl.getSnapshot());
    if (second.join(",") !== firstTokens.join(",")) fail(`second run ${second.join(",")} vs ${firstTokens.join(",")}`);
    else ok("second run matches token ids");
    const seeks = posts.slice(mark).filter((msg) => msg.type === "genSeek").length + posts.slice(before, mark).filter((msg) => msg.type === "genSeek").length;
    if (seeks !== 0 || frames < 1) fail(`seeks ${seeks} frames ${frames}`);
    else ok("no capture without a preview request");
    ctrl.dispose();
  } catch (err) {
    fail(err instanceof Error ? err.message : String(err));
  } finally {
    worker.terminate();
  }
  return checks;
}

const pending = audit();
(window as unknown as { __gcTimelineAudit: Promise<{ pass: boolean; detail: string }[]> }).__gcTimelineAudit = pending;
