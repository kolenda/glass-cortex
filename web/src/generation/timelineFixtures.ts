import { DEFAULT_DRAFT, type NodeAddress, type TimelineSnapshot, type TokenChip } from "./timelineTypes.ts";

const previewEmpty = {
  A: { status: "empty" as const, requestId: null },
  B: { status: "empty" as const, requestId: null },
};

const idleActions = {
  generate: false,
  play: false,
  pause: false,
  stop: false,
  restart: false,
  cancel: false,
  previous: false,
  next: false,
};

function addr(runId: number, side: "A" | "B", nodeId: string, branchId?: string): NodeAddress {
  return { runId, side, branchId: branchId ?? (side === "A" ? "bA" : "bB"), nodeId };
}

function chip(
  runId: number,
  side: "A" | "B",
  nodeId: string,
  tokenId: number,
  label: string,
  position: number,
  zone: TokenChip["zone"],
): TokenChip {
  return {
    address: addr(runId, side, nodeId),
    tokenId,
    label,
    position,
    zone,
  };
}

export const FIXTURE_PROMPT_A = "Once upon a time there was a little dog.";
export const FIXTURE_PROMPT_B = "Once upon a time there was a little cat.";

const GEN_LABELS_A = [
  "He",
  "loved",
  "to",
  "run",
  "through",
  "the",
  "green",
  "meadow",
  "every",
  "morning",
  "and",
  "chase",
  "bright",
  "butterflies",
  "until",
  "the",
  "sun",
  "rose",
  "high",
  "above",
  "the",
  "hills",
  "near",
  "home",
];
const GEN_LABELS_B = [
  "She",
  "liked",
  "to",
  "sit",
  "on",
  "the",
  "soft",
  "windowsill",
  "and",
  "watch",
  "birds",
  "land",
  "on",
  "the",
  "fence",
  "while",
  "the",
  "house",
  "grew",
  "quiet",
  "in",
  "the",
  "afternoon",
  "light",
];

function promptWords(text: string): string[] {
  return text.trim().split(/\s+/);
}

function zoneFor(promptLength: number, position: number, cursorK: number): TokenChip["zone"] {
  const nodeK = position - (promptLength - 1);
  if (nodeK === cursorK) return "current";
  if (position < promptLength) return "prompt";
  if (nodeK < cursorK) return "past";
  return "future";
}

function buildChips(
  runId: number,
  side: "A" | "B",
  prompt: string[],
  generated: string[],
  cursorK: number,
): TokenChip[] {
  const pLen = prompt.length;
  const chips: TokenChip[] = [];
  for (let i = 0; i < pLen; i++) {
    chips.push(chip(runId, side, `p${i}`, 10 + i, prompt[i], i, zoneFor(pLen, i, cursorK)));
  }
  for (let g = 0; g < generated.length; g++) {
    const pos = pLen + g;
    chips.push(chip(runId, side, `g${g}`, 100 + g, generated[g], pos, zoneFor(pLen, pos, cursorK)));
  }
  return chips;
}

function makeStorySide(
  runId: number,
  side: "A" | "B",
  promptText: string,
  genLabels: string[],
  cursorK: number,
) {
  const words = promptWords(promptText);
  const pLen = words.length;
  const generated = genLabels.length;
  const position = pLen - 1 + cursorK;
  const missing = position < 0;
  return {
    side,
    branchId: side === "A" ? "bA" : "bB",
    promptLength: pLen,
    generated,
    tipId: `g${generated - 1}`,
    rngAfterHex: "00000000000000ab",
    termination: null,
    status: "live" as const,
    endNote: null,
    cursor: { k: cursorK, position: missing ? null : position, missing },
    chips: buildChips(runId, side, words, genLabels, cursorK),
  };
}

function storySnapshotBase(
  runId: number,
  cursorK: number,
  playback: "playing" | "paused",
  draftDirty: boolean,
) {
  const wordsA = promptWords(FIXTURE_PROMPT_A);
  const kMin = -(wordsA.length - 1);
  const K = Math.max(GEN_LABELS_A.length, GEN_LABELS_B.length);
  const draft = {
    ...DEFAULT_DRAFT,
    promptA: FIXTURE_PROMPT_A,
    promptB: FIXTURE_PROMPT_B,
    sides: "AB" as const,
    ...(draftDirty ? { temperature: 1.1 } : {}),
  };
  const activeConfig = {
    ...DEFAULT_DRAFT,
    promptA: FIXTURE_PROMPT_A,
    promptB: FIXTURE_PROMPT_B,
    sides: "AB" as const,
  };
  return {
    phase: "ready" as const,
    playback,
    confirmedMode: playback === "playing" ? ("playing" as const) : ("paused" as const),
    intention: null,
    runId,
    revision: 40,
    k: cursorK,
    K,
    kMin,
    rate: 5 as const,
    followLive: playback === "playing",
    scrub: null,
    draft,
    draftErrors: {},
    activeConfig,
    draftDirty,
    filtersEnabled: true,
    vocabSize: 512,
    contextLimit: 512,
    sides: {
      A: makeStorySide(runId, "A", FIXTURE_PROMPT_A, GEN_LABELS_A, cursorK),
      B: makeStorySide(runId, "B", FIXTURE_PROMPT_B, GEN_LABELS_B, cursorK),
    },
    error: null,
    fieldError: null,
    stepInFlight: false,
    actions: {
      generate: true,
      play: playback !== "playing",
      pause: playback === "playing",
      stop: true,
      restart: true,
      cancel: true,
      previous: cursorK > kMin,
      next: cursorK < K,
    },
    preview: { ...previewEmpty },
  };
}

export type TimelineFixtureId =
  | "idle"
  | "playing"
  | "playing-ab"
  | "paused-mid"
  | "paused-history"
  | "scrubbing"
  | "unequal-ab"
  | "eos-a"
  | "long512"
  | "validation"
  | "compact-playing";

export function buildTimelineFixture(id: TimelineFixtureId): TimelineSnapshot {
  switch (id) {
    case "idle":
      return {
        phase: "idle",
        playback: "paused",
        confirmedMode: "idle",
        intention: null,
        runId: null,
        revision: 0,
        k: 0,
        K: 0,
        kMin: 0,
        rate: 5,
        followLive: false,
        scrub: null,
        draft: {
          ...DEFAULT_DRAFT,
          promptA: "Once upon a",
          promptB: "The quick brown",
        },
        draftErrors: {},
        activeConfig: null,
        draftDirty: false,
        filtersEnabled: true,
        vocabSize: 512,
        contextLimit: 512,
        sides: {},
        error: null,
        fieldError: null,
        stepInFlight: false,
        actions: { ...idleActions, generate: true },
        preview: { ...previewEmpty },
      };

    case "playing":
    case "playing-ab":
      return storySnapshotBase(42, 15, "playing", false);

    case "paused-mid":
      return storySnapshotBase(55, 12, "paused", true);

    case "paused-history": {
      const runId = 55;
      return {
        phase: "ready",
        playback: "paused",
        confirmedMode: "paused",
        intention: null,
        runId,
        revision: 20,
        k: -2,
        K: 6,
        kMin: -3,
        rate: 5,
        followLive: false,
        scrub: null,
        draft: {
          ...DEFAULT_DRAFT,
          promptA: "AB",
          sides: "A",
          temperature: 1.1,
        },
        draftErrors: {},
        activeConfig: { ...DEFAULT_DRAFT, promptA: "AB", sides: "A" },
        draftDirty: true,
        filtersEnabled: true,
        vocabSize: 512,
        contextLimit: 512,
        sides: {
          A: {
            side: "A",
            branchId: "bA",
            promptLength: 3,
            generated: 6,
            tipId: "n9",
            rngAfterHex: "00000000000000cd",
            termination: null,
            status: "live",
            endNote: null,
            cursor: { k: -2, position: 0, missing: false },
            chips: [
              chip(runId, "A", "p0", 1, "A", 0, "current"),
              chip(runId, "A", "p1", 2, "B", 1, "prompt"),
              chip(runId, "A", "p2", 3, "␠", 2, "prompt"),
              chip(runId, "A", "n3", 50, "x", 3, "future"),
              chip(runId, "A", "n4", 51, "y", 4, "future"),
              chip(runId, "A", "n5", 52, "z", 5, "future"),
              chip(runId, "A", "n6", 53, "!", 6, "future"),
            ],
          },
        },
        error: null,
        fieldError: null,
        stepInFlight: false,
        actions: {
          generate: true,
          play: true,
          pause: false,
          stop: true,
          restart: true,
          cancel: true,
          previous: true,
          next: true,
        },
        preview: { ...previewEmpty },
      };
    }

    case "scrubbing": {
      const base = buildTimelineFixture("playing");
      return {
        ...base,
        playback: "scrubbing",
        followLive: false,
        k: 1,
        scrub: { frozenKMin: -1, frozenKMax: 4 },
        actions: {
          ...base.actions,
          play: false,
          pause: false,
          previous: false,
          next: false,
        },
      };
    }

    case "unequal-ab": {
      const runId = 77;
      return {
        phase: "ready",
        playback: "paused",
        confirmedMode: "paused",
        intention: null,
        runId,
        revision: 30,
        k: 3,
        K: 5,
        kMin: -4,
        rate: 5,
        followLive: false,
        scrub: null,
        draft: { ...DEFAULT_DRAFT, promptA: "Aa", promptB: "Bbbb", sides: "AB" },
        draftErrors: {},
        activeConfig: { ...DEFAULT_DRAFT, promptA: "Aa", promptB: "Bbbb", sides: "AB" },
        draftDirty: false,
        filtersEnabled: true,
        vocabSize: 512,
        contextLimit: 512,
        sides: {
          A: {
            side: "A",
            branchId: "bA",
            promptLength: 2,
            generated: 3,
            tipId: "a3",
            rngAfterHex: "1",
            termination: null,
            status: "live",
            endNote: null,
            cursor: { k: 3, position: 4, missing: false },
            chips: [
              chip(runId, "A", "a0", 1, "A", 0, "prompt"),
              chip(runId, "A", "a1", 2, "a", 1, "prompt"),
              chip(runId, "A", "a2", 10, "-", 2, "past"),
              chip(runId, "A", "a3", 11, "1", 3, "current"),
            ],
          },
          B: {
            side: "B",
            branchId: "bB",
            promptLength: 4,
            generated: 5,
            tipId: "b8",
            rngAfterHex: "2",
            termination: null,
            status: "live",
            endNote: null,
            cursor: { k: 3, position: 6, missing: false },
            chips: [
              chip(runId, "B", "b0", 3, "B", 0, "past"),
              chip(runId, "B", "b1", 4, "b", 1, "past"),
              chip(runId, "B", "b2", 5, "b", 2, "past"),
              chip(runId, "B", "b3", 6, "b", 3, "past"),
              chip(runId, "B", "b4", 20, "+", 4, "past"),
              chip(runId, "B", "b5", 21, "2", 5, "current"),
              chip(runId, "B", "b6", 22, "x", 6, "future"),
              chip(runId, "B", "b7", 23, "y", 7, "future"),
              chip(runId, "B", "b8", 24, "z", 8, "future"),
            ],
          },
        },
        error: null,
        fieldError: null,
        stepInFlight: false,
        actions: {
          generate: true,
          play: true,
          pause: false,
          stop: true,
          restart: true,
          cancel: true,
          previous: true,
          next: true,
        },
        preview: { ...previewEmpty },
      };
    }

    case "eos-a": {
      const runId = 88;
      return {
        phase: "ready",
        playback: "playing",
        confirmedMode: "playing",
        intention: null,
        runId,
        revision: 40,
        k: 5,
        K: 8,
        kMin: -1,
        rate: 5,
        followLive: true,
        scrub: null,
        draft: { ...DEFAULT_DRAFT, promptA: "X", promptB: "Y", sides: "AB" },
        draftErrors: {},
        activeConfig: { ...DEFAULT_DRAFT, promptA: "X", promptB: "Y", sides: "AB" },
        draftDirty: false,
        filtersEnabled: true,
        vocabSize: 512,
        contextLimit: 512,
        sides: {
          A: {
            side: "A",
            branchId: "bA",
            promptLength: 1,
            generated: 2,
            tipId: "a2",
            rngAfterHex: "1",
            termination: { reason: "eos", atNodeId: "a2" },
            status: "ended",
            endNote: "koniec przy k=2",
            cursor: { k: 5, position: 5, missing: true },
            chips: [
              chip(runId, "A", "a0", 1, "X", 0, "prompt"),
              chip(runId, "A", "a1", 10, "!", 1, "past"),
              chip(runId, "A", "a2", 1, "<eos>", 2, "past"),
            ],
          },
          B: {
            side: "B",
            branchId: "bB",
            promptLength: 1,
            generated: 8,
            tipId: "b8",
            rngAfterHex: "2",
            termination: null,
            status: "live",
            endNote: null,
            cursor: { k: 5, position: 5, missing: false },
            chips: [
              chip(runId, "B", "b0", 2, "Y", 0, "prompt"),
              chip(runId, "B", "b1", 11, "a", 1, "past"),
              chip(runId, "B", "b2", 12, "b", 2, "past"),
              chip(runId, "B", "b3", 13, "c", 3, "past"),
              chip(runId, "B", "b4", 14, "d", 4, "past"),
              chip(runId, "B", "b5", 15, "e", 5, "current"),
              chip(runId, "B", "b6", 16, "f", 6, "future"),
              chip(runId, "B", "b7", 17, "g", 7, "future"),
              chip(runId, "B", "b8", 18, "h", 8, "future"),
            ],
          },
        },
        error: null,
        fieldError: null,
        stepInFlight: false,
        actions: {
          generate: true,
          play: false,
          pause: true,
          stop: true,
          restart: true,
          cancel: true,
          previous: true,
          next: true,
        },
        preview: { ...previewEmpty },
      };
    }

    case "long512": {
      const runId = 99;
      const promptLength = 4;
      const generated = 508;
      const chips: TokenChip[] = [];
      for (let p = 0; p < promptLength; p++) {
        chips.push(chip(runId, "A", `p${p}`, p, String.fromCharCode(65 + p), p, "prompt"));
      }
      const cursorK = 256;
      const cursorPos = promptLength - 1 + cursorK;
      for (let g = 1; g <= generated; g++) {
        const pos = promptLength - 1 + g;
        let zone: TokenChip["zone"] = "past";
        if (pos === cursorPos) zone = "current";
        else if (pos > cursorPos) zone = "future";
        chips.push(chip(runId, "A", `g${g}`, 100 + (g % 200), "t", pos, zone));
      }
      return {
        phase: "ready",
        playback: "paused",
        confirmedMode: "paused",
        intention: null,
        runId,
        revision: 900,
        k: cursorK,
        K: generated,
        kMin: -(promptLength - 1),
        rate: 20,
        followLive: false,
        scrub: null,
        draft: { ...DEFAULT_DRAFT, promptA: "ABCD", sides: "A" },
        draftErrors: {},
        activeConfig: { ...DEFAULT_DRAFT, promptA: "ABCD", sides: "A" },
        draftDirty: false,
        filtersEnabled: true,
        vocabSize: 512,
        contextLimit: 512,
        sides: {
          A: {
            side: "A",
            branchId: "bA",
            promptLength,
            generated,
            tipId: "g508",
            rngAfterHex: "ff",
            termination: null,
            status: "live",
            endNote: null,
            cursor: { k: cursorK, position: cursorPos, missing: false },
            chips,
          },
        },
        error: null,
        fieldError: null,
        stepInFlight: false,
        actions: {
          generate: true,
          play: true,
          pause: false,
          stop: true,
          restart: true,
          cancel: true,
          previous: true,
          next: true,
        },
        preview: { ...previewEmpty },
      };
    }

    case "validation":
      return {
        phase: "idle",
        playback: "paused",
        confirmedMode: "idle",
        intention: null,
        runId: null,
        revision: 0,
        k: 0,
        K: 0,
        kMin: 0,
        rate: 5,
        followLive: false,
        scrub: null,
        draft: {
          ...DEFAULT_DRAFT,
          promptA: "",
          promptB: "",
          temperature: -1,
          topK: 999,
          topP: 0,
          seedHex: "gg",
          maxNewTokens: 0,
        },
        draftErrors: {
          promptA: "prompt A is required",
          promptB: "prompt B is required",
          temperature: "temperature must be finite and ≥ 0",
          topK: "topK must be an integer from 0 to 512",
          topP: "topP must be in (0, 1]",
          seedHex: "seed must be 1–16 non-zero hex digits",
          maxNewTokens: "max new tokens must be an integer from 1 to 511",
        },
        activeConfig: null,
        draftDirty: false,
        filtersEnabled: false,
        vocabSize: 512,
        contextLimit: 512,
        sides: {},
        error: null,
        fieldError: null,
        stepInFlight: false,
        actions: { ...idleActions },
        preview: { ...previewEmpty },
      };

    case "compact-playing":
      return buildTimelineFixture("playing");

    default:
      return buildTimelineFixture("idle");
  }
}

/** Lightweight dispatch for harness: mutates a shallow clone where actions apply. */
export function reduceFixture(
  snap: TimelineSnapshot,
  action: import("./timelineTypes.ts").TimelineAction,
): TimelineSnapshot {
  const next = { ...snap, draft: { ...snap.draft }, actions: { ...snap.actions } };
  switch (action.type) {
    case "editDraft":
      next.draft = { ...next.draft, ...action.patch };
      if (action.patch.sides === "A") delete next.sides.B;
      next.draftDirty =
        next.activeConfig != null && JSON.stringify(next.activeConfig) !== JSON.stringify(next.draft);
      next.filtersEnabled = next.draft.temperature !== 0;
      return next;
    case "followLive":
      next.followLive = action.value;
      if (action.value) next.k = next.K;
      else next.playback = "paused";
      return next;
    case "setRate":
      next.rate = action.tokensPerSecond as TimelineSnapshot["rate"];
      return next;
    case "play":
      next.playback = "playing";
      next.actions.play = false;
      next.actions.pause = true;
      return next;
    case "pause":
      next.playback = "paused";
      next.actions.play = true;
      next.actions.pause = false;
      return next;
    case "previous":
      next.k = Math.max(next.kMin, next.k - 1);
      next.playback = "paused";
      return next;
    case "next":
      next.k = Math.min(next.K, next.k + 1);
      next.playback = "paused";
      return next;
    case "beginScrub":
      next.playback = "scrubbing";
      next.scrub = { frozenKMin: next.kMin, frozenKMax: next.K };
      next.actions.previous = false;
      next.actions.next = false;
      next.actions.play = false;
      next.actions.pause = false;
      return next;
    case "updateScrub":
      if (next.scrub) next.k = Math.min(next.scrub.frozenKMax, Math.max(next.scrub.frozenKMin, action.k));
      return next;
    case "endScrub":
      next.playback = "paused";
      next.scrub = null;
      return next;
    default:
      return next;
  }
}