export type TimelineSide = "A" | "B";

export type RunPhase =
  | "idle"
  | "starting"
  | "ready"
  | "finished"
  | "stopped"
  | "stopping"
  | "syncing"
  | "cancelling"
  | "error";

export type Playback = "paused" | "playing" | "scrubbing";

export type TimelineDraft = {
  promptA: string;
  promptB: string;
  sides: "A" | "AB";
  temperature: number;
  topK: number;
  topP: number;
  seedHex: string;
  maxNewTokens: number;
};

export type DraftField = keyof TimelineDraft;

export type NodeAddress = {
  runId: number;
  side: TimelineSide;
  branchId: string;
  nodeId: string;
};

export type TokenChip = {
  address: NodeAddress;
  tokenId: number;
  label: string;
  position: number;
  /** prompt is neutral, past is filled, current is the cursor, future is dim. */
  zone: "prompt" | "past" | "current" | "future";
};

export type SideTermination = {
  reason: "eos" | "limit" | "stop";
  limitCause?: "user" | "context";
  atNodeId: string;
};

export type SideView = {
  side: TimelineSide;
  branchId: string;
  promptLength: number;
  generated: number;
  tipId: string;
  rngAfterHex: string;
  termination: SideTermination | null;
  status: "live" | "ended" | "stopped" | "missing" | "unavailable";
  endNote: string | null;
  cursor: { k: number; position: number | null; missing: boolean };
  chips: TokenChip[];
};

export type PreviewSlot = {
  status: "empty" | "pending" | "ready" | "missing";
  requestId: number | null;
  capture?: unknown;
};

export type TimelineSnapshot = {
  phase: RunPhase;
  playback: Playback;
  confirmedMode: "idle" | "playing" | "paused";
  intention: "play" | "pause" | null;
  runId: number | null;
  revision: number;
  k: number;
  K: number;
  kMin: number;
  rate: number;
  followLive: boolean;
  scrub: { frozenKMin: number; frozenKMax: number } | null;
  draft: TimelineDraft;
  draftErrors: Partial<Record<DraftField, string>>;
  activeConfig: TimelineDraft | null;
  draftDirty: boolean;
  filtersEnabled: boolean;
  vocabSize: number | null;
  contextLimit: number;
  sides: Partial<Record<TimelineSide, SideView>>;
  error: string | null;
  fieldError: { side?: TimelineSide; message: string } | null;
  stepInFlight: boolean;
  actions: {
    generate: boolean;
    play: boolean;
    pause: boolean;
    stop: boolean;
    restart: boolean;
    cancel: boolean;
    previous: boolean;
    next: boolean;
  };
  preview: Record<TimelineSide, PreviewSlot>;
};

export type TimelineAction =
  | { type: "editDraft"; patch: Partial<TimelineDraft> }
  | { type: "generate" }
  | { type: "play" }
  | { type: "pause" }
  | { type: "stop" }
  | { type: "restart" }
  | { type: "cancel" }
  | { type: "previous" }
  | { type: "next" }
  | { type: "selectNode"; address: NodeAddress }
  | { type: "beginScrub" }
  | { type: "updateScrub"; k: number }
  | { type: "endScrub" }
  | { type: "followLive"; value: boolean }
  | { type: "setRate"; tokensPerSecond: number };

export type FrameSide = {
  endStep?: number;
  address: NodeAddress | null;
  position: number | null;
  status: "ready" | "missing" | "ended" | "stopped";
};

/** Cursor publication for GC.4.3. It does not include a capture. */
export type TimelineFrame = {
  runId: number | null;
  cursorVersion: number;
  k: number;
  A: FrameSide | null;
  B: FrameSide | null;
};

export const DEFAULT_DRAFT: TimelineDraft = {
  promptA: "",
  promptB: "",
  sides: "AB",
  temperature: 0.8,
  topK: 0,
  topP: 0.9,
  seedHex: "0000000000000001",
  maxNewTokens: 64,
};

export const TIMELINE_RATES = [1, 2, 5, 10, 20] as const;

export function normalizeSeed(input: string): { ok: true; hex: string } | { ok: false; error: string } {
  const hex = input.trim().toLowerCase();
  if (!/^[0-9a-f]{1,16}$/.test(hex)) return { ok: false, error: "seed must be 1–16 hex digits" };
  if (BigInt(`0x${hex}`) === 0n) return { ok: false, error: "seed must be non-zero" };
  return { ok: true, hex: hex.padStart(16, "0") };
}

export function validateDraft(
  draft: TimelineDraft,
  vocabSize: number | null,
): Partial<Record<DraftField, string>> {
  const errors: Partial<Record<DraftField, string>> = {};
  if (draft.sides === "A" || draft.sides === "AB") {
    if (!draft.promptA.trim()) errors.promptA = "prompt A is required";
  }
  if (draft.sides === "AB" && !draft.promptB.trim()) errors.promptB = "prompt B is required";
  if (!Number.isFinite(draft.temperature) || draft.temperature < 0) errors.temperature = "temperature must be finite and ≥ 0";
  const vocab = vocabSize ?? 512;
  if (!Number.isInteger(draft.topK) || draft.topK < 0 || draft.topK > vocab) errors.topK = `topK must be an integer from 0 to ${vocab}`;
  if (!(draft.topP > 0) || draft.topP > 1) errors.topP = "topP must be in (0, 1]";
  if (!normalizeSeed(draft.seedHex).ok) errors.seedHex = "seed must be 1–16 non-zero hex digits";
  if (!Number.isInteger(draft.maxNewTokens) || draft.maxNewTokens < 1 || draft.maxNewTokens > 511) {
    errors.maxNewTokens = "max new tokens must be an integer from 1 to 511";
  }
  if (vocabSize == null) errors.topK = errors.topK ?? "vocabulary is not ready";
  return errors;
}
