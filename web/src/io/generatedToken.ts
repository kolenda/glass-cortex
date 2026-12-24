import type { DistStage } from "./distributionField.ts";

export type GeneratedChip = {
  position: number;
  tokenId: number;
  zone: "prompt" | "past" | "current" | "future" | string;
  address: { runId: number; branchId: string; nodeId: string };
};

export type GeneratedFollowInput = {
  shellMode: "compare" | "generate" | string;
  stage: DistStage | null;
  dataSide: "A" | "B" | "diff";
  inspectPos: number;
  source: {
    kind: string;
    runId?: number;
    branchId?: string;
    nodeId?: string;
    p?: number;
  } | null;
  timeline: {
    runId: number | null;
    phase: string;
    playback: string;
    stepInFlight: boolean;
    side: {
      branchId: string;
      promptLength: number;
      chips: GeneratedChip[];
    } | null;
  };
};

/** Actual next generated token on the inspected branch, or null. Never infers from argmax. */
export function generatedFollowToken(input: GeneratedFollowInput): number | null {
  if (input.shellMode !== "generate") return null;
  if (input.stage !== "prediction") return null;
  if (input.dataSide === "diff") return null;
  const source = input.source;
  if (!source || source.kind !== "generate") return null;
  const { timeline } = input;
  if (timeline.runId == null || source.runId !== timeline.runId) return null;
  if (timeline.phase === "starting" || timeline.phase === "cancelling" || timeline.phase === "syncing") return null;
  const view = timeline.side;
  if (!view || view.branchId !== source.branchId) return null;
  const pos = input.inspectPos;
  if (source.p != null && source.p !== pos) return null;
  const cur = view.chips.find((chip) => chip.position === pos);
  const next = view.chips.find((chip) => chip.position === pos + 1);
  if (!cur || !next) return null;
  if (cur.address.branchId !== view.branchId || next.address.branchId !== view.branchId) return null;
  if (cur.address.runId !== timeline.runId || next.address.runId !== timeline.runId) return null;
  if (source.nodeId && cur.address.nodeId !== source.nodeId) return null;
  if (next.position !== cur.position + 1) return null;
  if (next.zone === "prompt" || next.position < view.promptLength) return null;
  const id = next.tokenId;
  if (!Number.isInteger(id) || id < 0 || id >= 512) return null;
  return id;
}
