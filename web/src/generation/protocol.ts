import type { Side, Termination, TokenHistory } from "./types.ts";
import { prefixChain, tip } from "./history.ts";

export type GenRunMode = "idle" | "playing" | "paused";

export type BranchResyncSummary = {
  side: Side;
  branchId: string;
  tipId: string;
  rngAfterHex: string;
  tokenCount: number;
  promptLength: number;
  tokenIds: number[];
  nodeIds: string[];
  labels: string[];
  termination: Termination | null;
};

export function labelTokenChain(tokenIds: readonly number[], decode: (prev: number, id: number) => string): string[] {
  const labels: string[] = [];
  let prev = 0;
  for (const id of tokenIds) {
    labels.push(decode(prev, id));
    prev = id;
  }
  return labels;
}

export type RevisionGap = {
  code: "revision-gap";
  expectedRevision: number;
  actualRevision: number;
  branches: BranchResyncSummary[];
};

/**
 * Client sends `lastRevision` from the last applied genDelta.
 * A lower value means missed deltas; respond with revision-gap and branch resync payloads
 * (`tokenIds` along the active branch) so the UI can rebuild history without guessing tokens.
 */
export function noteRevision(
  workerRevision: number,
  lastRevision: number | undefined,
  history: TokenHistory,
  branchIds: { A?: string; B?: string },
  decode?: (prev: number, id: number) => string,
): { ok: true } | { ok: false; gap: RevisionGap } {
  if (lastRevision === undefined) return { ok: true };
  if (lastRevision === workerRevision) return { ok: true };
  if (lastRevision > workerRevision) {
    return {
      ok: false,
      gap: {
        code: "revision-gap",
        expectedRevision: workerRevision,
        actualRevision: lastRevision,
        branches: buildBranchSummaries(history, branchIds, decode),
      },
    };
  }
  return {
    ok: false,
    gap: {
      code: "revision-gap",
      expectedRevision: workerRevision,
      actualRevision: lastRevision,
      branches: buildBranchSummaries(history, branchIds, decode),
    },
  };
}

export function buildBranchSummaries(
  history: TokenHistory,
  branchIds: { A?: string; B?: string },
  decode?: (prev: number, id: number) => string,
): BranchResyncSummary[] {
  const out: BranchResyncSummary[] = [];
  for (const side of ["A", "B"] as const) {
    const branchId = branchIds[side];
    if (!branchId) continue;
    const branch = history.branches.get(branchId);
    const node = tip(history, branchId);
    if (!branch || !node) continue;
    const chain = prefixChain(history, node.id);
    const termination = branch.termination;
    out.push({
      side,
      branchId,
      tipId: node.id,
      rngAfterHex: termination?.rngAfterHex ?? node.rngAfterHex,
      tokenCount: chain.tokenIds.length,
      promptLength: branch.promptLength,
      tokenIds: chain.tokenIds,
      nodeIds: chain.nodeIds,
      labels: decode ? labelTokenChain(chain.tokenIds, decode) : chain.tokenIds.map((id) => String(id)),
      termination,
    });
  }
  return out;
}

export type PreviewAccept = { accept: true } | { accept: false; reason: "stale-run" | "stale-request" };

/** UI uses this before applying genPreview (seek responses can arrive out of order). */
export function acceptPreview(input: {
  activeRunId: number | null;
  runId: number;
  side: Side;
  requestId: number;
  latestSeekRequestId: Partial<Record<Side, number>>;
}): PreviewAccept {
  if (input.activeRunId === null || input.activeRunId !== input.runId) {
    return { accept: false, reason: "stale-run" };
  }
  const latest = input.latestSeekRequestId[input.side];
  if (latest === undefined || latest !== input.requestId) {
    return { accept: false, reason: "stale-request" };
  }
  return { accept: true };
}

export function requestCacheKey(runId: number, requestId: number): string {
  return `${runId}:${requestId}`;
}