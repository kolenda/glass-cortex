import { rngFromHex, rngToHex } from "./rng.ts";
import type {
  AppendChoiceInput,
  Branch,
  HistoryNode,
  RunIdentity,
  Side,
  Termination,
  TokenHistory,
} from "./types.ts";

function freezeNode(node: HistoryNode): HistoryNode {
  return Object.freeze(node);
}

function cloneHistory(
  base: TokenHistory,
  patch: {
    nodes?: Map<string, HistoryNode>;
    branches?: Map<string, Branch>;
    children?: Map<string, readonly string[]>;
    nextNodeId?: number;
  },
): TokenHistory {
  return Object.freeze({
    identity: base.identity,
    nodes: patch.nodes ?? new Map(base.nodes),
    branches: patch.branches ?? new Map(base.branches),
    children: patch.children ?? new Map(base.children),
    nextNodeId: patch.nextNodeId ?? base.nextNodeId,
  });
}

export function createHistory(identity: RunIdentity): TokenHistory {
  return Object.freeze({
    identity: Object.freeze({ ...identity }),
    nodes: new Map(),
    branches: new Map(),
    children: new Map(),
    nextNodeId: 1,
  });
}

export type PromptBranchResult =
  | { ok: true; history: TokenHistory; branch: Branch }
  | { ok: false; history: TokenHistory; error: string };

export function addPromptBranch(
  history: TokenHistory,
  side: Side,
  branchId: string,
  promptTokenIds: readonly number[],
  seedHex: string,
): PromptBranchResult {
  if (history.branches.has(branchId)) {
    return { ok: false, history, error: `branch ${branchId} already exists` };
  }
  const rngHex = rngToHex(rngFromHex(seedHex));
  const nodes = new Map(history.nodes);
  const children = new Map<string, readonly string[]>(history.children);
  let nextId = history.nextNodeId;
  let parentId: string | null = null;
  let lastNodeId = "";

  for (let position = 0; position < promptTokenIds.length; position++) {
    const id = `n${nextId++}`;
    const node = freezeNode({
      id,
      parentId,
      position,
      tokenId: promptTokenIds[position],
      source: "prompt",
      samplerVersion: null,
      samplerConfig: null,
      rngAfterHex: rngHex,
      interventionRef: null,
    });
    nodes.set(id, node);
    if (parentId !== null) {
      const sibs = [...(children.get(parentId) ?? [])];
      sibs.push(id);
      children.set(parentId, sibs);
    }
    parentId = id;
    lastNodeId = id;
  }

  if (promptTokenIds.length === 0) {
    return { ok: false, history, error: "prompt must contain at least one token" };
  }

  const branch: Branch = Object.freeze({
    id: branchId,
    side,
    promptLength: promptTokenIds.length,
    tipId: lastNodeId,
    termination: null,
  });

  const branches = new Map(history.branches);
  branches.set(branchId, branch);

  return {
    ok: true,
    history: cloneHistory(history, { nodes, branches, children, nextNodeId: nextId }),
    branch,
  };
}

export type AppendChoiceResult =
  | { ok: true; history: TokenHistory; eos: boolean }
  | { ok: false; history: TokenHistory; error: string };

export function appendChoice(
  history: TokenHistory,
  branchId: string,
  choice: AppendChoiceInput,
  expectedTipId: string,
  eosTokenId: number,
): AppendChoiceResult {
  const branch = history.branches.get(branchId);
  if (!branch) {
    return { ok: false, history, error: `unknown branch ${branchId}` };
  }
  if (branch.tipId !== expectedTipId) {
    return { ok: false, history, error: "expectedTipId mismatch" };
  }
  if (branch.termination !== null) {
    return { ok: false, history, error: "branch already terminated" };
  }

  const tipNode = history.nodes.get(branch.tipId);
  if (!tipNode) {
    return { ok: false, history, error: "tip node missing" };
  }

  if (choice.tokenId === eosTokenId) {
    const branches = new Map(history.branches);
    const termination = Object.freeze({
      reason: "eos" as const,
      separatorTokenId: choice.tokenId,
      rngAfterHex: choice.rngAfterHex,
      atNodeId: branch.tipId,
    });
    branches.set(branchId, Object.freeze({ ...branch, termination }));
    return {
      ok: true,
      history: cloneHistory(history, { branches }),
      eos: true,
    };
  }

  const nodes = new Map(history.nodes);
  const children = new Map<string, readonly string[]>(history.children);
  const nextId = history.nextNodeId;
  const id = `n${nextId}`;
  const frozenConfig = Object.freeze({ ...choice.samplerConfig });
  const node = freezeNode({
    id,
    parentId: tipNode.id,
    position: tipNode.position + 1,
    tokenId: choice.tokenId,
    source: choice.source,
    samplerVersion: choice.samplerVersion,
    samplerConfig: frozenConfig,
    rngAfterHex: choice.rngAfterHex,
    interventionRef: null,
  });
  nodes.set(id, node);
  const sibs = [...(children.get(tipNode.id) ?? [])];
  sibs.push(id);
  children.set(tipNode.id, sibs);

  const branches = new Map(history.branches);
  branches.set(
    branchId,
    Object.freeze({
      ...branch,
      tipId: id,
    }),
  );

  return {
    ok: true,
    history: cloneHistory(history, {
      nodes,
      branches,
      children,
      nextNodeId: nextId + 1,
    }),
    eos: false,
  };
}

export type ForkBranchResult =
  | { ok: true; history: TokenHistory; branch: Branch }
  | { ok: false; history: TokenHistory; error: string };

export function forkBranch(
  history: TokenHistory,
  side: Side,
  branchId: string,
  atNodeId: string,
): ForkBranchResult {
  if (history.branches.has(branchId)) {
    return { ok: false, history, error: `branch ${branchId} already exists` };
  }
  const atNode = history.nodes.get(atNodeId);
  if (!atNode) {
    return { ok: false, history, error: `unknown node ${atNodeId}` };
  }
  const branch: Branch = Object.freeze({
    id: branchId,
    side,
    promptLength: atNode.position + 1,
    tipId: atNodeId,
    termination: null,
  });
  const branches = new Map(history.branches);
  branches.set(branchId, branch);
  return {
    ok: true,
    history: cloneHistory(history, { branches }),
    branch,
  };
}

export function tip(history: TokenHistory, branchId: string): HistoryNode | undefined {
  const branch = history.branches.get(branchId);
  if (!branch) {
    return undefined;
  }
  return history.nodes.get(branch.tipId);
}

export function rngAt(history: TokenHistory, branchId: string): string | undefined {
  const node = tip(history, branchId);
  return node?.rngAfterHex;
}

export function nodeAtStep(history: TokenHistory, branchId: string, k: number): HistoryNode | undefined {
  const branch = history.branches.get(branchId);
  if (!branch) {
    return undefined;
  }
  const targetPosition = branch.promptLength - 1 + k;
  let nodeId: string | null = branch.tipId;
  while (nodeId) {
    const node = history.nodes.get(nodeId);
    if (!node) {
      return undefined;
    }
    if (node.position === targetPosition) {
      return node;
    }
    nodeId = node.parentId;
  }
  return undefined;
}

export function prefixChain(
  history: TokenHistory,
  nodeId: string,
): { nodeIds: string[]; tokenIds: number[] } {
  const nodeIds: string[] = [];
  const tokenIds: number[] = [];
  let current: string | null = nodeId;
  while (current) {
    const node = history.nodes.get(current);
    if (!node) break;
    nodeIds.push(node.id);
    tokenIds.push(node.tokenId);
    current = node.parentId;
  }
  nodeIds.reverse();
  tokenIds.reverse();
  return { nodeIds, tokenIds };
}

export function prefixTokenIds(history: TokenHistory, nodeId: string): number[] {
  return prefixChain(history, nodeId).tokenIds;
}

export function nodeOnBranch(history: TokenHistory, branchId: string, nodeId: string): boolean {
  const branch = history.branches.get(branchId);
  if (!branch) return false;
  let current: string | null = branch.tipId;
  while (current) {
    if (current === nodeId) return true;
    const node = history.nodes.get(current);
    if (!node) return false;
    current = node.parentId;
  }
  return false;
}

export function endBranch(
  history: TokenHistory,
  branchId: string,
  termination: Termination,
): { ok: true; history: TokenHistory } | { ok: false; history: TokenHistory; error: string } {
  const branch = history.branches.get(branchId);
  if (!branch) return { ok: false, history, error: `unknown branch ${branchId}` };
  if (branch.termination) return { ok: false, history, error: "branch already terminated" };
  const branches = new Map(history.branches);
  branches.set(
    branchId,
    Object.freeze({
      ...branch,
      termination: Object.freeze({ ...termination }),
    }),
  );
  return { ok: true, history: cloneHistory(history, { branches }) };
}
