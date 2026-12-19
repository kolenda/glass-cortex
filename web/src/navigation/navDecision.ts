import { navigation } from "../scene/navigationModel";
import { navDiagnosticsStore } from "./navDiagnosticsStore";
import { enterThreshold } from "../scene/semanticZoom";

export function recordNavDecision(args: {
  gestureId?:number;
  outcome: string;
  reason: string | null;
  cameraMoved: boolean;
  semanticChanged: boolean;
  lodBefore: number;
  lodAfter: number;
  context: string;
  projectedQ: number | null;
  contextQ: number | null;
  qFit: number;
  approach: number;
  wheelSign: number;
  wheelDyPx: number;
  transition: { from: number; to: number; dir: number; t0: number } | null;
  command?: unknown;
  candidateId?: string | null;
}): void {
  const level = args.lodBefore;
  const ent = enterThreshold(level===1&&args.candidateId&&!args.candidateId.startsWith("panel/")?2:level);
  const qFit = args.qFit;
  const tr = args.transition;
  const blockMsRemaining = tr ? Math.max(0, navigation.duration - (performance.now() - tr.t0)) : 0;
  const progress = tr ? Math.min(1, (performance.now() - tr.t0) / navigation.duration) : 1;
  navDiagnosticsStore.recordDecision({
    gestureId: (args.gestureId ?? navDiagnosticsStore.getActiveGestureId()) || null,
    outcome: args.outcome,
    reason: args.reason,
    cameraMoved: args.cameraMoved,
    semanticChanged: args.semanticChanged,
    lodBefore: args.lodBefore,
    lodAfter: args.lodAfter,
    context: args.context,
    parentId: navDiagnosticsStore.snapshot.parentId,
    candidateId: args.candidateId ?? navDiagnosticsStore.snapshot.candidateTargetId,
    projectedQ: args.projectedQ,
    contextQ: args.contextQ,
    qFit,
    enterThreshold: ent,
    exitThreshold: qFit > 0 ? navigation.exitRatio * qFit : null,
    approach: args.approach,
    wheelSign: args.wheelSign,
    wheelDirection: args.wheelDyPx < -2 ? "in" : args.wheelDyPx > 2 ? "out" : "none",
    transition: tr
      ? { from: tr.from, to: tr.to, dir: tr.dir, progress, blockMsRemaining }
      : null,
    command: args.command ?? null,
  });
}