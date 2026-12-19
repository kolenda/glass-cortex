export type RoutedKind =
  | "resolveInspection"
  | "inspectOperation"
  | "inspectTensor"
  | "capturePosition"
  | "genPreview"
  | "genAck"
  | "compare";

export type PendingRead = {
  requestId: number;
  kind: RoutedKind;
  epoch: number;
  runId: number | null;
  cursorVersion: number;
  inspectVersion: number;
  detailVersion: number;
  side: "A" | "B" | null;
  sourceKey: string | null;
  detailPackKey?: string | null;
  slot: "snapshot" | "detail" | "preview";
};

export type RouteDecision =
  | { accept: true; pending: PendingRead }
  | { accept: false; reason: string };

export function createInspectionRouter() {
  const pending = new Map<number, PendingRead>();

  function track(entry: PendingRead): void {
    pending.set(entry.requestId, entry);
  }

  function drop(requestId: number): PendingRead | undefined {
    const hit = pending.get(requestId);
    pending.delete(requestId);
    return hit;
  }

  function clear(): void {
    pending.clear();
  }

  function correlate(
    message: Record<string, unknown>,
    current: { epoch: number; inspectVersion: number; detailVersion: number; runId: number | null },
  ): RouteDecision {
    const requestId = message.requestId;
    if (typeof requestId !== "number") return { accept: false, reason: "missing requestId" };
    const slot = pending.get(requestId);
    if (!slot) return { accept: false, reason: "unknown requestId" };
    if (typeof message.type === "string" && message.type !== slot.kind && !(slot.kind === "genPreview" && message.type === "genAck")) {
      if (!(slot.kind === "genPreview" && message.type === "genPreview")) {
        return { accept: false, reason: "type mismatch" };
      }
    }
    if (slot.epoch !== current.epoch) return { accept: false, reason: "stale epoch" };
    if (slot.runId != null && typeof message.runId === "number" && message.runId !== slot.runId) {
      return { accept: false, reason: "stale run" };
    }
    if (slot.slot === "detail" && slot.detailVersion !== current.detailVersion) {
      return { accept: false, reason: "stale detail" };
    }
    return { accept: true, pending: slot };
  }

  return { track, drop, clear, correlate, size: () => pending.size, pending };
}
