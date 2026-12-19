import {
  IDLE_STORE_STATE,
  type CoordinatorStats,
  type InspectionFrame,
  type InspectionStoreState,
  type Target,
} from "./inspectionTypes.ts";

export type InspectionStore = {
  getSnapshot(): InspectionStoreState;
  subscribe(listener: () => void): () => void;
  getFrame(): InspectionFrame | null;
  getStats(): CoordinatorStats;
};

export function createInspectionStore(): InspectionStore & {
  publish(next: InspectionStoreState, stats: CoordinatorStats): void;
} {
  let snapshot: InspectionStoreState = IDLE_STORE_STATE;
  let stats: CoordinatorStats = {
    published: 0,
    rejected: 0,
    skipped: 0,
    maxQueue: 0,
    maxInflight: 0,
    inconsistent: 0,
    forwards: 0,
    cacheHits: 0,
    lastManualOk: true,
  };
  const listeners = new Set<() => void>();

  return {
    getSnapshot: () => snapshot,
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    getFrame: () => snapshot.displayed,
    getStats: () => stats,
    publish(next, nextStats) {
      snapshot = next;
      stats = nextStats;
      for (const listener of listeners) listener();
    },
  };
}

export function selectDisplayed(state: InspectionStoreState): InspectionFrame | null {
  return state.displayed;
}

export function selectRequested(state: InspectionStoreState): Target | null {
  return state.requested;
}

export function selectPending(state: InspectionStoreState): boolean {
  return state.pending;
}

export function selectError(state: InspectionStoreState): string | null {
  return state.error;
}

export function selectLagLabel(state: InspectionStoreState): string | null {
  return state.displayed?.lag.label ?? null;
}
