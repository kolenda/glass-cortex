import { useSyncExternalStore } from "react";
import type { InspectionStore } from "./inspectionStore.ts";
import { IDLE_STORE_STATE, type InspectionStoreState } from "./inspectionTypes.ts";

const noopSubscribe = () => () => {};

export function useInspectionStore(store: InspectionStore | null): InspectionStoreState {
  return useSyncExternalStore(
    store ? store.subscribe : noopSubscribe,
    store ? store.getSnapshot : () => IDLE_STORE_STATE,
    () => IDLE_STORE_STATE,
  );
}
