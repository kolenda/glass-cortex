import { useSyncExternalStore } from "react";
import { navDiagnosticsStore } from "./navDiagnosticsStore";
import type { NavDiagnosticsSettings } from "./navDiagnosticsTypes";

export function useNavDiagnosticsSettings(): NavDiagnosticsSettings {
  return useSyncExternalStore(
    (fn) => navDiagnosticsStore.subscribe(fn),
    () => navDiagnosticsStore.settings,
    () => navDiagnosticsStore.settings,
  );
}