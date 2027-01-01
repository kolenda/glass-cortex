import { englishLagLabel } from "./frameScene.ts";
import { slotStatusLabel } from "./inspectFormat.ts";
import type { InspectionFrame, InspectionStoreState, SlotStatus } from "./inspectionTypes.ts";

export type DataSourceSurface = "scene" | "inspector";

export function dataSourceLabel(args: {
  surface: DataSourceSurface;
  shellMode: "compare" | "generate";
  generateLive: boolean;
  hasCompare: boolean;
  state: InspectionStoreState;
}): { text: string; lag: string | null; testId: string } {
  const prefix = args.surface === "scene" ? "Scene data" : "Inspector data";
  const testId = args.surface === "scene" ? "scene-data-source" : "inspector-data-source";
  if (args.shellMode !== "generate" || !args.generateLive) {
    if (args.hasCompare) return { text: `${prefix}: last comparison`, lag: null, testId };
    return { text: `${prefix}: no comparison`, lag: null, testId };
  }
  const frame = args.state.displayed;
  const lag =
    englishLagLabel(frame?.lag.displayedK ?? null, frame?.lag.requestedK ?? null) ??
    (frame?.lag.label ? frame.lag.label.replace(/^Widok /, "Displaying ").replace(/ · oczekiwanie na /, " · waiting for ") : null);
  if (lag) return { text: `${prefix}: live generation`, lag, testId };
  if (frame?.A.status === "held" || frame?.B.status === "held") {
    return { text: `${prefix}: live generation · waiting for refresh`, lag: null, testId };
  }
  if (frame?.target.A.pinned || frame?.target.B.pinned) {
    return { text: `${prefix}: live generation · pinned end`, lag: null, testId };
  }
  if (args.state.error) return { text: `${prefix}: live generation · error`, lag: args.state.error, testId };
  return { text: `${prefix}: live generation`, lag: null, testId };
}

export type SideBadge = {
  side: "A" | "B";
  status: SlotStatus;
  label: string;
  held: boolean;
};

export function sideBadgesFromFrame(frame: InspectionFrame | null): SideBadge[] {
  if (!frame) return [];
  return (["A", "B"] as const).map((side) => {
    const slot = frame[side];
    return {
      side,
      status: slot.status,
      label: slotStatusLabel(slot.status, slot.reason),
      held: slot.status === "held",
    };
  });
}

export function detailBadgeFromFrame(frame: InspectionFrame | null): { status: SlotStatus; label: string } | null {
  if (!frame) return null;
  const d = frame.detail;
  return { status: d.status, label: slotStatusLabel(d.status, d.reason) };
}
