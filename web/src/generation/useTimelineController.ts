import { useSyncExternalStore } from "react";
import type { TimelineController } from "./timelineController.ts";
import { DEFAULT_DRAFT, type TimelineSnapshot } from "./timelineTypes.ts";

export const IDLE_TIMELINE_SNAPSHOT: TimelineSnapshot = {
  phase: "idle",
  playback: "paused",
  confirmedMode: "idle",
  intention: null,
  runId: null,
  revision: 0,
  k: 0,
  K: 0,
  kMin: 0,
  rate: 5,
  followLive: false,
  scrub: null,
  draft: { ...DEFAULT_DRAFT },
  draftErrors: { promptA: "prompt A is required", promptB: "prompt B is required" },
  activeConfig: null,
  draftDirty: false,
  filtersEnabled: true,
  vocabSize: null,
  contextLimit: 512,
  sides: {},
  error: null,
  fieldError: null,
  stepInFlight: false,
  actions: {
    generate: false,
    play: false,
    pause: false,
    stop: false,
    restart: false,
    cancel: false,
    previous: false,
    next: false,
  },
  preview: { A: { status: "empty", requestId: null }, B: { status: "empty", requestId: null } },
};

const noopSubscribe = () => () => {};

export function useTimelineSnapshot(controller: TimelineController | null): TimelineSnapshot {
  return useSyncExternalStore(
    controller ? controller.subscribe : noopSubscribe,
    controller ? controller.getSnapshot : () => IDLE_TIMELINE_SNAPSHOT,
    () => IDLE_TIMELINE_SNAPSHOT,
  );
}
