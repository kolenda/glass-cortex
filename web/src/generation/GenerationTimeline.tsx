import { useCallback, useEffect, useRef, useState } from "react";
import type { NodeAddress, TimelineAction, TimelineSnapshot } from "./timelineTypes.ts";
import { SamplerPopover } from "./SamplerPopover.tsx";
import { TimelineTokenStrip } from "./TimelineTokenStrip.tsx";
import { TimelineTransport } from "./TimelineTransport.tsx";

export type AppShellMode = "compare" | "generate";

type Props = {
  snapshot: TimelineSnapshot;
  dispatch: (action: TimelineAction) => void;
  /** Local presentation: expanded token strips (default true). */
  defaultExpanded?: boolean;
  /** Main app puts A/A+B, Sampler and Generate in the prompt bar. */
  showToolbar?: boolean;
  /** Focus mode keeps the compact transport only. */
  forceCompact?: boolean;
};

export function GenerationPromptControls({
  snapshot,
  dispatch,
  generateDisabled,
}: {
  snapshot: TimelineSnapshot;
  dispatch: (action: TimelineAction) => void;
  generateDisabled?: boolean;
}) {
  const sidesMode = snapshot.draft.sides;
  return (
    <div className="gt-prompt-controls">
      <div className="gt-sides-pick" role="group" aria-label="Generation sides">
        <button
          type="button"
          className={sidesMode === "A" ? "on" : ""}
          aria-pressed={sidesMode === "A"}
          onClick={() => dispatch({ type: "editDraft", patch: { sides: "A" } })}
        >
          A
        </button>
        <button
          type="button"
          className={sidesMode === "AB" ? "on" : ""}
          aria-pressed={sidesMode === "AB"}
          onClick={() => dispatch({ type: "editDraft", patch: { sides: "AB" } })}
        >
          A+B
        </button>
      </div>
      <SamplerPopover snapshot={snapshot} dispatch={dispatch} />
      <button
        type="button"
        className="gt-generate primary"
        data-testid="generate-run"
        disabled={generateDisabled || !snapshot.actions.generate}
        onClick={() => dispatch({ type: "generate" })}
      >
        Generate
      </button>
    </div>
  );
}

export function GenerationTimeline({
  snapshot,
  dispatch,
  defaultExpanded = true,
  showToolbar = true,
  forceCompact = false,
}: Props) {
  const [expandedPref, setExpanded] = useState(defaultExpanded);
  const expanded = forceCompact ? false : expandedPref;
  const rootRef = useRef<HTMLDivElement>(null);
  const sidesMode = snapshot.draft.sides;
  const sideA = snapshot.sides.A;
  const sideB = snapshot.sides.B;
  const showB = (snapshot.activeConfig?.sides ?? sidesMode) === "AB" && !!sideB;

  const onSelectNode = useCallback(
    (side: NodeAddress["side"], nodeId: string, branchId: string) => {
      if (snapshot.runId == null) return;
      dispatch({
        type: "selectNode",
        address: { runId: snapshot.runId, side, branchId, nodeId },
      });
    },
    [dispatch, snapshot.runId],
  );

  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const onKey = (e: KeyboardEvent) => {
      if (!root.matches(":focus-within")) return;
      const target = e.target as HTMLElement | null;
      if (target?.closest("input, textarea, select, [contenteditable='true']")) return;

      if (e.key === " " || e.code === "Space") {
        e.preventDefault();
        if (snapshot.actions.pause) dispatch({ type: "pause" });
        else if (snapshot.actions.play) dispatch({ type: "play" });
        return;
      }
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        if (snapshot.actions.previous) dispatch({ type: "previous" });
        return;
      }
      if (e.key === "ArrowRight") {
        e.preventDefault();
        if (snapshot.actions.next) dispatch({ type: "next" });
        return;
      }
      if (e.key === "Home") {
        e.preventDefault();
        dispatch({ type: "beginScrub" });
        dispatch({ type: "updateScrub", k: snapshot.kMin });
        dispatch({ type: "endScrub" });
        return;
      }
      if (e.key === "End") {
        e.preventDefault();
        dispatch({ type: "followLive", value: true });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [dispatch, snapshot.actions, snapshot.kMin]);

  return (
    <div
      ref={rootRef}
      className={`gc-gen-timeline${expanded ? " expanded" : " compact"}`}
      data-phase={snapshot.phase}
      data-playback={snapshot.playback}
      tabIndex={-1}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) rootRef.current?.focus();
      }}
    >
      {showToolbar ? (
        <div className="gt-toolbar">
          <GenerationPromptControls snapshot={snapshot} dispatch={dispatch} />
          {snapshot.error ? (
            <span className="gt-run-error" role="alert">
              {snapshot.error}
            </span>
          ) : null}
          {snapshot.fieldError ? (
            <span className="gt-run-error" role="alert">
              {snapshot.fieldError.message}
            </span>
          ) : null}
        </div>
      ) : snapshot.error || snapshot.fieldError ? (
        <div className="gt-inline-error" role="alert">
          {snapshot.error ?? snapshot.fieldError?.message}
        </div>
      ) : null}

      <TimelineTransport
        snapshot={snapshot}
        dispatch={dispatch}
        expanded={expanded}
        onExpandedChange={forceCompact ? () => {} : setExpanded}
      />

      {expanded ? (
        <div className={`gt-strips${showB ? " ab" : " single"}`}>
          {sideA ? (
            <TimelineTokenStrip
              sideView={sideA}
              playback={snapshot.playback}
              followLive={snapshot.followLive}
              k={snapshot.k}
              onSelect={(nodeId) => onSelectNode("A", nodeId, sideA.branchId)}
            />
          ) : (
            <p className="gt-empty-side">Side A — no run yet</p>
          )}
          {showB && sideB ? (
            <TimelineTokenStrip
              sideView={sideB}
              playback={snapshot.playback}
              followLive={snapshot.followLive}
              k={snapshot.k}
              onSelect={(nodeId) => onSelectNode("B", nodeId, sideB.branchId)}
            />
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

type ShellProps = {
  mode: AppShellMode;
  onModeChange: (mode: AppShellMode) => void;
  snapshot: TimelineSnapshot;
  dispatch: (action: TimelineAction) => void;
  onGenerateSideEffects?: () => void;
};

/** Compare / Generate switch plus generation subhead (for harness and future App wiring). */
export function GenerationSubheadShell({
  mode,
  onModeChange,
  snapshot,
  dispatch,
  defaultExpanded = true,
}: ShellProps & { defaultExpanded?: boolean }) {
  const switchMode = (next: AppShellMode) => {
    if (next === mode) return;
    onModeChange(next);
  };

  return (
    <div className="gc-subhead gc-gen-subhead-wrap">
      <div className="gt-mode-switch" role="tablist" aria-label="Prompt mode">
        <button
          type="button"
          role="tab"
          aria-selected={mode === "compare"}
          className={mode === "compare" ? "on" : ""}
          onClick={() => switchMode("compare")}
        >
          Compare
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === "generate"}
          className={mode === "generate" ? "on" : ""}
          onClick={() => switchMode("generate")}
        >
          Generate
        </button>
      </div>
      {mode === "generate" ? (
        <GenerationTimeline snapshot={snapshot} dispatch={dispatch} defaultExpanded={defaultExpanded} />
      ) : (
        <p className="gt-compare-placeholder">Compare token strips render in the main app (GC.4.2C).</p>
      )}
    </div>
  );
}