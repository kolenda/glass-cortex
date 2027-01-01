import { useCallback, useEffect, useRef, type ReactNode } from "react";
import type { TimelineAction, TimelineSnapshot } from "./timelineTypes.ts";
import { TIMELINE_RATES } from "./timelineTypes.ts";
import { cursorAriaValueText, scrubRange } from "./timelineUiFormat.ts";
import {
  IconChevronDown,
  IconChevronUp,
  IconFollow,
  IconNext,
  IconPause,
  IconPlay,
  IconPrev,
  IconRestart,
  IconStop,
} from "./timelineIcons.tsx";

type Props = {
  snapshot: TimelineSnapshot;
  dispatch: (action: TimelineAction) => void;
  expanded: boolean;
  onExpandedChange: (value: boolean) => void;
};

export function TimelineTransport({ snapshot, dispatch, expanded, onExpandedChange }: Props) {
  const scrubbing = useRef(false);
  const { min, max } = scrubRange(snapshot);
  const rangeDisabled = snapshot.phase === "idle" || max <= min;

  const endScrub = useCallback(() => {
    if (!scrubbing.current) return;
    scrubbing.current = false;
    dispatch({ type: "endScrub" });
  }, [dispatch]);

  useEffect(() => {
    const onUp = () => endScrub();
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, [endScrub]);

  const onScrubInput = (value: number) => {
    if (!scrubbing.current) {
      scrubbing.current = true;
      dispatch({ type: "beginScrub" });
    }
    dispatch({ type: "updateScrub", k: value });
  };

  const btn = (
    label: string,
    title: string,
    onClick: () => void,
    disabled: boolean,
    className: string,
    children: ReactNode,
  ) => (
    <button
      type="button"
      className={`gt-tbtn ${className}`}
      aria-label={label}
      title={title}
      disabled={disabled}
      onClick={onClick}
    >
      {children}
    </button>
  );

  const playPrimary = snapshot.actions.pause
    ? btn("Pause", "Pause (Space)", () => dispatch({ type: "pause" }), false, "gt-tbtn-primary", <IconPause />)
    : btn(
        "Play",
        "Play (Space)",
        () => dispatch({ type: "play" }),
        !snapshot.actions.play,
        "gt-tbtn-primary",
        <IconPlay />,
      );

  return (
    <div className="gt-transport" role="group" aria-label="Generation transport">
      {btn("Previous", "Previous step (Left)", () => dispatch({ type: "previous" }), !snapshot.actions.previous, "", <IconPrev />)}
      {playPrimary}
      {btn("Next", "Next step (Right)", () => dispatch({ type: "next" }), !snapshot.actions.next, "", <IconNext />)}
      {btn("Stop", "Stop generation", () => dispatch({ type: "stop" }), !snapshot.actions.stop, "", <IconStop />)}
      {btn(
        "Restart",
        "Restart from beginning of run",
        () => dispatch({ type: "restart" }),
        !snapshot.actions.restart,
        "",
        <IconRestart />,
      )}

      <label className="gt-scrub">
        <span className="gt-sr-only">Timeline position</span>
        <input
          type="range"
          className="gt-scrub-input"
          min={min}
          max={max}
          step={1}
          value={snapshot.k}
          disabled={rangeDisabled}
          aria-valuemin={min}
          aria-valuemax={max}
          aria-valuenow={snapshot.k}
          aria-valuetext={cursorAriaValueText(snapshot)}
          onPointerDown={() => {
            scrubbing.current = true;
            dispatch({ type: "beginScrub" });
          }}
          onChange={(e) => onScrubInput(Number(e.target.value))}
          onPointerUp={endScrub}
          onPointerCancel={endScrub}
          onKeyUp={endScrub}
          onBlur={endScrub}
        />
      </label>

      <span className="gt-k-counter" aria-live="polite">
        <span className="gt-k-val">{snapshot.k}</span>
        <span className="gt-k-sep">/</span>
        <span className="gt-k-max">{snapshot.K}</span>
      </span>

      <button
        type="button"
        className={`gt-tbtn gt-follow${snapshot.followLive ? " on" : ""}`}
        title="Follow live tip"
        aria-pressed={snapshot.followLive}
        disabled={snapshot.phase === "idle"}
        onClick={() => dispatch({ type: "followLive", value: !snapshot.followLive })}
      >
        <IconFollow />
        <span className="gt-follow-txt">Live</span>
      </button>

      <label className="gt-rate">
        <span className="gt-sr-only">Playback rate</span>
        <select
          value={snapshot.rate}
          disabled={snapshot.phase === "idle"}
          aria-label="Tokens per second"
          onChange={(e) => dispatch({ type: "setRate", tokensPerSecond: Number(e.target.value) })}
        >
          {TIMELINE_RATES.map((r) => (
            <option key={r} value={r}>
              {r}/s
            </option>
          ))}
        </select>
      </label>

      <button
        type="button"
        className="gt-tbtn gt-expand"
        title={expanded ? "Collapse token strips" : "Expand token strips"}
        aria-expanded={expanded}
        onClick={() => onExpandedChange(!expanded)}
      >
        {expanded ? <IconChevronUp /> : <IconChevronDown />}
      </button>
    </div>
  );
}
