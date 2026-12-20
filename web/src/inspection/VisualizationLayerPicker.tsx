import { useId, useRef, type KeyboardEvent } from "react";
import type { CompareOverlay, SceneEncoding } from "./VisualizationLegend.tsx";

type Props = {
  encoding: SceneEncoding;
  onEncoding: (value: SceneEncoding) => void;
  encodingNote?: string;
  overlay: CompareOverlay;
  onOverlay: (value: CompareOverlay) => void;
  dataSide: "A" | "B" | "diff";
  onDataSide?: (side: "A" | "B" | "diff") => void;
  deltaAvailable?: boolean;
  compact?: boolean;
};

const ENCODINGS: SceneEncoding[] = ["structure", "activations", "weights"];

export function VisualizationLayerPicker({
  encoding,
  onEncoding,
  encodingNote,
  overlay,
  onOverlay,
  dataSide,
  onDataSide,
  deltaAvailable = true,
  compact,
}: Props) {
  const id = useId();
  const groupRef = useRef<HTMLDivElement>(null);

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (!groupRef.current) return;
    const buttons = [...groupRef.current.querySelectorAll<HTMLButtonElement>("button[data-encoding]")];
    const idx = buttons.findIndex((b) => b.dataset.encoding === encoding);
    if (idx < 0) return;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      const next = buttons[(idx + 1) % buttons.length];
      if (next?.dataset.encoding) onEncoding(next.dataset.encoding as SceneEncoding);
    }
    if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      const next = buttons[(idx - 1 + buttons.length) % buttons.length];
      if (next?.dataset.encoding) onEncoding(next.dataset.encoding as SceneEncoding);
    }
  }

  return (
    <div
      className={`gc-viz-layers${compact ? " gc-viz-layers--compact" : ""}`}
      data-testid="viz-layer-picker"
      ref={groupRef}
      onKeyDown={onKeyDown}
    >
      <div
        className="gc-viz-layer-group"
        role="radiogroup"
        aria-labelledby={`${id}-enc-label`}
        data-testid="encoding-group"
      >
        <span id={`${id}-enc-label`} className="gc-viz-layer-label">
          Scene
        </span>
        {ENCODINGS.map((name) => (
          <button
            key={name}
            type="button"
            role="radio"
            aria-checked={encoding === name}
            data-encoding={name}
            data-testid={`encoding-${name}`}
            className={encoding === name ? "active" : ""}
            onClick={() => onEncoding(name)}
          >
            {name[0].toUpperCase() + name.slice(1)}
          </button>
        ))}
      </div>
      {onDataSide ? (
        <div className="gc-viz-layer-group" role="radiogroup" aria-label="Compare side coloring">
          {(["A", "B", "diff"] as const).map((s) => (
            <button
              key={s}
              type="button"
              role="radio"
              aria-checked={dataSide === s}
              data-testid={`data-side-${s}`}
              className={dataSide === s ? "active" : ""}
              disabled={s === "diff" && !deltaAvailable}
              title={s === "diff" && !deltaAvailable ? "Δ needs both sides ready" : undefined}
              onClick={() => onDataSide(s)}
            >
              {s === "diff" ? "Δ B−A" : s}
            </button>
          ))}
        </div>
      ) : null}
      <div className="gc-viz-layer-group" role="radiogroup" aria-label="Time overlay">
        <button
          type="button"
          role="radio"
          aria-checked={overlay === "none"}
          data-testid="overlay-none"
          className={overlay === "none" ? "active" : ""}
          onClick={() => onOverlay("none")}
        >
          Compare
        </button>
        <button
          type="button"
          role="radio"
          aria-checked={overlay === "temporal"}
          disabled={dataSide === "diff"}
          data-testid="overlay-temporal"
          className={overlay === "temporal" ? "active" : ""}
          title="Δt = v(p) − v(parent), not B−A"
          onClick={() => onOverlay("temporal")}
        >
          Δt parent
        </button>
      </div>
      {encodingNote ? (
        <p className="gc-inspector-meta" data-testid="encoding-note">
          {encodingNote}
        </p>
      ) : null}
    </div>
  );
}