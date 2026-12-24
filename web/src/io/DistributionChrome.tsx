import type { DistSide, DistStage, DistView, DistVisualScale, DistributionField } from "./distributionField";
import { formatDistValue } from "./distributionField";
import "./vocabulary.css";

type Props = {
  visible: boolean;
  stage: DistStage;
  side: DistSide;
  view: DistView;
  onView: (view: DistView) => void;
  onFit: () => void;
  field: DistributionField;
  generateSelectedId: number | null;
  visualScale: DistVisualScale;
  onVisualScale: (scale: DistVisualScale) => void;
  entriesLabel?: string | null;
};

const STAGE_LABEL: Record<DistStage, string> = {
  logit: "Logits",
  softmax: "Softmax",
  prediction: "Prediction",
};

export function DistributionChrome({
  visible,
  stage,
  side,
  view,
  onView,
  onFit,
  field,
  generateSelectedId,
  visualScale,
  onVisualScale,
  entriesLabel,
}: Props) {
  if (!visible) return null;
  const sideLabel = side === "diff" ? "Δ B−A" : side;
  const unitLabel = field.unit === "logit" ? "logit" : field.unit === "pp" ? "p.p." : "%";
  const mode = field.visualScale;
  const argmaxText =
    stage === "prediction" && side !== "diff" && field.argmax != null
      ? `${entriesLabel ?? `ID ${field.argmax}`} ${formatDistValue(field.unit, field.values[field.argmax])}`
      : null;
  return (
    <div className="gc-vocab-chrome gc-dist-chrome" data-testid="distribution-chrome">
      <div className="gc-vocab-chrome-head">
        <strong>
          {STAGE_LABEL[stage]} · {sideLabel}
        </strong>
        <div className="gc-vocab-surface" role="group" aria-label="Camera view">
          {(["perspective", "front", "side"] as DistView[]).map((id) => (
            <button
              key={id}
              type="button"
              data-testid={`dist-view-${id}`}
              className={view === id ? "active" : ""}
              aria-pressed={view === id}
              onClick={() => onView(id)}
            >
              {id === "perspective" ? "Perspective" : id === "front" ? "Front" : "Side"}
            </button>
          ))}
        </div>
      </div>
      <div className="gc-vocab-chrome-controls" style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
        <button type="button" data-testid="dist-fit" onClick={onFit}>
          Fit distribution
        </button>
        {stage !== "logit" ? (
          <div className="gc-vocab-surface" role="group" aria-label="Visual scale">
            {(["linear", "sqrt"] as DistVisualScale[]).map((id) => (
              <button
                key={id}
                type="button"
                data-testid={`dist-scale-${id}`}
                className={visualScale === id ? "active" : ""}
                aria-pressed={visualScale === id}
                onClick={() => onVisualScale(id)}
              >
                {id === "linear" ? "Linear" : "Sqrt"}
              </button>
            ))}
          </div>
        ) : null}
        {field.unavailable ? <span className="gc-vocab-filter-note">{field.unavailable}</span> : null}
      </div>
      {stage === "prediction" && side !== "diff" && !field.unavailable ? (
        <div className="gc-dist-pred" data-testid="prediction-mass">
          {argmaxText ? <span>argmax {argmaxText}</span> : null}
          <span>
            Top {field.topIds.length} mass {(field.topMass * 100).toFixed(2)}% · rest {(field.restMass * 100).toFixed(2)}%
          </span>
          {generateSelectedId != null ? (
            <span>
              generated ID {generateSelectedId}
              {generateSelectedId === field.argmax ? " = argmax" : " ≠ argmax"}
            </span>
          ) : null}
        </div>
      ) : null}
      {stage === "prediction" && side === "diff" ? (
        <div className="gc-dist-pred">Δ probabilities, not a sampled prediction</div>
      ) : null}
      {!field.unavailable ? (
        <div className="gc-vocab-legend" aria-label="Distribution legend">
          <span className="dist-scale">
            {field.signed
              ? `±${formatDistValue(field.unit, field.scaleM).replace(/^\+/, "")} shared`
              : `0 → ${formatDistValue(field.unit, field.scaleM)} shared max`}
          </span>
          <span className="usage-a">{field.signed ? "+ turquoise" : "P cyan"}</span>
          {field.signed ? <span className="usage-b">− amber</span> : <span className="dim">low P</span>}
          <span>0 {unitLabel} = plane</span>
          {stage === "logit" ? <span>logits ≠ P</span> : <span data-testid="dist-visual-scale">visual {mode}</span>}
        </div>
      ) : null}
    </div>
  );
}
