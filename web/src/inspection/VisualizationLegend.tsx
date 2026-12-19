import { useState } from "react";
import { deltaLegendShort, temporalChangeLegendShort } from "./inspectFormat.ts";
import { legendScaleFor } from "./scaleProfile.ts";
import { formatScaleTick, legendStops } from "./scaleMap.ts";

export type SceneEncoding = "structure" | "activations" | "weights";
export type CompareOverlay = "none" | "temporal";

type Props = {
  encoding: SceneEncoding;
  dataSide: "A" | "B" | "diff";
  overlay: CompareOverlay;
  deltaAvailable: boolean;
  lod?: number;
  variant?: "scene" | "contrib" | "inline";
  overflow?: boolean;
};

export function VisualizationLegend({
  encoding,
  dataSide,
  overlay,
  deltaAvailable,
  lod,
  variant = "scene",
  overflow = false,
}: Props) {
  const [open, setOpen] = useState(false);

  if (variant === "contrib") {
    return (
      <p className="gc-legend gc-contrib-legend" data-testid="contrib-legend">
        Fibers |c|/M · + turquoise · − amber · {deltaLegendShort()}
      </p>
    );
  }

  const scale = legendScaleFor({ lod: lod ?? 1, encoding, dataSide });
  const encodingLine =
    encoding === "structure"
      ? "Structure · function colors only"
      : encoding === "weights"
        ? "Weights · fixed parameter scale"
        : "Activations · signed value intensity";

  const sideLine =
    overlay === "temporal"
      ? temporalChangeLegendShort()
      : dataSide === "diff"
        ? deltaAvailable
          ? deltaLegendShort()
          : "Δ unavailable (single side or missing B)"
        : `Side ${dataSide} values`;

  const overlayLine =
    overlay === "temporal" ? temporalChangeLegendShort() : "Overlay: compare sides (not step-to-step)";

  const lodBit = lod != null ? `LOD ${lod}` : null;
  const stops = encoding === "structure" ? [] : legendStops(scale.M, scale.signed);
  const gradient =
    encoding === "structure"
      ? "none"
      : scale.signed
        ? "linear-gradient(90deg, #fbbf24 0%, #1e293b 50%, #2dd4bf 100%)"
        : "linear-gradient(90deg, #0f172a 0%, #7dd3fc 100%)";

  return (
    <aside
      className={`gc-viz-legend gc-viz-legend--${variant}${open ? " gc-viz-legend--open" : " gc-viz-legend--compact"}`}
      data-testid="viz-legend"
      aria-label="Visualization legend"
      data-scale-m={scale.M}
      data-scale-unit={scale.unit}
      data-legend-open={open ? "1" : "0"}
    >
      <div className="gc-viz-legend-title">
        <span>Legend</span>
        <button
          type="button"
          className="gc-viz-legend-toggle"
          data-testid="legend-toggle"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? "Hide" : "Show"}
        </button>
      </div>
      {encoding !== "structure" ? (
        <div data-testid="legend-scale" className="gc-viz-legend-scale">
          <div className="gc-viz-legend-scale-meta">
            {scale.quantity} · M={formatScaleTick(scale.M)} {scale.unit}
            {scale.fallback ? " · fallback M=1" : ""}
          </div>
          <div
            className="gc-viz-legend-gradient"
            data-testid="legend-gradient"
            style={{ background: gradient }}
            aria-hidden="true"
          />
          <div className="gc-viz-legend-stops" data-testid="legend-stops">
            {stops.map((s) => (
              <span key={s.label + s.t}>{s.label}</span>
            ))}
          </div>
        </div>
      ) : null}
      {open ? (
        <ul className="gc-viz-legend-list">
          {lodBit ? <li data-testid="legend-lod">{lodBit}</li> : null}
          <li data-testid="legend-encoding">{encodingLine}</li>
          <li data-testid="legend-side">{sideLine}</li>
          <li data-testid="legend-overlay" data-overlay={overlay}>
            {overlayLine}
          </li>
          <li data-testid="legend-temporal-hint" className="gc-viz-legend-muted">
            {temporalChangeLegendShort()}
          </li>
          {encoding !== "structure" ? (
            <li className="gc-viz-legend-muted" data-testid="legend-transform">
              {scale.transform} · 0 = no emission · + turquoise · − amber
            </li>
          ) : null}
          {overflow ? (
            <div data-testid="legend-overflow" className="gc-viz-legend-overflow">
              |v| exceeds M · raw value shown in inspector
            </div>
          ) : (
            <div data-testid="legend-overflow" className="gc-viz-legend-muted">
              values above M saturate and are marked overflow
            </div>
          )}
          <li className="gc-viz-legend-muted">Numbers are raw tensor units unless labeled as pp or RMS.</li>
        </ul>
      ) : (
        <>
          <div className="gc-viz-legend-muted" data-testid="legend-overlay" data-overlay={overlay}>
            {lodBit ? `${lodBit} · ` : ""}
            {overlay === "temporal" ? "Δt parent" : dataSide === "diff" ? "Δ B−A" : `Side ${dataSide}`}
          </div>
          <span className="gc-viz-legend-sr" data-testid="legend-side">
            {sideLine}
          </span>
          <span className="gc-viz-legend-sr" data-testid="legend-temporal-hint">
            {temporalChangeLegendShort()}
          </span>
        </>
      )}
    </aside>
  );
}
