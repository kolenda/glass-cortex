import { useMemo } from "react";
import { histogram32 } from "./tensorStats";
import { matrixCss, type MatrixScale } from "./matrixDisplay";

type Props = {
  values: Float32Array;
  scale: MatrixScale;
  rows: number;
  cols: number;
  pickedIndex?: number | null;
  onPickIndex?: (index: number) => void;
};

export function TensorHeatmap({
  values,
  scale,
  rows,
  cols,
  pickedIndex,
  onPickIndex,
}: Props) {
  const hist = useMemo(() => histogram32(values.filter(Number.isFinite)), [values]);
  const cells = Math.min(rows * cols, values.length);

  return (
    <div className="gc-heatmap-wrap">
      <div
        className="gc-heatmap-grid"
        style={{
          overflow: "auto", maxHeight: scale.unit === "parameter" ? 280 : undefined,
          gridTemplateColumns: `repeat(${cols}, minmax(8px, 14px))`,
        }}
        role="grid"
      >
        {Array.from({ length: cells }, (_, i) => {
          const v = values[i];
          const sel = pickedIndex === i;
          return (
            <button
              key={i}
              type="button"
              className={`gc-heatmap-cell${sel ? " picked" : ""}`}
              style={{ background: matrixCss(v, scale) }}
              disabled={!Number.isFinite(v)}
              title={`[${i}] ${Number.isFinite(v) ? v.toFixed(5) : "—"}`}
              onClick={() => onPickIndex?.(i)}
            />
          );
        })}
      </div>
      <div className="gc-heatmap-hist">
        {hist.bins.map((c, i) => (
          <HistBar key={i} c={c} max={Math.max(...hist.bins, 1)} label={hist.edges[i].toFixed(2)} />
        ))}
      </div>
    </div>
  );
}

function HistBar({ c, max, label }: { c: number; max: number; label: string }) {
  const h = Math.round((c / max) * 48);
  return (
    <div className="gc-hist-bar" title={label}>
      <div style={{ height: h }} />
    </div>
  );
}