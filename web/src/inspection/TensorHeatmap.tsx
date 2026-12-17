import { useMemo } from "react";
import { histogram32, stats1d } from "./tensorStats";

type Props = {
  values: Float32Array | null;
  valuesB?: Float32Array | null;
  mode: "A" | "B" | "diff";
  rows: number;
  cols: number;
  pickedIndex?: number | null;
  onPickIndex?: (index: number) => void;
};

export function TensorHeatmap({
  values,
  valuesB,
  mode,
  rows,
  cols,
  pickedIndex,
  onPickIndex,
}: Props) {
  const view = useMemo(() => {
    if (!values) return null;
    if (mode === "A" || !valuesB || valuesB.length !== values.length) {
      return { data: values, symmetric: false };
    }
  if (mode === "B") return { data: valuesB, symmetric: false };
    const d = new Float32Array(values.length);
    for (let i = 0; i < d.length; i++) d[i] = valuesB[i] - values[i];
    return { data: d, symmetric: true };
  }, [values, valuesB, mode]);

  const st = view ? stats1d(view.data) : null;
  const hist = view ? histogram32(view.data) : null;
  const maxAbs = view
    ? view.symmetric
      ? Math.max(...view.data.map((v) => Math.abs(v)), 1e-8)
      : Math.max(st!.max, Math.abs(st!.min), 1e-8)
    : 1;

  if (!view || !st || !hist) return null;

  const cells = Math.min(rows * cols, view.data.length);

  return (
    <div className="gc-heatmap-wrap">
      <div
        className="gc-heatmap-grid"
        style={{
          gridTemplateColumns: `repeat(${cols}, minmax(8px, 14px))`,
        }}
        role="grid"
      >
        {Array.from({ length: cells }, (_, i) => {
          const v = view.data[i];
          let t = 0.5;
          if (view.symmetric) t = 0.5 + v / (2 * maxAbs);
          else t = (v - st.min) / (st.max - st.min || 1);
          const r = view.symmetric ? (v >= 0 ? 80 + t * 175 : 80) : 40 + t * 200;
          const g = view.symmetric ? (v < 0 ? 80 + (1 - t) * 175 : 120) : 100 + t * 100;
          const b = 140;
          const sel = pickedIndex === i;
          return (
            <button
              key={i}
              type="button"
              className={`gc-heatmap-cell${sel ? " picked" : ""}`}
              style={{ background: `rgb(${r | 0},${g | 0},${b | 0})` }}
              title={`[${i}] ${v.toFixed(5)}`}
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