import type { PositionSnapshot } from "./types";
import { GC_STAGE_ATTENTION_PROBS } from "./stages";

type Props = {
  snapA: PositionSnapshot | null;
  snapB: PositionSnapshot | null;
  positionA: number;
  positionB: number;
  layer: number;
  head: number;
  onPickToken: (side: "A" | "B", index: number) => void;
};

function rowFor(
  snap: PositionSnapshot | null,
  position: number,
  layer: number,
  head: number,
): Float32Array | null {
  if (!snap) return null;
  const w = position + 1;
  const d = snap.descriptors.find(
    (x) => x.stage === GC_STAGE_ATTENTION_PROBS && x.layer === layer,
  );
  if (!d) return null;
  const row = new Float32Array(w);
  row.set(snap.values.subarray(d.offsetFloats + head * w, d.offsetFloats + head * w + w));
  return row;
}

export function AttentionRows({ snapA, snapB, positionA, positionB, layer, head, onPickToken }: Props) {
  const rowA = rowFor(snapA, positionA, layer, head);
  const rowB = rowFor(snapB, positionB, layer, head);
  const w = Math.max(rowA?.length ?? 0, rowB?.length ?? 0);

  return (
    <div className="gc-attention-rows">
      <h4>
        Attention L{layer} H{head} (query at t={positionA})
      </h4>
      {!rowA && !rowB ? <p className="gc-inspector-meta">Run comparison to load attention.</p> : null}
      <table className="gc-attn-table">
        <thead>
          <tr>
            <th>t</th>
            <th>A prob</th>
            <th>B prob</th>
            <th>Δ pp</th>
          </tr>
        </thead>
        <tbody>
          {Array.from({ length: w }, (_, t) => {
            const a = rowA && t < rowA.length ? rowA[t] : null;
            const b = rowB && t < rowB.length ? rowB[t] : null;
            const delta = a != null && b != null ? (b - a) * 100 : null;
            return (
              <tr key={t}>
                <td>
                  <button type="button" className="gc-attn-pick" onClick={() => onPickToken("A", t)}>
                    {t}
                  </button>
                </td>
                <td>{a != null ? (a * 100).toFixed(2) : "—"}%</td>
                <td>{b != null ? (b * 100).toFixed(2) : "—"}%</td>
                <td>{delta != null ? delta.toFixed(2) : "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}