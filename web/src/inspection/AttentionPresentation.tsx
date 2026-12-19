import { useCallback, useEffect, useRef, useState } from "react";
import {
  deltaLegendShort,
  formatDeltaPpFromProb,
  formatInspectScalar,
  INSPECT_EM_DASH,
  slotStatusLabel,
} from "./inspectFormat.ts";
import {
  attentionRowsFromSnapshots,
  type AttentionRowModel,
} from "./attentionRowModel.ts";

export type { AttentionRowModel };
export { attentionRowsFromSnapshots };

type Props = {
  layer: number;
  head: number;
  positionA: number;
  positionB: number;
  rows: AttentionRowModel[] | null;
  statusA?: string;
  statusB?: string;
  reasonA?: string | null;
  reasonB?: string | null;
  deltaAvailable?: boolean;
  blockedReason?: string | null;
  onPickToken?: (side: "A" | "B", index: number) => void;
  onHeadChange?: (h: number) => void;
  headCount?: number;
};

export function AttentionPresentation({
  layer,
  head,
  positionA,
  positionB,
  rows,
  statusA = "ready",
  statusB = "ready",
  reasonA,
  reasonB,
  deltaAvailable = true,
  blockedReason,
  onPickToken,
  onHeadChange,
  headCount = 8,
}: Props) {
  const [focusT, setFocusT] = useState(0);
  const tableRef = useRef<HTMLTableElement>(null);

  const moveFocus = useCallback(
    (delta: number) => {
      if (!rows?.length) return;
      setFocusT((t) => Math.max(0, Math.min(rows.length - 1, t + delta)));
    },
    [rows],
  );

  useEffect(() => {
    const row = tableRef.current?.querySelector<HTMLTableRowElement>(`[data-row-t="${focusT}"]`);
    row?.scrollIntoView({ block: "nearest" });
  }, [focusT]);

  return (
    <div className="gc-attention-panel" data-testid="attention-panel">
      <div className="gc-attention-head">
        <h3>Attention</h3>
        {onHeadChange ? (
          <label className="gc-inspector-meta">
            Head
            <select
              aria-label="Attention head"
              data-testid="attention-head"
              value={head}
              onChange={(e) => onHeadChange(Number(e.target.value))}
            >
              {Array.from({ length: headCount }, (_, h) => (
                <option key={h} value={h}>
                  H{h}
                </option>
              ))}
            </select>
          </label>
        ) : null}
      </div>
      <p className="gc-inspector-meta" data-testid="attention-meta">
        L{layer} H{head} · query t={positionA} (A) / t={positionB} (B) · {deltaLegendShort()} · rows paired by index
      </p>
      <div className="gc-slot-badges gc-slot-badges--inline" data-testid="attention-side-status">
        <span data-side="A">{slotStatusLabel(statusA, reasonA ?? null)}</span>
        <span data-side="B">{slotStatusLabel(statusB, reasonB ?? null)}</span>
      </div>
      {blockedReason ? <p className="gc-inspector-meta gc-source-error">{blockedReason}</p> : null}
      {!rows?.length ? (
        <p className="gc-inspector-meta">No attention row for this selection.</p>
      ) : (
        <table
          className="gc-attn-table gc-attn-table--aligned"
          ref={tableRef}
          data-testid="attention-table"
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") {
              e.preventDefault();
              moveFocus(1);
            }
            if (e.key === "ArrowUp") {
              e.preventDefault();
              moveFocus(-1);
            }
            if (e.key === "Enter" && onPickToken) {
              e.preventDefault();
              onPickToken("A", focusT);
            }
          }}
          tabIndex={0}
          aria-label="Attention probabilities by token index"
        >
          <thead>
            <tr>
              <th className="gc-col-t">t</th>
              <th className="gc-col-num">A prob</th>
              <th className="gc-col-num">B prob</th>
              <th className="gc-col-num" title={deltaLegendShort()}>
                Δ pp
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const focused = row.t === focusT;
              return (
                <tr key={row.t} data-row-t={row.t} className={focused ? "gc-attn-row-focus" : undefined}>
                  <td>
                    <button
                      type="button"
                      className="gc-attn-pick"
                      data-testid={`attn-pick-${row.t}`}
                      onClick={() => onPickToken?.("A", row.t)}
                      onFocus={() => setFocusT(row.t)}
                    >
                      {row.t}
                    </button>
                  </td>
                  <td className="gc-col-num">
                    <span className="gc-num-cell">{formatInspectScalar(row.probA, "prob")}</span>
                  </td>
                  <td className="gc-col-num">
                    <span className="gc-num-cell">{formatInspectScalar(row.probB, "prob")}</span>
                  </td>
                  <td className="gc-col-num">
                    <span className="gc-num-cell" data-delta-pp={row.deltaPp ?? ""}>
                      {!deltaAvailable || row.deltaPp == null
                        ? INSPECT_EM_DASH
                        : formatDeltaPpFromProb(row.deltaPp / 100)}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </div>
  );
}