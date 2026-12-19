import type { PositionSnapshot } from "./types";
import { AttentionPresentation, attentionRowsFromSnapshots } from "./AttentionPresentation";

type Props = {
  snapA: PositionSnapshot | null;
  snapB: PositionSnapshot | null;
  positionA: number;
  positionB: number;
  layer: number;
  head: number;
  onPickToken: (side: "A" | "B", index: number) => void;
};

/** Legacy wrapper — prefer AttentionPresentation in new UI. */
export function AttentionRows({ snapA, snapB, positionA, positionB, layer, head, onPickToken }: Props) {
  const rows = attentionRowsFromSnapshots(snapA, snapB, positionA, positionB, layer, head);
  return (
    <AttentionPresentation
      layer={layer}
      head={head}
      positionA={positionA}
      positionB={positionB}
      rows={rows}
      onPickToken={onPickToken}
      deltaAvailable={!!(snapA && snapB)}
    />
  );
}