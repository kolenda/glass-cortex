import { useState } from "react";
import { formatInspectScalar, isFiniteNumber } from "./inspectFormat.ts";

type Props = {
  id: string;
  value: number | null | undefined;
  kind?: "scalar" | "prob" | "deltaPp" | "deltaScalar";
};

export function InspectionValueField({ id, value, kind = "scalar" }: Props) {
  const [full, setFull] = useState(false);
  const finite = isFiniteNumber(value) ? value : null;
  const shown = full || finite == null ? (finite == null ? "—" : String(finite)) : formatInspectScalar(finite, kind);
  return (
    <button
      type="button"
      className="gc-num gc-num-cell"
      data-testid={id}
      data-value={finite == null ? "" : String(finite)}
      title={finite == null ? "No value" : "Toggle full precision"}
      onClick={() => setFull((v) => !v)}
    >
      {shown}
    </button>
  );
}