/** Read-friendly numeric and status formatting for inspection UI (GC.4.3D). */

export const INSPECT_EM_DASH = "—";

export type InspectFormatKind = "scalar" | "prob" | "deltaPp" | "deltaScalar";

export function isFiniteNumber(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/** Fixed-width friendly scalar; extreme magnitudes use exponential without breaking mid-token in tables. */
export function formatInspectScalar(
  v: number | null | undefined,
  kind: InspectFormatKind = "scalar",
): string {
  if (!isFiniteNumber(v)) return INSPECT_EM_DASH;
  if (v === 0) return "0";
  if (kind === "prob") return `${(v * 100).toFixed(2)}%`;
  if (kind === "deltaPp") {
    return formatDeltaPpFromProb(v);
  }
  if (kind === "deltaScalar") {
    const sign = v >= 0 ? "+" : "";
    const body = formatInspectScalar(v, "scalar");
    return body === INSPECT_EM_DASH ? body : `${sign}${body}`;
  }
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-4 || a >= 1e4)) return v.toExponential(4);
  return v.toFixed(6).replace(/\.?0+$/, (m) => (m === "." ? "" : m));
}

/** Probability difference B−A in percentage points. */
export function formatDeltaPpFromProb(diff: number): string {
  const sign = diff >= 0 ? "+" : "";
  return `${sign}${(diff * 100).toFixed(2)} pp`;
}

export function formatDeltaPpPoints(pp: number): string {
  const sign = pp >= 0 ? "+" : "";
  return `${sign}${pp.toFixed(2)} pp`;
}

export function slotStatusLabel(status: string, reason: string | null): string {
  switch (status) {
    case "ready":
      return "ready";
    case "held":
      return "held · prior values";
    case "missing":
      return reason ? `missing · ${reason}` : "missing";
    case "absent":
      return "N/A";
    case "unavailable":
      return reason ? `unavailable · ${reason}` : "unavailable";
    default:
      return status;
  }
}

export function deltaLegendShort(): string {
  return "Δ = B − A (compare sides)";
}

export function temporalChangeLegendShort(): string {
  return "Δt = v(p) − v(p−1) on one side (not B−A)";
}