/** Screen-space semantic zoom decisions. Pure: no camera mutation. */

export function wheelDyPx(deltaY: number, deltaMode: number, canvasHeight: number): number {
  if (deltaMode === 1) return deltaY * 16;
  if (deltaMode === 2) return deltaY * Math.max(1, canvasHeight);
  return deltaY;
}

/** k < 1 moves the camera toward the anchor (zoom in). */
export function zoomK(dyPx: number): number {
  const t = Math.max(-0.3, Math.min(0.3, 0.0016 * dyPx));
  return Math.exp(t);
}

export function enterThreshold(level: number): number | null {
  if (level === 0) return 0.26;
  if (level === 1) return 0.54;
  if (level === 2) return 0.32;
  return null;
}

export function shouldEnter(level: number, q: number, approach: number, zoomIn: boolean): boolean {
  const threshold = enterThreshold(level);
  if (threshold == null || !zoomIn) return false;
  return q >= threshold && approach >= 0.12;
}

export function shouldExit(q: number, qFit: number, approach: number, zoomOut: boolean): boolean {
  if (!zoomOut || !(qFit > 0)) return false;
  return q <= 0.68 * qFit && approach >= 0.12;
}

export function shouldEnterOperation(cellPx: number, approach: number, scalar: boolean, zoomIn: boolean): boolean {
  return zoomIn && scalar && cellPx >= 18 && approach >= 0.12;
}

export function reversedDuringTransition(transitionDir: number, dyPx: number): boolean {
  if (Math.abs(dyPx) < 12) return false;
  return (transitionDir > 0 && dyPx > 0) || (transitionDir < 0 && dyPx < 0);
}
