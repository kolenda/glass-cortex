export const VOCAB_LABEL_POOL = 24;
export const VOCAB_LABEL_FONT = 12;
export const VOCAB_LABEL_GAP = 5;

export type LabelRect = { x: number; y: number; w: number; h: number };

export type LabelCandidate = {
  id: number;
  text: string;
  sub: string;
  priority: number;
  sx: number;
  sy: number;
};

export type PlacedLabel = LabelCandidate & LabelRect;

export type LabelLod = "far" | "mid" | "close";

export function labelLodFromCellPx(cellPx: number): LabelLod {
  if (cellPx < 20) return "far";
  if (cellPx < 42) return "mid";
  return "close";
}

export function estimateLabelSize(text: string, sub: string, fontSize = VOCAB_LABEL_FONT): { w: number; h: number } {
  const charW = fontSize * 0.62;
  const lines = sub ? 2 : 1;
  const w = Math.min(220, Math.max(text.length, sub.length) * charW + 14);
  const h = lines * fontSize * 1.3 + 8;
  return { w, h };
}

export function rectsOverlap(a: LabelRect, b: LabelRect, gap = VOCAB_LABEL_GAP): boolean {
  return a.x < b.x + b.w + gap && a.x + a.w + gap > b.x && a.y < b.y + b.h + gap && a.y + a.h + gap > b.y;
}

const OFFSETS: [number, number][] = [
  [0, -18],
  [0, 16],
  [22, 0],
  [-22, 0],
  [18, -16],
  [-18, -16],
];

export function placeVocabularyLabels(
  candidates: LabelCandidate[],
  reserved: LabelRect[],
  canvas: { width: number; height: number },
  pool = VOCAB_LABEL_POOL,
): PlacedLabel[] {
  const ordered = candidates.slice().sort((a, b) => a.priority - b.priority || a.id - b.id);
  const placed: PlacedLabel[] = [];
  const pad = 4;
  for (const c of ordered) {
    if (placed.length >= pool) break;
    const size = estimateLabelSize(c.text, c.sub);
    let accepted: PlacedLabel | null = null;
    for (const [ox, oy] of OFFSETS) {
      const box: LabelRect = {
        x: c.sx + ox - size.w / 2,
        y: c.sy + oy - size.h,
        w: size.w,
        h: size.h,
      };
      if (box.x < pad || box.y < pad || box.x + box.w > canvas.width - pad || box.y + box.h > canvas.height - pad) {
        continue;
      }
      if (reserved.some((r) => rectsOverlap(box, r)) || placed.some((p) => rectsOverlap(box, p))) continue;
      accepted = { ...c, ...box };
      break;
    }
    if (accepted) placed.push(accepted);
  }
  return placed;
}

let currentLabels: PlacedLabel[] = [];
const listeners = new Set<() => void>();

export function overlayReserved(width: number, height: number): LabelRect[] {
  const canvas = document.querySelector(".glass-canvas") as HTMLElement | null;
  const el =
    document.querySelector("[data-testid='output-chrome']") ??
    document.querySelector("[data-testid='embedding-chrome']") ??
    document.querySelector("[data-testid='distribution-chrome']") ??
    document.querySelector("[data-testid='vocabulary-chrome']");
  if (!el || !canvas) return [{ x: 0, y: 0, w: width, h: Math.min(96, height * 0.22) }];
  const a = el.getBoundingClientRect();
  const b = canvas.getBoundingClientRect();
  return [{ x: a.left - b.left - 6, y: a.top - b.top - 6, w: a.width + 12, h: a.height + 12 }];
}

export function getVocabularyLabels(): PlacedLabel[] {
  return currentLabels;
}

export function setVocabularyLabels(next: PlacedLabel[]): void {
  if (
    currentLabels.length === next.length &&
    currentLabels.every(
      (p, i) => p.id === next[i]?.id && p.text === next[i]?.text && p.sub === next[i]?.sub && p.x === next[i]?.x && p.y === next[i]?.y,
    )
  ) {
    return;
  }
  currentLabels = next;
  for (const fn of listeners) fn();
}

export function subscribeVocabularyLabels(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}
