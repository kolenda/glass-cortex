import { softmaxDistribution, type SoftmaxDistribution } from "../inspection/distribution.ts";
import { logitsFromSnapshot } from "../inspection/tensorResolver.ts";
import type { PositionSnapshot } from "../inspection/types.ts";

export type Ranking = { dist: SoftmaxDistribution; order: number[]; rankById: number[] };
export function rankingFromSnapshot(snapshot: PositionSnapshot | null): Ranking | null {
  const z = snapshot && logitsFromSnapshot(snapshot, 512);
  if (!z || z.length !== 512 || Array.from(z).some(v => !Number.isFinite(v))) return null;
  return rankingFromLogits(z);
}
export function rankingFromLogits(z: ArrayLike<number>): Ranking | null {
  if (z.length !== 512 || Array.from(z).some(v => !Number.isFinite(v))) return null;
  const dist = softmaxDistribution(z);
  const order = Array.from({ length: 512 }, (_, id) => id).sort((a, b) => dist.probs[b] - dist.probs[a] || a - b);
  const rankById = Array<number>(512);
  order.forEach((id, i) => { rankById[id] = i && dist.probs[id] === dist.probs[order[i - 1]] ? rankById[order[i - 1]] : i + 1; });
  return { dist, order, rankById };
}
