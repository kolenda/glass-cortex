export type TensorStats = {
  min: number;
  max: number;
  mean: number;
  rms: number;
  histogram: number[];
};

export function stats1d(data: Float32Array | number[]): TensorStats | null {
  const n = data.length;
  if (n < 1) return null;
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sumSq = 0;
  const bins = 32;
  const histogram = new Array(bins).fill(0);
  for (let i = 0; i < n; i++) {
    const v = data[i];
    if (!Number.isFinite(v)) return null;
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sumSq += v * v;
    const t = max === min ? 0 : (v - min) / (max - min);
    const b = Math.min(bins - 1, Math.floor(t * bins));
    histogram[b]++;
  }
  return { min, max, mean: sum / n, rms: Math.sqrt(sumSq / n), histogram };
}

export function histogram32(data: Float32Array): { bins: number[]; edges: number[] } {
  const st = stats1d(data);
  if (!st) return { bins: [], edges: [] };
  const edges: number[] = [];
  for (let i = 0; i <= 32; i++) edges.push(st.min + ((st.max - st.min) * i) / 32);
  return { bins: st.histogram, edges };
}