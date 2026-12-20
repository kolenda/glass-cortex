export function fakeSnap(sessionId, p, marker = 0) {
  let count = 0;
  const descriptors = Array.from({ length: 92 }, (_, i) => {
    const layer = i < 90 ? Math.floor(i / 18) : -1;
    const stage = i < 90 ? i % 18 : 18 + (i - 90);
    const rows = [64,64,8,4,4,8,4,8,8,8,64,64,64,172,172,172,64,64,64,512][stage];
    const cols = [7,8].includes(stage) ? p+1 : rows <= 8 ? 8 : 1;
    const offsetFloats = count;
    count += rows * cols;
    return { stage, layer, head: -1, offsetFloats, rows, cols, rank: cols === 1 ? 1 : 2 };
  });
  const values = new Float32Array(count);
  values[0] = marker;
  return { sessionId, position: p, schemaVersion: 2, floatCount: values.length, values, descriptors, timingMs: 0 };
}

