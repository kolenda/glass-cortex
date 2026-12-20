import fs from 'node:fs';
import create from '../../../public/wasm/glass-cortex.js';
import { fileURLToPath } from 'node:url';
const bin = n => fs.readFileSync(new URL('../../../public/models/stories260K/' + n + '.bin', import.meta.url));
const model = bin('stories260K'),
  tok = bin('tok512');
const m = await create({
  locateFile: n => fileURLToPath(new URL('../../../public/wasm/' + n, import.meta.url))
});
function upload(b) {
  let p = m._malloc(b.length);
  m.HEAPU8.set(b, p);
  return p;
}
const a = upload(model),
  b = upload(tok),
  err = m.initEngine(a, model.length, b, tok.length);
if (err) throw Error(err);
m._free(a);
m._free(b);
const arr = v => {
  if (!v.size) return Array.from(v);
  let x = Array.from({
    length: v.size()
  }, (_, i) => v.get(i));
  v.delete();
  return x;
};
const vec = ids => {
  let v = new m.VectorInt();
  for (let i of ids) v.push_back(i);
  return v;
};
export function capture(ids) {
  const v = vec(ids),
    s = m.openSessionIds(v);
  v.delete();
  if (s.error) throw Error(s.error);
  const p = ids.length - 1,
    raw = m.capturePosition(s.sessionId, p);
  if (raw.error) throw Error(raw.error);
  const values = Float32Array.from(arr(raw.values)),
    descriptors = arr(raw.descriptors),
    T = (l, k) => {
      let d = descriptors.find(d => d.layer === l && d.stage === k);
      return values.subarray(d.offsetFloats, d.offsetFloats + d.rows * d.cols);
    };
  m.closeSession(s.sessionId);
  return {
    values,
    descriptors,
    T,
    position: p,
    schemaVersion: raw.schemaVersion
  };
}
const bytes = new Float32Array(model.buffer, model.byteOffset + 28, (model.length - 28) / 4);
let pos = 0;
export const W = [32768, 0, 320, 20480, 10240, 10240, 20480, 320, 55040, 55040, 55040, 64].map(n => bytes.subarray(pos, pos += n));
export const tile = (id, L, j0, j1, i0, i1) => {
  let cols = id === 9 ? 172 : 64;
  let x = [];
  for (let j = j0; j < j1; j++) {
    let off = (id === 0 || id === 11 ? 0 : L * W[id].length / 5) + j * cols;
    x.push(...W[id].subarray(off + i0, off + i1));
  }
  return Float32Array.from(x);
};
export const f = Math.fround;
export function dot(x, w) {
  let sum = 0,
    terms = [],
    prefixes = [0];
  for (let i = 0; i < x.length; i++) {
    let c = f(x[i] * w[i]);
    terms.push(c);
    prefixes.push(sum = f(sum + c));
  }
  return {
    terms,
    prefixes,
    sum
  };
}
export function wo(s) {
  const x = s.T(2, 9),
    w = tile(6, 2, 28, 29, 0, 64),
    y = s.T(2, 10)[28];
  return {
    ...dot(x, w),
    x,
    w,
    y
  };
}
export function soft(x) {
  let max = Math.max(...x),
    a = Float32Array.from(x, v => Math.exp(f(v - max))),
    sum = a.reduce((s, v) => f(s + v), 0);
  return a.map(v => v / sum);
}
function norm(x, w) {
  let ss = x.reduce((s, v) => f(s + f(v * v)), 0),
    r = f(1 / f(Math.sqrt(f(f(ss / x.length) + f(1e-5)))));
  return x.map((v, i) => w[i] * f(r * v));
}
const add = (a, b) => a.map((v, i) => v + b[i]);
function rot(x, p) {
  return x.map((v, i) => {
    let t = f(p * f(1 / f(10000 ** ((i & 6) / 8))));
    return f(v * f(Math.cos(t))) + f((i % 2 ? 1 : -1) * x[i ^ 1] * f(Math.sin(t)));
  });
}
export function forward(ids, perturb) {
  const past = Array.from({
    length: 5
  }, () => []);
  let R = {};
  for (let p = 0; p < ids.length; p++) {
    let x = W[0].slice(ids[p] * 64, ids[p] * 64 + 64);
    for (let l = 0; l < 5; l++) {
      let A = R[l] = [x],
        weight = id => W[id].subarray(l * W[id].length / 5, (l + 1) * W[id].length / 5);
      function mat(z, id) {
        let w = weight(id),
          out = new Float32Array(w.length / z.length);
        for (let j = 0, k = 0; j < out.length; j++) {
          let s = 0;
          for (let i = 0; i < z.length; i++) s = f(s + f(w[k++] * z[i]));
          out[j] = s;
        }
        return out;
      }
      A[1] = norm(x, weight(2));
      for (let i = 2; i <= 4; i++) A[i] = mat(A[1], i + 1);
      A[5] = rot(A[2], p);
      A[6] = rot(A[3], p);
      past[l].push([A[6], A[4]]);
      A[7] = new Float32Array(8 * (p + 1));
      A[8] = new Float32Array(A[7].length);
      A[9] = new Float32Array(64);
      for (let h = 0; h < 8; h++) {
        let k = (h >> 1) * 8,
          r = h * (p + 1),
          q = A[5].subarray(h * 8, h * 8 + 8);
        for (let t = 0; t <= p; t++) A[7][r + t] = dot(q, past[l][t][0].subarray(k, k + 8)).sum / f(Math.sqrt(8));
        A[8].set(soft(A[7].subarray(r, r + p + 1)), r);
        for (let d = 0; d < 8; d++) for (let t = 0; t <= p; t++) A[9][h * 8 + d] += f(A[8][r + t] * past[l][t][1][k + d]);
      }
      A[10] = mat(A[9], 6);
      A[11] = add(x, A[10]);
      A[12] = norm(A[11], weight(7));
      A[13] = mat(A[12], 8);
      A[14] = mat(A[12], 10);
      A[15] = A[13].map((v, i) => f(v * f(1 / f(1 + f(Math.exp(-v))))) * A[14][i]);
      A[16] = mat(A[15], 9);
      x = A[17] = add(A[11], A[16]);
      if (perturb?.l === l && p === ids.length - 1) x[perturb.i] += f(perturb.h);
    }
  }
  const z = norm(R[4][17], W[11]);
  R[-1] = {
    18: z,
    19: Float32Array.from({
      length: 512
    }, (_, j) => dot(z, W[0].subarray(j * 64, j * 64 + 64)).sum)
  };
  return {
    R,
    past
  };
}
export { m };
