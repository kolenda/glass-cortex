/** FP32 helpers aligned with engine libc math (via WASM when available). */

export type Fp32Bridge = {
  exp: (x: number) => number;
  sqrt: (x: number) => number;
  pow: (x: number, y: number) => number;
  sin: (x: number) => number;
  cos: (x: number) => number;
};

let bridge: Fp32Bridge | null = null;

export function setFp32Bridge(b: Fp32Bridge | null) {
  bridge = b;
}

export function f32(x: number): number {
  return Math.fround(x);
}

/** c = f32(f32(x) · f32(W)). Shared by traces, the inspector and Difference Explorer. */
export function linearTerm(x: number, w: number): number {
  return f32(f32(x) * f32(w));
}

export function fp32Exp(x: number): number {
  const v = bridge ? bridge.exp(x) : Math.exp(x);
  return f32(v);
}

export function fp32Sqrt(x: number): number {
  const v = bridge ? bridge.sqrt(x) : Math.sqrt(x);
  return f32(v);
}

export function fp32Pow(x: number, y: number): number {
  const v = bridge ? bridge.pow(x, y) : Math.pow(x, y);
  return f32(v);
}

export function fp32Sin(x: number): number {
  const v = bridge ? bridge.sin(x) : Math.sin(x);
  return f32(v);
}

export function fp32Cos(x: number): number {
  const v = bridge ? bridge.cos(x) : Math.cos(x);
  return f32(v);
}