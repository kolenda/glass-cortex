export type RngState = bigint;

const MASK64 = (1n << 64n) - 1n;
const MULTIPLIER = 0x2545f4914f6cdd1dn;

export function rngFromSeed(seed: RngState): RngState {
  if (seed === 0n) {
    throw new Error("RNG seed must be non-zero");
  }
  return seed & MASK64;
}

/** xorshift64* — state after xors is stored; u32 from truncated 64-bit product. */
export function rngStep(state: RngState): { state: RngState; u32: number } {
  let s = state & MASK64;
  s ^= s >> 12n;
  s &= MASK64;
  s ^= (s << 25n) & MASK64;
  s ^= s >> 27n;
  s &= MASK64;
  const product = (s * MULTIPLIER) & MASK64;
  const u32 = Number((product >> 32n) & 0xffffffffn) >>> 0;
  return { state: s, u32 };
}

export function rngToHex(state: RngState): string {
  return (state & MASK64).toString(16).padStart(16, "0");
}

export function rngFromHex(hex: string): RngState {
  const normalized = hex.trim().toLowerCase();
  if (!/^[0-9a-f]{1,16}$/.test(normalized)) {
    throw new Error(`invalid RNG hex: ${hex}`);
  }
  const value = BigInt(`0x${normalized}`);
  if (value === 0n) {
    throw new Error("RNG seed must be non-zero");
  }
  return value & MASK64;
}

export function randomF32(state: RngState): { state: RngState; coin: number } {
  const stepped = rngStep(state);
  const coin = Math.fround(stepped.u32 >>> 8) / 16777216;
  return { state: stepped.state, coin };
}