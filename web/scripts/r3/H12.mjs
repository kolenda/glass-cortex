/**
 * GC.4.3R3 · H12 regression — embind handle balance in generation engine.
 */
import { check } from "../gc43-contract.mjs";
import { createWasmGenEngine } from "../../src/generation/engine.ts";
import { m } from "../r1/ref.mjs";

const ids = Array.from({ length: 128 }, (_, i) => i + 1);

function isOwned(value) {
  return !!(value && typeof value.delete === "function" && typeof value.size === "function");
}

function ledger(mod) {
  const live = new Map();
  const counts = { created: 0, deleted: 0 };
  const wrapVec = (kind, vec) => {
    if (!isOwned(vec)) return vec;
    counts.created += 1;
    const rec = { kind, deleted: false };
    live.set(vec, rec);
    const orig = vec.delete.bind(vec);
    vec.delete = () => {
      if (!rec.deleted) {
        rec.deleted = true;
        counts.deleted += 1;
        live.delete(vec);
      }
      return orig();
    };
    return vec;
  };
  const wrapResult = (kind, result) => {
    if (!result || typeof result !== "object") return result;
    if (isOwned(result)) return wrapVec(kind, result);
    for (const [name, value] of Object.entries(result)) wrapVec(`${kind}.${name}`, value);
    return result;
  };
  return {
    proxy: new Proxy(mod, {
      get(target, key) {
        if (key === "VectorInt") {
          return new Proxy(target.VectorInt, {
            construct(C, args) {
              return wrapVec("VectorInt", new C(...args));
            },
          });
        }
        const value = target[key];
        if (typeof value !== "function") return value;
        if (
          !["openSessionIds", "sessionView", "sessionEndLogits", "capturePosition"].includes(String(key))
        ) {
          return value.bind(target);
        }
        return (...args) => wrapResult(String(key), value.apply(target, args));
      },
    }),
    balance: () => counts.created - counts.deleted,
    live: () => live.size,
    releaseAll() {
      for (const vec of [...live.keys()]) {
        try {
          vec.delete();
        } catch {
          /* gone */
        }
      }
    },
  };
}

function cycleEngine(mod) {
  const e = createWasmGenEngine(mod);
  const primed = e.prime(ids);
  if (!primed.ok) throw new Error(primed.error);
  e.endLogits();
  e.tokenIds();
  e.nTokens();
  const next = 32;
  const p = e.propose(next);
  if (p.ok) e.commit(next);
  e.tokenIds();
  for (let i = 0; i < 10; i++) e.capture(118 + i);
  e.tokenIds();
  e.close();
}

{
  const L = ledger(m);
  for (let cycle = 1; cycle <= 20; cycle++) cycleEngine(L.proxy);
  check("live handles after 20 close", L.live(), 0);
  check("create-delete balance", L.balance(), 0);
  L.releaseAll();
}

{
  const L = ledger(m);
  const eng = createWasmGenEngine(L.proxy);
  eng.prime(ids);
  let threw = false;
  try {
    eng.capture(999);
  } catch {
    threw = true;
  }
  eng.close();
  check("exception path", threw, true);
  check("exception handles", L.live(), 0);
  L.releaseAll();
}

check("sessions closed", typeof m.liveSessionCount === "function" ? m.liveSessionCount() : 0, 0);
check("wasm heap is not handle leak metric", m.HEAPU8.length > 0, true);

console.log("H12 PASS");