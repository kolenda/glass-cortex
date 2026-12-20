/**
 * Test-only instrumentation: inject embind ledger into inference.worker (GC.4.3R3+).
 * Not used in production bundles; wired from worker-embind.mjs route hook.
 */
export const LEDGER_SNIPPET = `
(function(){
  if (self.__gcH12) return;
  const live = new Map();
  const counts = { created:0, deleted:0, deleteCalls:0, doubleDelete:0, deleteErrors:0, byKind:{} };
  function isOwned(v){ return !!(v && typeof v.delete==='function' && typeof v.size==='function'); }
  function wrapVec(kind, vec){
    if (!isOwned(vec) || live.has(vec)) return vec;
    counts.created++;
    counts.byKind[kind]=(counts.byKind[kind]||0)+1;
    const rec={kind, deleted:false};
    live.set(vec, rec);
    const orig=vec.delete.bind(vec);
    vec.delete=function(){
      counts.deleteCalls++;
      if(rec.deleted) counts.doubleDelete++;
      try{
        const out=orig();
        if(!rec.deleted){ rec.deleted=true; counts.deleted++; live.delete(vec); }
        return out;
      }catch(e){ counts.deleteErrors++; throw e; }
    };
    return vec;
  }
  function wrapResult(kind, result){
    if(!result || typeof result!=='object') return result;
    if(isOwned(result)) return wrapVec(kind, result);
    for (const [name,value] of Object.entries(result)) {
      if (isOwned(value)) wrapVec(kind+'.'+name, value);
      else if (value && typeof value.size==='function') wrapVec(kind+'.'+name, value);
      else if (Array.isArray(value)) value.forEach((row,i)=>{ if(isOwned(row)) wrapVec(kind+'.'+name+'['+i+']', row); });
    }
    return result;
  }
  self.__gcWrapMod = function(mod){
    return new Proxy(mod, {
      get(target, key){
        if(key==='VectorInt' || key==='VectorFloat'){
          const C=target[key];
          if(!C) return C;
          return new Proxy(C, { construct(Ctor, args){ return wrapVec(String(key), new Ctor(...args)); } });
        }
        const value=target[key];
        if(typeof value!=='function') return value;
        const tracked=['openSession','openSessionIds','sessionView','sessionEndLogits','capturePosition','readWeightTile','readKvSlice','startSensitivity','startSensitivityBlocks','peekSensitivity','runPrompt'];
        if(!tracked.includes(String(key))) return value.bind(target);
        return (...args)=>wrapResult(String(key), value.apply(target, args));
      }
    });
  };
  self.__gcH12 = {
    snap(){
      const kinds={};
      for (const rec of live.values()) kinds[rec.kind]=(kinds[rec.kind]||0)+1;
      return {
        created: counts.created,
        deleted: counts.deleted,
        live: live.size,
        balance: counts.created-counts.deleted,
        deleteCalls: counts.deleteCalls,
        doubleDelete: counts.doubleDelete,
        deleteErrors: counts.deleteErrors,
        byKind: {...counts.byKind},
        liveKinds: kinds,
      };
    }
  };
})();
`;

const SNAP_LISTENER = `
self.addEventListener('message', (e) => {
  const d = e.data;
  if (d && d.type === '__gcLedgerSnap' && self.__gcH12) {
  self.postMessage({ type: '__gcLedgerSnap', requestId: d.requestId, snap: self.__gcH12.snap() });
  }
});
`;

export function patchInferenceWorkerSource(body) {
  if (!body.includes("mod = await loadModule();")) return null;
  return (
    LEDGER_SNIPPET +
    "\n" +
    body.replace(
      "mod = await loadModule();",
      "mod = await loadModule(); mod = self.__gcWrapMod(mod);",
    ) +
    "\n" +
    SNAP_LISTENER
  );
}