import { useCallback, useLayoutEffect, useRef, useState } from "react";
import type { InspectionFrame } from "./inspectionTypes";

// Keep the candidate stable throughout the Canvas commit and draw. A newer
// worker publication is picked up only after the current presentation is visible.
export function usePresentation(ready: InspectionFrame | null, seekVersion: string) {
  const [candidate, setCandidate] = useState(ready);
  const [ack, setAck] = useState<string | null>(null);
  const [painted, setPainted] = useState<string | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const committed = useRef<string | null>(null);
  const previousSeek = useRef(seekVersion);
  const candidateId = candidate ? `${candidate.target.sourceEpoch}/${candidate.frameId}` : "empty";
  const sameContent = candidate && ready && candidate.target.sourceEpoch === ready.target.sourceEpoch &&
    candidate.A.snapshot === ready.A.snapshot && candidate.B.snapshot === ready.B.snapshot &&
    candidate.detail.traceA === ready.detail.traceA && candidate.detail.traceB === ready.detail.traceB &&
    candidate.parentA?.snapshot === ready.parentA?.snapshot && candidate.parentB?.snapshot === ready.parentB?.snapshot &&
    candidate.target.k === ready.target.k && candidate.detail.status === ready.detail.status;
  useLayoutEffect(() => {
    const changed = previousSeek.current !== seekVersion;
    previousSeek.current = seekVersion;
    const epochChanged = candidate?.target.sourceEpoch !== ready?.target.sourceEpoch;
    if (ready && !epochChanged && ((ready.A.status === "missing" && !!ready.A.source) || (ready.B.status === "missing" && !!ready.B.source) || ready.detail.status === "missing")) return;
    if (!ready || epochChanged || changed || (painted === ack && ack !== null && ack.startsWith(JSON.stringify([candidateId]).slice(0, -1) + ","))) {
      if (!sameContent && (ready?.frameId !== candidate?.frameId || epochChanged)) setCandidate(ready);
    }
  }, [ready, candidate, seekVersion, painted, ack, candidateId, sameContent]);
  const drawn = useCallback((key: string) => {
    if (committed.current === key) { setAck(key); setFailure(null); }
  }, []);
  const failed = useCallback((message: string) => { setAck(null); setPainted(null); setFailure(message); }, []);
  function useCommit(key: string) {
    useLayoutEffect(() => {
      committed.current = key;
      if (!window.WebGL2RenderingContext) drawn(key);
    }, [key]);
    useLayoutEffect(() => {
      if (ack !== key) return;
      let second = 0;
      const first = requestAnimationFrame(() => { second = requestAnimationFrame(() => setPainted(key)); });
      return () => { cancelAnimationFrame(first); cancelAnimationFrame(second); };
    }, [ack, key]);
    return ack !== key;
  }
  return { candidate, candidateId, drawn, failed, failure, useCommit };
}
