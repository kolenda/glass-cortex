import { useCallback, useEffect, useRef, useState } from "react";
import type { InspectOperationResponse, WorkerOut } from "../worker/types";
import type { OperationTrace } from "./operationTrace";

export function useOperationInspect(worker: Worker | null, runId: number) {
  const [trace, setTrace] = useState<OperationTrace | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const revisionRef = useRef(0);
  const pendingRef = useRef<number | null>(null);

  useEffect(() => {
    revisionRef.current += 1;
    setTrace(null);
    setError(null);
    setLoading(false);
  }, [runId]);

  const explain = useCallback(
    (args: {
      sessionId: number;
      position: number;
      layer: number;
      stage: number;
      outputIndex: number;
      side: "A" | "B";
    }) => {
      if (!worker) return;
      const revision = ++revisionRef.current;
      const requestId = revision;
      pendingRef.current = requestId;
      setTrace(null);
      setLoading(true);
      setError(null);
      const onMsg = (ev: MessageEvent<WorkerOut>) => {
        const m = ev.data as InspectOperationResponse;
        if (m.type !== "inspectOperation" || m.requestId !== requestId) return;
        if (m.revision !== revision) return;
        worker.removeEventListener("message", onMsg);
        if (pendingRef.current !== requestId || revisionRef.current!==revision) return;
        pendingRef.current = null;
        setLoading(false);
        if (!m.ok || !m.trace) {
          setError(m.error ?? "trace failed");
          setTrace(null);
          return;
        }
        setTrace(m.trace);
      };
      worker.addEventListener("message", onMsg);
      worker.postMessage({
        type: "inspectOperation",
        requestId,
        runId,
        revision,
        sessionId: args.sessionId,
        position: args.position,
        layer: args.layer,
        stage: args.stage,
        outputIndex: args.outputIndex,
        side: args.side,
      });
    },
    [worker, runId],
  );

  return { trace, loading, error, explain, clear: () => {pendingRef.current=null;setLoading(false);setError(null);setTrace(null)} };
}