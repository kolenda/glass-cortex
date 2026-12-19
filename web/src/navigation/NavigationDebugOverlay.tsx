import { useEffect, useRef } from "react";
import { navDiagnosticsStore } from "./navDiagnosticsStore";
import { useNavDiagnosticsSettings } from "./useNavDiagnosticsSettings";

function fmt(v: unknown): string {
  if (v === null || v === undefined || v === "") return "N/A";
  if (typeof v === "number") return Number.isFinite(v) ? v.toFixed(4).replace(/\.?0+$/, (m) => (m === "." ? "" : m)) : "N/A";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (Array.isArray(v)) return v.map((x) => fmt(x)).join(", ");
  return String(v);
}

export function NavigationDebugOverlay() {
  const settings = useNavDiagnosticsSettings();
  const hostRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let timer: ReturnType<typeof setInterval> | null = null;
    const tick = () => {
      const host = hostRef.current;
      if (!host || !settings.overlayText) return;
      const s = navDiagnosticsStore.snapshot;
      host.textContent = [
        `LOD ${fmt(s.semanticLevel)} · ctx ${s.context}`,
        `hover ${fmt(s.hoveredId)} · sel ${fmt(s.selectedId)} · focus ${fmt(s.focusedId)}`,
        `parent ${fmt(s.parentId)} · expand ${fmt(s.canExpand)} · candidate ${fmt(s.candidateTargetId)}`,
        `q ${fmt(s.projectedQ)} · ctxQ ${fmt(s.contextQ)} · qFit ${fmt(s.qFit)}`,
        `enter ${fmt(s.enterThreshold)} · exit ${fmt(s.exitThreshold)}`,
        `wheel sign ${fmt(s.wheelSign)} · approach ${fmt(s.wheelApproach)}`,
        `transition ${s.transition ? `${s.transition.from}→${s.transition.to} p=${fmt(s.transition.progress)}` : "N/A"}`,
        `decision ${fmt(s.lastDecision)} · ${fmt(s.decisionReason)}`,
        s.camera
          ? `cam pos ${fmt(s.camera.position)} tgt ${fmt(s.camera.target)} dir ${fmt(s.camera.direction)} dist ${fmt(s.camera.distance)}`
          : "cam N/A",
        `pivot ${fmt(s.pivot)} · cellPx ${fmt(s.matrixCellPx)}`,
        s.lastRaycast ? `ray ${s.lastRaycast.id} (${s.lastRaycast.kind}) @ ${fmt(s.lastRaycast.canvas)}` : "ray N/A",
      ].join("\n");
    };
    const arm = () => {
      if (timer) clearInterval(timer);
      timer = null;
      if (!settings.overlayText) return;
      tick();
      timer = setInterval(tick, 100);
    };
    arm();
    return navDiagnosticsStore.subscribe(arm);
  }, [settings.overlayText]);

  if (!settings.overlayText) return null;

  return <div ref={hostRef} className="gc-nav-debug-overlay" aria-hidden />;
}