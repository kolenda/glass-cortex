import { useEffect, useState } from "react";
import { navDiagnosticsStore, type RecordingStats } from "./navDiagnosticsStore";
import { useNavDiagnosticsSettings } from "./useNavDiagnosticsSettings";

function formatMs(ms: number): string {
  const s = Math.floor(ms / 1000);
  const m = Math.floor(s / 60);
  const rs = s % 60;
  return `${m}:${rs.toString().padStart(2, "0")}.${Math.floor((ms % 1000) / 100)}`;
}

export function NavigationRecorderHud() {
  const settings = useNavDiagnosticsSettings();
  const [stats, setStats] = useState<RecordingStats>(() => navDiagnosticsStore.getRecordingStats());

  useEffect(() => {
    if (!settings.recording) return;
    const id = setInterval(() => setStats(navDiagnosticsStore.getRecordingStats()), 200);
    return () => clearInterval(id);
  }, [settings.recording]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "F8") return;
      if (!navDiagnosticsStore.settings.recording) return;
      e.preventDefault();
      navDiagnosticsStore.markProblem("F8");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  if (!settings.recording) return null;

  return (
    <div className="gc-nav-rec-hud" role="status" aria-live="polite">
      <div className="gc-nav-rec-dot">REC</div>
      <div>
        {formatMs(stats.elapsedMs)} · {stats.eventCount} ev · {(stats.byteEstimate / 1024).toFixed(0)} KiB
      </div>
      {settings.recordingName ? <div>“{settings.recordingName}”</div> : null}
      {stats.bufferWarning ? (
        <div className="gc-nav-rec-warn">Buffer trimming — replay may be partial ({stats.droppedEvents} dropped)</div>
      ) : null}
      <div className="gc-nav-rec-hint">F8 = Mark problem</div>
    </div>
  );
}