import { useEffect, useState } from "react";
import { sceneStats } from "./sceneStats";
import { getRenderSettings, renderSettingsStore } from "./renderSettingsStore";

export function RenderStatsOverlay() {
  const [show, setShow] = useState(() => getRenderSettings().showStats);
  const [snap, setSnap] = useState({ ...sceneStats });

  useEffect(() => renderSettingsStore.subscribe(() => setShow(getRenderSettings().showStats)), []);

  useEffect(() => {
    if (!show) return;
    let raf = 0;
    const tick = () => {
      setSnap({ ...sceneStats });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [show]);

  if (!show) return null;

  return (
    <div className="gc-stats-overlay" aria-live="polite">
      <div>
        FPS {snap.fps.toFixed(0)} · {snap.frameMs.toFixed(1)} ms
      </div>
      <div>
        Draw {snap.drawCalls} · Tris {(snap.triangles / 1000).toFixed(1)}k · Fibers {snap.fibers}
      </div>
      <div>
        DPR {snap.pixelRatio.toFixed(2)} · {snap.width}×{snap.height}
      </div>
      {snap.gpu ? <div className="gc-stats-gpu">{snap.gpu}</div> : null}
    </div>
  );
}