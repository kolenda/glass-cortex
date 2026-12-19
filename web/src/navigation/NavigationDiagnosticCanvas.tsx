import { useEffect, useRef } from "react";
import { navDiagnosticsStore } from "./navDiagnosticsStore";

export function NavigationDiagnosticCanvas({ canvasSelector = "canvas" }: { canvasSelector?: string }) {
  const overlayRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const settings = navDiagnosticsStore.settings;
      const overlay = overlayRef.current;
      const glCanvas = document.querySelector(canvasSelector) as HTMLCanvasElement | null;
      if (!overlay || !glCanvas) {
        raf = requestAnimationFrame(draw);
        return;
      }
      const active =
        settings.boundingBoxes || settings.raycastHit || settings.semanticZoomCandidate;
      if (!active) {
        overlay.style.display = "none";
        raf = requestAnimationFrame(draw);
        return;
      }
      const rect = glCanvas.getBoundingClientRect();
      overlay.style.display = "block";
      overlay.width = Math.max(1, Math.floor(rect.width));
      overlay.height = Math.max(1, Math.floor(rect.height));
      overlay.style.left = `${rect.left}px`;
      overlay.style.top = `${rect.top}px`;
      overlay.style.width = `${rect.width}px`;
      overlay.style.height = `${rect.height}px`;

      const ctx = overlay.getContext("2d");
      if (!ctx) {
        raf = requestAnimationFrame(draw);
        return;
      }
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      const snap = navDiagnosticsStore.snapshot;
      const ox = rect.left;
      const oy = rect.top;

      if (settings.boundingBoxes) {
        ctx.strokeStyle = "rgba(68,136,255,0.9)";
        ctx.lineWidth = 1;
        for (const b of snap.debugBounds) {
          strokePoly(ctx, b.cornersCanvas, ox, oy);
        }
      }
      if (settings.semanticZoomCandidate && snap.candidateBounds) {
        ctx.strokeStyle = "rgba(255,204,0,0.95)";
        ctx.lineWidth = 2;
        strokePoly(ctx, snap.candidateBounds.cornersCanvas, ox, oy);
      }
      if (settings.raycastHit && snap.lastRaycast) {
        const [hx, hy] = snap.lastRaycast.canvas;
        ctx.fillStyle = "rgba(0,255,136,0.95)";
        ctx.beginPath();
        ctx.arc(hx - ox, hy - oy, 5, 0, Math.PI * 2);
        ctx.fill();
        if (snap.pointerCanvas) {
          const [px, py] = snap.pointerCanvas;
          ctx.strokeStyle = "rgba(0,255,136,0.5)";
          ctx.beginPath();
          ctx.moveTo(px - ox, py - oy);
          ctx.lineTo(hx - ox, hy - oy);
          ctx.stroke();
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [canvasSelector]);

  return <canvas ref={overlayRef} className="gc-nav-debug-canvas" aria-hidden />;
}

function strokePoly(
  ctx: CanvasRenderingContext2D,
  corners: [number, number][],
  ox: number,
  oy: number,
): void {
  if (corners.length < 2) return;
  ctx.beginPath();
  const [x0, y0] = corners[0]!;
  ctx.moveTo(x0 - ox, y0 - oy);
  for (let i = 1; i < corners.length; i++) {
    const [x, y] = corners[i]!;
    ctx.lineTo(x - ox, y - oy);
  }
  ctx.closePath();
  ctx.stroke();
}