import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { DraftField, TimelineAction, TimelineSnapshot } from "./timelineTypes.ts";
import { IconSampler } from "./timelineIcons.tsx";

type Props = {
  snapshot: TimelineSnapshot;
  dispatch: (action: TimelineAction) => void;
};

const FIELDS: { key: DraftField; label: string; type: "number" | "text" }[] = [
  { key: "temperature", label: "Temperature", type: "number" },
  { key: "topK", label: "Top-K", type: "number" },
  { key: "topP", label: "Top-P", type: "number" },
  { key: "seedHex", label: "Seed (hex)", type: "text" },
  { key: "maxNewTokens", label: "Max new tokens", type: "number" },
];

export function SamplerPopover({ snapshot, dispatch }: Props) {
  const [open, setOpen] = useState(false);
  const [anchor, setAnchor] = useState<{ top: number; left: number } | null>(null);
  const popId = useId();
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popRef = useRef<HTMLDivElement>(null);
  const { draft, draftErrors, filtersEnabled, draftDirty, activeConfig, vocabSize } = snapshot;

  useLayoutEffect(() => {
    if (!open || !triggerRef.current) return;
    const r = triggerRef.current.getBoundingClientRect();
    setAnchor({ top: r.bottom + 4, left: r.left });
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      const t = e.target as Node;
      if (rootRef.current?.contains(t) || popRef.current?.contains(t)) return;
      setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      setOpen(false);
    };
    document.addEventListener("mousedown", onDoc);
    window.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("mousedown", onDoc);
      window.removeEventListener("keydown", onKey, true);
    };
  }, [open]);

  const patch = (key: DraftField, raw: string) => {
    if (key === "seedHex") {
      dispatch({ type: "editDraft", patch: { seedHex: raw } });
      return;
    }
    const num = Number(raw);
    dispatch({ type: "editDraft", patch: { [key]: num } as Partial<typeof draft> });
  };

  const disabledFilter = !filtersEnabled;

  const popover =
    open && anchor ? (
      <div
        id={popId}
        ref={popRef}
        className="gt-sampler-pop gt-sampler-pop-portal"
        role="dialog"
        aria-label="Sampler configuration"
        style={{ top: anchor.top, left: anchor.left }}
      >
        {draftDirty && activeConfig ? (
          <p className="gt-draft-note">
            Draft differs from the active run. Generate applies the draft; Restart uses the active run.
          </p>
        ) : null}
        {!filtersEnabled ? (
          <p className="gt-draft-note">Temperature 0 — top-K and top-P are disabled (greedy).</p>
        ) : null}
        <fieldset className="gt-sampler-fields">
          {FIELDS.map(({ key, label, type }) => {
            const err = draftErrors[key];
            const val = draft[key];
            const filterOff = disabledFilter && (key === "topK" || key === "topP");
            return (
              <label key={key} className={`gt-field${err ? " invalid" : ""}`}>
                <span>{label}</span>
                <input
                  type={type}
                  value={String(val)}
                  disabled={filterOff}
                  aria-invalid={err ? true : undefined}
                  aria-describedby={err ? `${key}-err` : undefined}
                  step={key === "topP" ? 0.05 : key === "temperature" ? 0.1 : 1}
                  onChange={(e) => patch(key, e.target.value)}
                />
                {err ? (
                  <span id={`${key}-err`} className="gt-field-err" role="alert">
                    {err}
                  </span>
                ) : null}
              </label>
            );
          })}
        </fieldset>
        {vocabSize != null ? (
          <p className="gt-vocab-hint">Vocabulary size: {vocabSize}</p>
        ) : (
          <p className="gt-field-err" role="alert">
            Vocabulary not ready — generation is blocked.
          </p>
        )}
      </div>
    ) : null;

  return (
    <div className="gt-sampler" ref={rootRef}>
      <button
        ref={triggerRef}
        type="button"
        className={`gt-tbtn gt-sampler-trigger${open ? " open" : ""}${draftDirty ? " dirty" : ""}`}
        aria-expanded={open}
        aria-controls={popId}
        title="Sampler settings"
        onClick={() => setOpen((v) => !v)}
      >
        <IconSampler />
        <span className="gt-sampler-label">Sampler</span>
        {draftDirty ? <span className="gt-dirty-dot" title="Draft differs from active run" /> : null}
      </button>
      {popover ? createPortal(popover, document.body) : null}
    </div>
  );
}