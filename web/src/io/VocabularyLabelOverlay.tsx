import { useSyncExternalStore } from "react";
import { getVocabularyLabels, subscribeVocabularyLabels } from "./vocabularyLabels";

export function VocabularyLabelOverlay({ visible }: { visible: boolean }) {
  const labels = useSyncExternalStore(subscribeVocabularyLabels, getVocabularyLabels, getVocabularyLabels);
  if (!visible) return null;
  return (
    <div className="gc-vocab-label-layer" data-testid="vocabulary-labels" aria-hidden="true">
      {labels.map((l) => (
        <div
          key={l.id}
          className={`gc-vocab-label${l.priority === 0 ? " selected" : ""}`}
          style={{ left: l.x, top: l.y, width: l.w }}
          data-token-id={l.id}
        >
          <span className="gc-vocab-label-text">{l.text}</span>
          {l.sub ? <span className="gc-vocab-label-id">{l.sub}</span> : null}
        </div>
      ))}
    </div>
  );
}
