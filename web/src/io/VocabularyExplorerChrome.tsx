import { useMemo } from "react";
import type { VocabularyEntry } from "./vocabulary";
import type { VocabularyView } from "./VocabularyPanel";
import { buildVocabularyUsage, filterVocabularyEntries } from "./vocabularyFilter";

type Props = {
  view: VocabularyView;
  onView: (view: VocabularyView) => void;
  entries: VocabularyEntry[] | null;
  idsA: readonly number[] | null;
  idsB: readonly number[] | null;
  onFit: () => void;
  onFocusMatch: () => void;
  visible: boolean;
};

export function VocabularyExplorerChrome({
  view,
  onView,
  entries,
  idsA,
  idsB,
  onFit,
  onFocusMatch,
  visible,
}: Props) {
  const usage = useMemo(() => buildVocabularyUsage(idsA, idsB), [idsA, idsB]);
  const rows = useMemo(
    () => filterVocabularyEntries(entries, view.query, view.filter, usage),
    [entries, view.query, view.filter, usage],
  );
  if (!visible) return null;
  return (
    <div className="gc-vocab-chrome" data-testid="vocabulary-chrome">
      <div className="gc-vocab-chrome-head">
        <strong>Vocabulary Explorer</strong>
        <div className="gc-vocab-surface" role="group" aria-label="View mode">
          <button
            type="button"
            className={view.surface === "3d" ? "active" : ""}
            aria-pressed={view.surface === "3d"}
            onClick={() => onView({ ...view, surface: "3d" })}
          >
            3D
          </button>
          <button
            type="button"
            className={view.surface === "table" ? "active" : ""}
            aria-pressed={view.surface === "table"}
            onClick={() => onView({ ...view, surface: "table" })}
          >
            Table
          </button>
        </div>
      </div>
      <div className="gc-vocab-controls gc-vocab-chrome-controls">
        <label>
          Search ID, text or hex
          <input
            data-testid="vocabulary-search"
            value={view.query}
            onChange={(e) => onView({ ...view, query: e.target.value, scroll: 0 })}
            placeholder="e.g. 269, space, 0xFF"
          />
        </label>
        <label>
          Filter
          <select value={view.filter} onChange={(e) => onView({ ...view, filter: e.target.value, scroll: 0 })}>
            <option value="all">All</option>
            <option value="special">Special</option>
            <option value="byte">Byte fallback</option>
            <option value="normal">Normal</option>
            <option value="A">Used in A</option>
            <option value="B">Used in B</option>
          </select>
        </label>
        <span>{rows.length} / 512</span>
        <button type="button" onClick={onFit}>
          Fit vocabulary
        </button>
        {rows.length === 1 ? (
          <button type="button" onClick={onFocusMatch}>
            Focus match
          </button>
        ) : null}
      </div>
      {view.surface === "3d" ? (
        <div className="gc-vocab-legend" aria-label="Vocabulary legend">
          <span className="special">Special</span>
          <span className="byte">Byte fallback</span>
          <span className="normal">Normal</span>
          <span className="usage-a">Prompt A</span>
          <span className="usage-b">Prompt B</span>
          <span className="usage-both">Both</span>
          <span className="dim">Filtered out</span>
        </div>
      ) : null}
    </div>
  );
}