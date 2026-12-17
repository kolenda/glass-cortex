import type { InspectionSide } from "./types";

type Props = {
  side: InspectionSide;
  labels: string[];
  ids: number[];
  position: number;
  onPick: (index: number) => void;
};

export function TokenStrip({ side, labels, ids, position, onPick }: Props) {
  return (
    <div className="token-strip" data-side={side} role="listbox" aria-label={`Tokens ${side}`}>
      {labels.map((lab, i) => (
        <button
          key={`${side}-${i}-${ids[i]}`}
          type="button"
          role="option"
          aria-selected={i === position}
          className={`token-chip${i === position ? " active" : ""}`}
          title={`#${i} id=${ids[i]}`}
          onClick={() => onPick(i)}
        >
          <span className="token-idx">{i}</span>
          <span className="token-lab">{lab === "" ? "␠" : lab}</span>
        </button>
      ))}
    </div>
  );
}