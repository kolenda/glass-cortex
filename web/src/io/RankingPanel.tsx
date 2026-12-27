import type { VocabularyEntry } from "./vocabulary";
import { useMemo, useState } from "react";
import type { PositionSnapshot } from "../inspection/types.ts";
import { rankingFromSnapshot } from "./ranking.ts";
import "./ranking.css";

type Props = { onProjection: (id:number)=>void; vocabulary: VocabularyEntry[] | null; onVocabulary: (id:number)=>void; stage: "logit" | "probability"; a: PositionSnapshot | null; b: PositionSnapshot | null; side: "A" | "B" | "diff"; deltaAvailable: boolean; selected: number | null; onSelect: (id: number) => void; onExplain: (id: number, kind: "logit" | "probability") => void; limit?: number; onLimit?: (n: number) => void };
const fmt = (n: number) => n.toPrecision(7);
export function RankingPanel({onProjection,vocabulary,onVocabulary,stage,a,b,side,deltaAvailable,selected,onSelect,onExplain,limit: limitProp, onLimit}: Props) {
  const [localLimit, setLocalLimit] = useState(5);
  const limit = limitProp ?? localLimit;
  const setLimit = (n: number) => { onLimit?.(n); if (limitProp == null) setLocalLimit(n); };
  const ra = useMemo(() => rankingFromSnapshot(a), [a]);
  const rb = useMemo(() => rankingFromSnapshot(b), [b]);
  const current = side === "B" ? rb : ra;
  const ready = side === "diff" ? !!ra && !!rb && deltaAvailable : !!current;
  const ids = useMemo(() => {
    if (!ready || !current) return [];
    if (side !== "diff") return current.order.slice(0, limit);
    const union = new Set([...ra!.order.slice(0, limit), ...rb!.order.slice(0, limit)]);
    return [...union].sort((x,y) => Math.max(ra!.dist.probs[y],rb!.dist.probs[y]) - Math.max(ra!.dist.probs[x],rb!.dist.probs[x]) || x-y);
  }, [ready,current,side,ra,rb,limit]);
  const value = (id: number) => stage === "logit"
    ? side === "diff" ? rb!.dist.logits[id] - ra!.dist.logits[id] : current!.dist.logits[id]
    : side === "diff" ? (rb!.dist.probs[id] - ra!.dist.probs[id]) * 100 : current!.dist.probs[id] * 100;
  const signed = stage === "logit" || side === "diff";
  const scale = Math.max(1e-30, ...ids.map(id => Math.abs(value(id))));
  const detailRows = selected == null ? [] : [
    ["Logit", (r: NonNullable<typeof ra>) => fmt(r.dist.logits[selected])],
    ["Max", (r: NonNullable<typeof ra>) => fmt(r.dist.max)],
    ["exp(z−max)", (r: NonNullable<typeof ra>) => fmt(r.dist.expShifted[selected])],
    ["Sum", (r: NonNullable<typeof ra>) => fmt(r.dist.denom)],
    ["Probability", (r: NonNullable<typeof ra>) => `${(r.dist.probs[selected]*100).toPrecision(9)}%`],
    ["Rank", (r: NonNullable<typeof ra>) => String(r.rankById[selected])],
  ] as const;
  return <section className="gc-ranking" data-testid="ranking-panel"><h3>Token ranking</h3>
    <p>{side === "diff" ? "Delta" : "Model"} {stage === "logit" ? "logits" : "probabilities"} · {side === "diff" ? `B − A (${stage === "logit" ? "logit" : "percentage points"})` : `${side} (${stage === "logit" ? "logit" : "%"})`}</p>
    <div role="group" aria-label="Ranking filter">{[5,20,512].map(n => <button key={n} type="button" data-testid={`ranking-limit-${n}`} aria-pressed={limit===n} onClick={() => setLimit(n)}>{n===512?"All":`Top ${n}`}</button>)}</div>
    {!ready ? <p>Full logits unavailable for this frame{side === "diff" ? "; both sides are required" : ""}.</p> : <>
      <div className="gc-ranking-header"><span>Rank · ID{side === "diff" ? " (A/B)" : ""}</span><span>{signed ? "−  |  +" : "0 →"}</span><span>{side === "diff" ? "Δ " : ""}{stage === "logit" ? "Logit" : side === "diff" ? "P (pp)" : "P (%)"}</span></div>
      <div className="gc-ranking-list" role="list" aria-label="Vocabulary candidates">{ids.map(id => {
        const v = value(id);
        const width = Math.abs(v) / scale * (signed ? 50 : 100);
        return <button type="button" role="listitem" className={selected===id?"gc-ranking-row selected":"gc-ranking-row"} aria-pressed={selected===id} key={id} onClick={()=>onSelect(id)} onDoubleClick={()=>onExplain(id, stage)}>
          <span className="gc-ranking-name"><strong>{vocabulary?.[id]?.display || (vocabulary ? "∅" : `ID ${id}`)}</strong><small>#{side === "diff" ? `${ra!.rankById[id]}/${rb!.rankById[id]}` : current!.rankById[id]} · ID {id}</small></span><span className={`gc-ranking-bar ${signed ? "signed" : "probability"}`}><i className={v < 0 ? "negative" : "positive"} style={{left: signed ? v < 0 ? `${50-width}%` : "50%" : "0%", width:`${width}%`}} /></span><span>{v>=0&&signed?"+":""}{stage === "logit" ? v.toFixed(2) : v.toPrecision(4)}</span>
        </button>;
      })}</div>
      {selected != null && <div className="gc-ranking-detail" data-testid="ranking-selection"><strong>Candidate ID {selected}{vocabulary && ` · ${vocabulary[selected]?.display || "∅"}`}</strong><table><thead><tr><th>Parameter</th>{side !== "B" && <th>A</th>}{side !== "A" && <th>B</th>}</tr></thead><tbody>{detailRows.map(([name,get])=><tr key={name}><th>{name}</th>{side !== "B" && <td>{ra ? get(ra) : "—"}</td>}{side !== "A" && <td>{rb ? get(rb) : "—"}</td>}</tr>)}</tbody></table>{side === "diff" && ra && rb && <div><strong>ΔP {fmt((rb.dist.probs[selected]-ra.dist.probs[selected])*100)} p.p.</strong> · Δ logit {fmt(rb.dist.logits[selected]-ra.dist.logits[selected])}</div>}<button onClick={()=>onProjection(selected)}>Projection 3D</button><button onClick={()=>onExplain(selected,"logit")}>Explain logit</button><button onClick={()=>onExplain(selected,"probability")}>Explain probability</button>{vocabulary && <button onClick={()=>onVocabulary(selected)}>Vocabulary entry</button>}</div>}
    </>}
  </section>;
}
