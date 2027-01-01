import { fmt, formatSignedTotal, type OutputData, type OutputSide, type OutputView } from "./output";
import { embedFlatIndex } from "./embedding";
import "./output.css";

export type OutputPanelProps = {
  data: OutputData; id:number; token:string; dim:number|null; view:OutputView;
  row:Float32Array|null; scales:Float32Array|null;
  select:(id:number)=>void; pick:(j:number|null)=>void;
  open:(view:OutputView)=>void; fit:()=>void;
  navigate:(target:"rms"|"embedding"|"logits"|"softmax"|"prediction"|"logit"|"probability"|"vocabulary")=>void;
};
export function OutputChrome({data:d,id,dim,view,open,fit,navigate,row,scales,pick}:OutputPanelProps) {
  const diff = d.side==="diff";
  const j=dim??0;
  const eq=dim==null ? view==="rms" ? "r = 1 / √(Σ h² / 64 + 1e−5)   ·   xⱼ = gⱼ × (r × hⱼ)" :
    "512 rows × 64 dimensions   ·   zᵢ = Σ Wᵢⱼ xⱼ   →   softmax over all 512 logits" :
    view==="rms" ? diff ? "Δx = g × (rᴮ hᴮ − rᴬ hᴬ)" : "x["+j+"] = "+fmt(scales?.[j])+" × ("+fmt(d.r)+" × "+fmt(d.h?.[j])+") = "+fmt(d.x?.[j]) :
    (diff?"Δ product ≈ ":"product = ")+fmt(row?.[j])+" × "+fmt(d.x?.[j])+" = "+fmt(d.terms?.[j])+"   ·   "+(diff?"Δ":"")+"z["+id+"] = "+fmt(d.z);
  return <div className="gc-vocab-chrome gc-embed-chrome gc-output" data-testid="output-chrome">
    <div><strong>Output head · {diff?"Δ B−A":d.side}</strong>
    {([["overview","Overview"],["input","L4"],["rms","Final RMSNorm"],["matrix","Shared W"],["dot","Detail · dot product"]] as const).map(([v,label])=>
      <button key={v} data-testid={"output-"+v} aria-pressed={view===v} onClick={()=>open(v)}>{label}</button>)}</div>
    <div><button onClick={fit}>Fit scene</button><button onClick={fit}>Reset camera</button>
    <button onClick={()=>navigate("logits")}>Logits</button><button onClick={()=>navigate("softmax")}>Softmax</button>
    <button onClick={()=>navigate("prediction")}>Prediction</button>
    <span>ID {id} · {dim==null?"64 terms":<button onClick={()=>pick(null)}>j {dim} ×</button>}</span></div>
    <div className="gc-embed-note">{eq}</div>
    {view==="dot"&&<div className="gc-vocab-legend gc-embed-legend"><span className="pos">+ product</span>
      <span className="neg">− product</span><span className="zero">≈ 0</span> · RMS uses all 64 inputs · Σ in j order</div>}
  </div>;
}

export function OutputInspector({data:d,id,token,dim,view,row,scales,select,pick,navigate,open}:OutputPanelProps) {
  const j=dim??0, diff=d.side==="diff", rms=view==="rms"||view==="input";
  const prefix=diff?"Δ":"";
  const rows:[string,(s:OutputSide)=>number|undefined,boolean?][]=[
    ["Source p",s=>s.position,true],["Rank",s=>s.rank,true],["P %",s=>s.probability],
    ["Logit",s=>s.logit],["Σ FP32",s=>s.dot.reconstructed],["z − Σ",s=>s.logit-s.dot.reconstructed!],
    ["L4 h",s=>s.rms.input],["h²",s=>s.rms.square],["Mean h²",s=>s.rms.meanSquare],["Inv RMS",s=>s.rms.invRms],
    ["x capture",s=>s.x[j]],["x rebuilt",s=>s.norm.reconstructed],["x error",s=>s.norm.precision?.absErr],
    ["Product",s=>s.terms[j]],["Σ before",s=>s.prefixes[j]],["Σ after",s=>s.prefixes[j+1]],
  ];
  const sides=diff?[d.a,d.b]:[d.side==="B"?d.b:d.a];
  const cell=(n?:number)=><td title={String(n??"N/A")}>{fmt(n,diff?4:8)}</td>;
  return <section className="gc-embed-inspector gc-out-inspector" data-testid="output-inspector">
    <h3>{rms?"Final RMSNorm":view==="overview"?"Output head":"Vocabulary projection"}</h3>
    <div className="gc-out-fields"><label>ID <input aria-label="Candidate ID" type="number" min={0} max={511} value={id}
      onChange={e=>{if(e.target.validity.valid && e.target.value)select(e.target.valueAsNumber)}}/></label>
      <strong>{token}</strong><label>j <input aria-label="Dimension j" type="number" min={0} max={63} placeholder="—" value={dim??""}
      onChange={e=>{if(e.target.validity.valid)pick(e.target.value?e.target.valueAsNumber:null)}}/></label></div>
    <p>{rms?"All 64 squares determine one factor r. Each coordinate has its own learned scale g.":"Lookup reads one row. Projection scores every row. Each signed product changes the logit, before softmax."}</p>
    {diff&&<p>Δ = B − A after separate FP32 runs. W and g are shared. ΔP in p.p.</p>}
    <div className="gc-embed-formula">{rms?"x = g × (r × h) · ε = 1e−5":prefix+"z = "+fmt(d.z,8)+" · "+prefix+"P = "+fmt(d.p,6)+(diff?" p.p.":"%")}</div>
    {!d.x&&<p>Capture or weights unavailable · N/A</p>}
    {view!=="dot"&&<button onClick={()=>open("dot")}>Dot product · 64 terms</button>}
    {!rms&&d.sorted&&<div className="gc-extremes">
      {[1,-1].map(sign=><div key={sign}><span>{formatSignedTotal(sign>0?d.positive:d.negative)}</span>
        {(sign>0?d.sorted!:d.sorted!.slice().reverse()).filter(t=>t.v*sign>0).slice(0,3).map(t=>
          <button key={t.j} title={String(t.v)} aria-pressed={dim===t.j} onClick={()=>pick(t.j)}>j{t.j} {fmt(t.v,3)}</button>)}</div>)}
      <small>Signed totals · FP64 analysis · strongest j</small></div>}
    <p>{dim==null?"Example j = 0 · select a sphere":"j = "+j} · W[{id},{j}] · flat {embedFlatIndex(id,j)}</p>
    <div className="gc-embed-formula" title={String(row?.[j])}>W = {fmt(row?.[j],8)} · g = {fmt(scales?.[j],8)}</div>
    <table><thead><tr><th>j {j}</th>{diff?<><th>A</th><th>B</th><th>Δ</th></>:<th>{d.side}</th>}</tr></thead>
    <tbody>{(rms?[...rows.slice(6,13),...rows.slice(0,6),...rows.slice(13)]:[...rows.slice(13),...rows.slice(0,13)]).map(([name,get,category])=>{
      const read=(s:OutputSide|null)=>s?get(s):undefined;
      return <tr key={name}><th>{name}</th>{cell(read(sides[0]))}{diff&&<>{cell(read(d.b))}{category?<td>—</td>:cell(d.value(read(d.a),read(d.b)))}</>}</tr>;
    })}</tbody></table>
    <details><summary>Exact values · j {j}</summary>W {row?.[j]} · g {scales?.[j]} · ε {sides.find(Boolean)?.rms.epsilon}
      {rows.map(([name,get])=><div key={name}>{name} {sides.map(s=>s?get(s):"N/A").join(" / ")}</div>)}</details>
    {rms&&<button disabled={!d.x} onClick={()=>navigate("rms")}>Explain RMSNorm</button>}
    <button disabled={!d.x} onClick={()=>navigate("logit")}>Explain logit</button>
    <button disabled={!d.x} onClick={()=>navigate("probability")}>Explain probability</button>
    <button onClick={()=>navigate("embedding")}>Embedding row {id}</button>
    <button onClick={()=>navigate("vocabulary")}>Vocabulary entry</button>
  </section>;
}
