import fs from "node:fs";
import path from "node:path";
const read = p => JSON.parse(fs.readFileSync(p,"utf8"));
const ids = name => name === "q8" ? [] : name.slice(4).split(",").map(Number);
const key = groups => "low:" + groups.toSorted((a,b)=>a-b).join(",");
const round = n => Number(n.toFixed(4));

export async function propose({root,study,state,history,gates,endpoint,proposer}) {
  const {baseline,singles} = read(path.join(study,"screen.json"));
  const ref = read(path.join(root,"results",baseline.record+".json")).quality.passages;
  const previous = history.slice(1).map(row=>{
    const data=read(path.join(root,"results",row.record+".json"));
    const expected=baseline.ppl*Math.exp(ids(row.layout).reduce((sum,i)=>sum+singles[i].log_ppl_delta,0));
    return {layout:row.layout,ppl:round(row.perplexity),speed:round(row.speed),peak:row.peak_bytes,
      predicted_ppl:round(expected),decision:row.status,
      passage_delta:data.quality.passages.map((p,i)=>round((p.nll_sum-ref[i].nll_sum)/p.predictions))};
  });
  const evidence=singles.map(s=>({group:s.group,ppl:round(s.ppl),speed:round(s.speed),
    saved_MiB:round(s.bytes_saved/2**20),delta_per_passage:s.passage_delta_nll}));
  const taken=new Set([...singles,...previous].map(r=>r.layout));
  const eligible=[...singles,...previous].filter(r=>r.ppl<=gates.ppl_ceiling && r.speed>=gates.speed_floor);
  const options=new Set();
  for(const row of eligible) {
    const current=ids(row.layout);
    for(let i=0;i<8;i++) {
      if(current.includes(i)) continue;
      for(const drop of [null,...current]) {
        const groups=[...current.filter(x=>x!==drop),i];
        const name=key(groups);
        if(groups.length>=2 && groups.length<8 && !taken.has(name)) options.add(name);
      }
    }
  }
  if(!options.size) throw Error("No adjacent untested candidate");
  // Offer all valid neighbors. The model chooses the experiment.
  const candidates=[...options].sort();
  const context={gates,q8_ppl:round(baseline.ppl),q8_bytes:baseline.peak,prior:evidence,
    own_trials:previous,choices:candidates};
  const msg="Pick ONE next low-bit layout for Qwen on M4. Start from uniform 8-bit. The named components"+
    " in each layout become 4-bit: 0..6 are four-block groups, 7 is the tied embedding. Minimize peak memory subject to both gates."+
    " You may add one component or exchange one from any eligible measured layout. Consider additive changes in log PPL, memory savings,"+
    " passage-specific damage and measured interactions. Choose a promising or informative arrangement; use the remaining budget wisely."+
    " Give the chosen layout, a numeric predicted perplexity and one short hypothesis. Trial "+(previous.length+1)+" of 5. "+JSON.stringify(context);
  for(let attempt=0;attempt<3;attempt++) {
    const response=await fetch(endpoint+"/api/chat",{method:"POST",headers:{"content-type":"application/json"},
      body:JSON.stringify({model:proposer,messages:[{role:"user",content:msg}],think:false,stream:false,
        keep_alive:0,options:{seed:17+attempt,temperature:0,num_ctx:8192,num_predict:350},
        format:{type:"object",properties:{layout:{type:"string",enum:candidates},predicted_ppl:{type:"number"},
          hypothesis:{type:"string"}},required:["layout","predicted_ppl","hypothesis"]}})});
    if(!response.ok) throw Error("Local model request failed "+response.status);
    const data=await response.json();
    let choice;
    try {choice=JSON.parse(data.message.content);} catch {continue;}
    if(!options.has(choice.layout)||!Number.isFinite(choice.predicted_ppl)||!choice.hypothesis) continue;
    const trace={context,choice,model:proposer};
    fs.writeFileSync(path.join(state,`proposal-${previous.length+1}.json`),JSON.stringify(trace,null,2));
    for(let i=0;i<120;i++) {
      const ps=await fetch(endpoint+"/api/ps").then(res=>res.json());
      if(!ps.models.length) return choice;
      await new Promise(resolve=>setTimeout(resolve,500));
    }
    throw Error("Proposal model still in memory");
  }
  throw Error("No valid proposal");
}
