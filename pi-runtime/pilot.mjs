import fs from "node:fs";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {execFileSync} from "node:child_process";
import {randomUUID} from "node:crypto";
import {createAgentSession, DefaultResourceLoader, SessionManager} from "@earendil-works/pi-coding-agent";

const guided = process.argv.includes("--sensitivity");
const runtime = path.dirname(fileURLToPath(import.meta.url));
const root = path.dirname(runtime);
const studyName = process.env.AUTOQUANT_STUDY || "sensitivity-01";
if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]*$/.test(studyName)) throw Error("Invalid study name");
const study = path.join(root,"studies",studyName);
if (guided && ["agent.json","frozen.json"].some(f=>fs.existsSync(path.join(study,f)))) {
  throw Error("Study already has a completed agent arm. Choose a new AUTOQUANT_STUDY to repeat.");
}
const work = guided ? path.join(study,"pi-"+randomUUID().slice(0,8)) : path.join(root, "studies", "pilot-" + randomUUID().slice(0,8));
const state = path.join(work, ".auto");
const agentDir = path.join(state, "pi");
const endpoint = "http://127.0.0.1:11583";
const proposer = "qwen3.5:9b";
const read = p => JSON.parse(fs.readFileSync(p, "utf8"));
const save = (p, obj) => fs.writeFileSync(p, JSON.stringify(obj, null, 2) + "\n");
const git = (...args) => execFileSync("git", args, {cwd:work, encoding:"utf8"}).trim();
const quote = s => "'" + s.replaceAll("'", "'\\''") + "'";
const compact = r => ({layout:r.quantization, perplexity:r.quality.perplexity,
  speed:r.generation.median_decode_tokens_s, peak_bytes:r.peak_mlx_bytes, record:r.experiment_id});
const original = read(path.join(root, "results/20261203T032832Z-79fa022d.json"));
const gates = {ppl_ceiling: original.quality.perplexity * 1.05,
  speed_floor: original.generation.median_decode_tokens_s * 0.90};
const protocol = {...gates, reference:original.experiment_id, quality_ratio:1.05, speed_ratio:0.9,
  candidate_budget:5, proposer, group_size:64, mode:"affine",
  device_objective:"lowest peak MLX bytes among eligible candidates",
  tiebreak:"lower development perplexity", final_repeats:2};
const prior = fs.readdirSync(path.join(root, "results")).filter(f=>f.endsWith(".json"))
  .map(f=>read(path.join(root,"results",f))).filter(r=>r.label==="phase2-3" && r.status==="success").map(compact);
if (new Set(prior.map(r=>r.layout)).size !== 4) throw Error("Four reference layouts required");
fs.mkdirSync(agentDir,{recursive:true});
save(path.join(state,"protocol.json"),protocol);
save(path.join(state,"config.json"),{maxIterations:6});
save(path.join(work,"layout.json"),{layout:"q8"});
for (const [name, arg] of [["measure",""],["checks"," check"]]) {
  fs.writeFileSync(path.join(state,name+".sh"), "#!/bin/sh\nexec " +
    quote(path.join(root,".venv/bin/python"))+" "+quote(path.join(root,"search_metric.py"))+arg+"\n",{mode:0o755});
}
git("init","-b","codex/pilot");
git("config","user.name","AutoQuant");
git("config","user.email","autoquant@localhost");
git("add","layout.json");
git("commit","-m","Initialize isolated layer search");
process.chdir(work);
console.log("STUDY", work);
const loader = new DefaultResourceLoader({cwd:work,agentDir,noExtensions:true,noSkills:true,
  noPromptTemplates:true,noThemes:true,noContextFiles:true,
  additionalExtensionPaths:[path.join(runtime,"node_modules/pi-autoresearch/extensions/pi-autoresearch/index.ts")]});
await loader.reload();
const {session} = await createAgentSession({cwd:work,agentDir,resourceLoader:loader,
  sessionManager:SessionManager.create(work,path.join(state,"sessions")),tools:["experiment_init","experiment_run"]});
await session.bindExtensions({});
async function tool(name,params) {
  const def=session.getToolDefinition(name);
  if (!def) throw Error("Cannot load Pi tool "+name+" "+JSON.stringify(loader.getExtensions().errors));
  const id=randomUUID();
  return await def.execute(id,params,undefined,undefined,session.extensionRunner.createToolContext(id,undefined));
}
const layoutPath=path.join(work,"layout.json");
const history=[];
async function trial(layout, hypothesis) {
  save(layoutPath,{layout});
  const result=await tool("experiment_run",{description:layout,hypothesis,timeout_seconds:300});
  const logs=fs.readFileSync(path.join(state,"log.jsonl"),"utf8").trim().split("\n").map(JSON.parse);
  const last=logs.at(-1);
  if (!last.status || last.description!==layout) throw Error("Pi did not log this run: "+JSON.stringify(result.content).slice(-1200));
  const metrics=read(path.join(state,"latest.json"));
  if (metrics.layout!==layout || !["keep","discard","checks_failed"].includes(last.status)) throw Error("Incomplete trial "+last.status);
  history.push({...metrics,status:last.status,hypothesis});
  save(path.join(state,"history.json"),history);
  console.log(layout,last.status,metrics.perplexity,metrics.speed,metrics.peak_bytes);
}
const modelInfo=await fetch(endpoint+"/api/tags").then(r=>r.json());
const identity=modelInfo.models.find(m=>m.name===proposer);
if (!identity) throw Error("Local proposer unavailable");
save(path.join(state,"proposer.json"),{model:identity.name,digest:identity.digest,seed:17,temperature:0});
async function propose() {
  const seen=new Set([...prior,...history].map(x=>x.layout));
  let correction="";
  for(let attempt=0;attempt<3;attempt++) {
    const context={gates,prior,history,retained:read(layoutPath).layout};
    const msg="Design one new mixed-precision experiment for a 28-block Qwen model. "+
      "Choose any nonempty proper subset of distinct indices 0..27 to keep at 8 bits. Other blocks and tied embeddings use 4 bits. "+
      "Your one change per trial is the block assignment. Minimize peak memory subject to both gates. "+
      "Use observed results and explore likely sensitive early or late blocks. No repeated layout. "+
      "Return indices and a short English hypothesis, without tools. "+JSON.stringify(context)+correction;
    const resp=await fetch(endpoint+"/api/chat",{method:"POST",headers:{"content-type":"application/json"},
      body:JSON.stringify({model:proposer,messages:[{role:"user",content:msg}],stream:false,think:false,keep_alive:0,
        options:{temperature:0,seed:17,num_ctx:4096,num_predict:320},
        format:{type:"object",required:["indices","hypothesis"],properties:{
          indices:{type:"array",minItems:1,maxItems:27,items:{type:"integer",minimum:0,maximum:27}},
          hypothesis:{type:"string"}}}})});
    if(!resp.ok) throw Error("Local proposer: "+(await resp.text()).slice(0,500));
    const reply=await resp.json();
    let p;
    try { p=JSON.parse(reply.message.content); } catch { correction=" Return complete compact JSON."; continue; }
    const ids=p.indices;
    if (!Array.isArray(ids) || !ids.length || ids.length>=28 || new Set(ids).size!==ids.length ||
        !ids.every(i=>Number.isInteger(i)&&i>=0&&i<28) || typeof p.hypothesis!=="string") {
      correction=" Previous response had invalid indices. Provide distinct integers."; continue;
    }
    const layout="mixed:"+ids.sort((a,b)=>a-b).join(",");
    if(seen.has(layout)) {correction=" Your previous choice "+layout+" was already measured. Choose a different block set.";continue;}
    for(let n=0;n<120;n++) {
      const running=await fetch(endpoint+"/api/ps").then(r=>r.json());
      if(!running.models.length) return {layout,hypothesis:p.hypothesis};
      await new Promise(r=>setTimeout(r,500));
    }
    throw Error("Proposer remained resident before benchmark");
  }
  throw Error("Proposer did not return a new valid layout");
}
try {
  await tool("experiment_init",{name:"M4 constrained layer search",metric_name:"peak_bytes",metric_unit:"B",direction:"lower",
    strategy:"pareto",objectives:[{name:"peak_bytes",unit:"B",direction:"lower"},{name:"perplexity",unit:"",direction:"lower"}]});
  await trial("q8","Measure the uniform 8-bit reference within Pi.");
  const guide = guided ? await import("./sensitivity_proposal.mjs") : null;
  for(let i=0;i<protocol.candidate_budget;i++) {
    const next=guided ? await guide.propose({root,study,state,history,gates,endpoint,proposer}) : await propose();
    console.log("PROPOSAL",i+1,next.layout);
    await trial(next.layout,next.hypothesis);
  }
  if (guided) {
    save(path.join(study,"agent.json"), {history:history.slice(1),pi_repository:path.basename(work)});
  } else {
  const eligible=history.slice(1).filter(x=>x.perplexity<=gates.ppl_ceiling && x.speed>=gates.speed_floor);
  const chosen=eligible.length?eligible.sort((a,b)=>a.peak_bytes-b.peak_bytes || a.perplexity-b.perplexity)[0]:
    history.slice(1).sort((a,b)=>a.perplexity-b.perplexity)[0];
  const k=chosen.layout.split(":")[1].split(",").length;
  const control="mixed:"+Array.from({length:k},(_,j)=>Math.floor((j+.5)*28/k)).join(",");
  save(path.join(state,"frozen.json"),{candidate:chosen.layout,control,eligible_on_dev:!!eligible.length,
    selection:eligible.length?"minimum eligible peak bytes":"exploratory lowest perplexity; no eligible mixed layout",
    records:history.map(x=>x.record)});
  }
} finally {session.dispose();}
