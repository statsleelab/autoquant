import fs from "node:fs";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {execFileSync} from "node:child_process";
import {createHash,randomUUID} from "node:crypto";
import {createAgentSession,DefaultResourceLoader,SessionManager} from "@earendil-works/pi-coding-agent";

const runtime=path.dirname(fileURLToPath(import.meta.url));
const root=path.join(path.dirname(runtime),"studies","closed-world-01");
const read=p=>JSON.parse(fs.readFileSync(p,"utf8"));
function save(p,data){fs.writeFileSync(p+".tmp",JSON.stringify(data,null,2)+"\n");fs.renameSync(p+".tmp",p);}
const pub=read(path.join(root,"public.json"));
const sealed=read(path.join(root,"sealed.json"));
if(sealed.count!==90)throw Error("Incomplete measurement table");
const floor=read(path.join(root,"oracle","bf16.json")).speed*.9;
const endpoint="http://127.0.0.1:11583";
const model="qwen3.5:9b";
const orderCheck=process.argv.includes("--order-check");
const runs=path.join(root,orderCheck?"order-check":"search");
function presentation(code,rep){
  return createHash("sha256").update("layout-order-control-v1:"+rep+":"+code).digest("hex");
}
fs.mkdirSync(runs,{recursive:true});
const tags=await fetch(endpoint+"/api/tags").then(r=>r.json());
const modelInfo=tags.models.find(x=>x.name===model);
if(!modelInfo)throw Error("Proposal model unavailable");
if(fs.existsSync(path.join(runs,"model.json"))&&read(path.join(runs,"model.json")).digest!==modelInfo.digest)throw Error("Model changed");
save(path.join(runs,"model.json"),{name:model,digest:modelInfo.digest,temperature:.25,pi_autoresearch:"2.2.0"});
// Only the evaluator can use the oracle. The stateless proposal endpoint receives
// an explicit JSON payload and has no file, shell, tool or cross-session access.
function reveal(code){
  if(!pub.codes.includes(code))throw Error("Invalid query");
  const d=read(path.join(root,"oracle",code+".json"));
  return {code,nll:d.nll,speed:d.speed,feasible:d.speed>=floor};
}
function namesAllowed(history){return pub.codes.filter(c=>!history.some(r=>r.code===c));}
async function propose(arm,rep,history,count,traceDir){
  const allowed=namesAllowed(history);
  if(orderCheck) allowed.sort((a,b)=>presentation(a,rep).localeCompare(presentation(b,rep)));
  let selected=[],reasons=[],requests=[];
  for(let attempt=0;attempt<12&&selected.length<count;attempt++){
    const options=allowed.filter(c=>!selected.includes(c));
    const need=count-selected.length;
    const publicInfo={single_group_prior:pub.prior.map(x=>+x.toFixed(6)),observed:history.map(
      ({code,nll,feasible})=>({code,nll:+nll.toFixed(8),feasible})),available:options,already_locked:[...selected]};
    const msg="Minimize feasible mean token NLL (lower is better) for a Qwen model on an M4. "+
      "A six-digit code is the precision of six ordered four-block groups. Two groups each are 4, 6, 8 bit. All candidates have identical packed size; last four blocks and shared embedding stay 8 bit. "+
      "The prior is independent: NLL increase when that group alone drops from 8 to 4 bits in an earlier experiment. Large positive values indicate sensitive groups. All observations listed belong to your current run. "+
      (arm==="batch"?"Commit to the remaining layouts together now; no further feedback is available before the list is locked. ":
      "Select the next layout adaptively. You can react to the results after every choice. ")+
      "You have ten queries total including the two shared starts. Choose "+need+" DISTINCT unobserved feasible candidate codes, in order, from available. Brief reason, at most one sentence. "+JSON.stringify(publicInfo);
    const response=await fetch(endpoint+"/api/chat",{method:"POST",headers:{"content-type":"application/json"},
      body:JSON.stringify({model,messages:[{role:"user",content:msg}],think:false,stream:false,keep_alive:"30m",
        options:{temperature:.25,seed:pub.seed+1009*rep+17*history.length+attempt,num_ctx:4096,num_predict:need>1?280:160},
        format:{type:"object",properties:{codes:{type:"array",minItems:need,maxItems:need,items:{type:"string",enum:options}},
                 reason:{type:"string"}},required:["codes","reason"]}})});
    if(!response.ok)throw Error("Local inference failed "+response.status);
    const reply=await response.json();
    requests.push({publicInfo,need,text:reply.message.content,eval_count:reply.eval_count,total_duration:reply.total_duration});
    let result;
    try{result=JSON.parse(reply.message.content);}catch{continue;}
    for(const c of result.codes||[]){
      if(selected.length<count&&options.includes(c)&&!selected.includes(c)){selected.push(c);reasons.push(String(result.reason||""));}
    }
  }
  if(selected.length!==count)throw Error("No complete valid blind proposal");
  const proposal={selected,reasons,requests,observations_at_lock:history.length};
  save(path.join(traceDir,"proposal-"+history.length+".json"),proposal);
  return proposal;
}
async function play(arm,rep){
  const key=arm+"-"+String(rep).padStart(2,"0");
  const target=path.join(runs,key+".json");
  if(fs.existsSync(target))return;
  const traceDir=path.join(runs,key+"-plans");fs.mkdirSync(traceDir,{recursive:true});
  const work=fs.mkdtempSync(path.join(runs,"session-"+key+"-"));
  const state=path.join(work,".auto");const agentDir=path.join(state,"pi");fs.mkdirSync(agentDir,{recursive:true});
  save(path.join(work,"layout.json"),{code:"initial"});
  fs.writeFileSync(path.join(state,"measure.sh"),'#!/bin/sh\ncat .auto/queried-metric\n',{mode:0o755});
  fs.writeFileSync(path.join(state,"checks.sh"),'#!/bin/sh\ntest -f .auto/feasible\n',{mode:0o755});
  save(path.join(state,"config.json"),{maxIterations:10});
  const git=(...args)=>execFileSync("git",args,{cwd:work,stdio:"ignore"});
  git("init","-b","codex/blind");git("config","user.name","AutoQuant");git("config","user.email","autoquant@localhost");
  git("add","layout.json");git("commit","-m","Blind session start");
  const loader=new DefaultResourceLoader({cwd:work,agentDir,noExtensions:true,noSkills:true,noThemes:true,noContextFiles:true,noPromptTemplates:true,
    additionalExtensionPaths:[path.join(runtime,"node_modules/pi-autoresearch/extensions/pi-autoresearch/index.ts")]});
  await loader.reload();
  const {session}=await createAgentSession({cwd:work,agentDir,resourceLoader:loader,
    sessionManager:SessionManager.create(work,path.join(state,"sessions")),tools:["experiment_init","experiment_run"]});
  await session.bindExtensions({});
  async function pi(name,args){const id=randomUUID();return session.getToolDefinition(name).execute(id,args,undefined,undefined,session.extensionRunner.createToolContext(id,undefined));}
  const history=[]; const start=Date.now();
  async function query(code,hypothesis){
    if(history.length>=10||!namesAllowed(history).includes(code))throw Error("Budget/repetition violation");
    const obs=reveal(code);
    save(path.join(work,"layout.json"),{code});
    fs.writeFileSync(path.join(state,"queried-metric"),"METRIC nll="+obs.nll+"\n");
    const flag=path.join(state,"feasible");
    if(obs.feasible)fs.writeFileSync(flag,"1");else if(fs.existsSync(flag))fs.unlinkSync(flag);
    const res=await pi("experiment_run",{description:code,hypothesis,timeout_seconds:20});
    const entries=fs.readFileSync(path.join(state,"log.jsonl"),"utf8").trim().split("\n").map(JSON.parse);
    const last=entries.at(-1);
    if(last.description!==code||!["keep","discard","checks_failed"].includes(last.status))throw Error("Missing Pi query: "+JSON.stringify(res.content).slice(-400));
    history.push({...obs,decision:last.status});
  }
  try{
    await pi("experiment_init",{name:"Blind quantization search",metric_name:"nll",direction:"lower",metric_unit:"nats"});
    for(const c of pub.starts[rep])await query(c,"Shared start");
    while(history.length<10){
      const planPath=path.join(traceDir,"proposal-"+history.length+".json");
      const plan=fs.existsSync(planPath)?read(planPath):await propose(arm,rep,history,arm==="batch"?8:1,traceDir);
      for(let i=0;i<plan.selected.length;i++)await query(plan.selected[i],plan.reasons[i]);
    }
    save(target,{arm,rep,history,seconds:(Date.now()-start)/1000,pi_session:path.basename(work)});
    console.log("completed",arm,rep+1);
  }finally{session.dispose();}
}
if(orderCheck)save(path.join(runs,"protocol.json"),{
  status:"Post-hoc sensitivity analysis prompted by presentation-position concentration in the primary study. Do not pool.",
  repetitions:8, paired_with_primary_starts:"first eight", budget:10,modified:"only candidate presentation and enum order",
  order:"SHA256(layout-order-control-v1:<rep>:<code>), sorted ascending; fixed for both arms across a paired repetition",
  outcomes:"first-list-position frequency, median selection position, group-zero 4-bit frequency, rank and NLL regret versus primary first eight and same random/heuristic controls",
  holdout:"no retuning or separate confirmatory claim"});
for(let rep=0;rep<(orderCheck?8:pub.repetitions);rep++){
  for(const arm of (rep%2?["sequential","batch"]:["batch","sequential"]))await play(arm,rep);
}
