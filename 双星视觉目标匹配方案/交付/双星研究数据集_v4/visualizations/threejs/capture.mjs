// Capture actual Three.js rendering through a dedicated Edge CDP endpoint.
// Uses Node >=22 built-ins only; does not read the user's browser profile.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import crypto from 'node:crypto';

const here=path.dirname(fileURLToPath(import.meta.url));
const root=path.resolve(here,'../..');
const endpoint=process.env.VIS_CDP||'http://127.0.0.1:9237';
const sample=process.argv.includes('--sample');
const manifest=JSON.parse(fs.readFileSync(path.join(here,'capture_manifest.json'),'utf8'));
const sha=buffer=>crypto.createHash('sha256').update(buffer).digest('hex');
const sleep=ms=>new Promise(r=>setTimeout(r,ms));

class CDP{
  constructor(url){this.url=url;this.pending=new Map();this.id=0;this.exceptions=[];}
  async connect(){this.ws=new WebSocket(this.url);await new Promise((resolve,reject)=>{this.ws.onopen=resolve;this.ws.onerror=reject;});
    this.ws.onmessage=ev=>{const m=JSON.parse(ev.data);if(m.method==='Runtime.exceptionThrown')this.exceptions.push(m.params.exceptionDetails);
      const p=this.pending.get(m.id);if(!p)return;clearTimeout(p.timer);this.pending.delete(m.id);m.error?p.reject(new Error(JSON.stringify(m.error))):p.resolve(m.result);};}
  send(method,params={}){const id=++this.id;return new Promise((resolve,reject)=>{const timer=setTimeout(()=>{this.pending.delete(id);reject(new Error('CDP timeout '+method));},60000);timer.unref();this.pending.set(id,{resolve,reject,timer});this.ws.send(JSON.stringify({id,method,params}));});}
  async evaluate(expression){const r=await this.send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});if(r.exceptionDetails)throw new Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);return r.result?.value;}
  close(){this.ws.close();}
}

const version=await (await fetch(endpoint+'/json/version')).json();
const url=pathToFileURL(path.join(here,'index.html')).href;
const target=await (await fetch(endpoint+'/json/new?'+encodeURIComponent(url),{method:'PUT'})).json();
const c=new CDP(target.webSocketDebuggerUrl);await c.connect();
try{
  await c.send('Page.enable');await c.send('Runtime.enable');
  await c.send('Emulation.setDeviceMetricsOverride',{width:1600,height:1000,deviceScaleFactor:1,mobile:false});
  await c.send('Page.bringToFront');
  for(let i=0;i<120;i++){if(await c.evaluate('typeof window.showScene === "function"'))break;if(i===119)throw new Error('Viewer failed to initialize');await sleep(250);}
  await c.evaluate('window.INIT_READY');
  const reps=new Set(Object.values(manifest.groups).map(g=>g.representative));
  const selected=sample?manifest.sequences.filter(s=>reps.has(s.id)):manifest.sequences;
  const records=[];
  for(const [i,entry] of selected.entries()){
    const info=await c.evaluate(`window.showScene(${JSON.stringify(entry.id)})`);
    if(info.id!==entry.id||info.triangles<=0)throw new Error('Invalid render '+entry.id);
    const shot=await c.send('Page.captureScreenshot',{format:'png',fromSurface:true,captureBeyondViewport:false,clip:{x:0,y:0,width:1600,height:1000,scale:1}});
    const bytes=Buffer.from(shot.data,'base64');const out=path.join(root,entry.output);fs.writeFileSync(out,bytes);
    records.push({sequence_id:entry.id,path:entry.output,bytes:bytes.length,sha256:sha(bytes),render:info});
    if((i+1)%20===0||sample)console.log(`captured ${i+1}/${selected.length} ${entry.id}`);
  }
  for(const [name,g] of Object.entries(manifest.groups)){
    const src=path.join(root,'data',g.representative,'visualization/scene.png');
    if(fs.existsSync(src))fs.copyFileSync(src,path.join(root,'groups',name,'overview.png'));
  }
  if(!sample){for(const [name,id] of Object.entries(manifest.supplementary)){
    const group=name==='earth_shadow'?'physical_interruption':'sensor_stress';
    fs.copyFileSync(path.join(root,'data',id,'visualization/scene.png'),path.join(root,'groups',group,`${name}.png`));
  }}
  const log={tool:'Edge CDP Page.captureScreenshot',browser:version.Browser,three:'0.160.0',dimensions:[1600,1000],
    generated_utc:new Date().toISOString(),sequence_count:records.length,browser_exceptions:c.exceptions,records,
    renderer_sha256:sha(fs.readFileSync(path.join(here,'renderer.js'))),vendor_sha256:sha(fs.readFileSync(path.join(here,'vendor/three.min.js')))};
  fs.writeFileSync(path.join(here,sample?'sample_capture.json':'capture_log.json'),JSON.stringify(log,null,2));
  console.log('CAPTURE COMPLETE',records.length,'browser exceptions',c.exceptions.length);
}finally{c.close();await fetch(endpoint+'/json/close/'+target.id);}
