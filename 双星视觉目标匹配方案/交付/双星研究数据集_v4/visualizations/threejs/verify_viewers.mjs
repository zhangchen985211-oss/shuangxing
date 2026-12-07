// Verify offline group and per-sequence entry points in the dedicated CDP browser.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const here=path.dirname(fileURLToPath(import.meta.url));
const root=path.resolve(here,'../..');
const endpoint=process.env.VIS_CDP||'http://127.0.0.1:9237';
const manifest=JSON.parse(fs.readFileSync(path.join(here,'capture_manifest.json'),'utf8'));
const pages=Object.keys(manifest.groups).map(g=>`groups/${g}/viewer.html`);
pages.push('data/S0369/visualization/viewer.html','data/S0300/visualization/viewer.html');
const records=[];
for(const page of pages){
  const target=await(await fetch(endpoint+'/json/new?about:blank',{method:'PUT'})).json();
  const ws=new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});
  const pending=new Map(),exceptions=[],failures=[],network=[];let serial=0;
  ws.onmessage=e=>{const m=JSON.parse(e.data);
    if(m.method==='Runtime.exceptionThrown')exceptions.push(m.params.exceptionDetails);
    if(m.method==='Network.loadingFailed')failures.push(m.params);
    if(m.method==='Network.requestWillBeSent')network.push(m.params.request.url);
    const p=pending.get(m.id);if(p){clearTimeout(p.timer);pending.delete(m.id);m.error?p.reject(new Error(JSON.stringify(m.error))):p.resolve(m.result);}};
  const send=(method,params={})=>new Promise((resolve,reject)=>{const id=++serial;const timer=setTimeout(()=>reject(new Error(method+' timeout')),30000);pending.set(id,{resolve,reject,timer});ws.send(JSON.stringify({id,method,params}));});
  const evaluate=async expression=>{const r=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value;};
  try{
    await send('Page.enable');await send('Runtime.enable');await send('Network.enable');
    await send('Emulation.setDeviceMetricsOverride',{width:1600,height:1000,deviceScaleFactor:1,mobile:false});
    await send('Page.navigate',{url:pathToFileURL(path.join(root,page)).href});
    let ready=false;
    for(let i=0;i<100;i++){if(await evaluate('typeof window.showScene === "function"')){ready=true;break;}await new Promise(r=>setTimeout(r,100));}
    if(!ready)throw Error('Viewer did not initialize: '+page);
    await evaluate('window.INIT_READY');
    const info=await evaluate('({render:window.RENDER_INFO,options:document.getElementById("selector").options.length,canvases:[...document.querySelectorAll("canvas")].map(c=>[c.width,c.height]),width:document.documentElement.scrollWidth,height:document.documentElement.scrollHeight})');
    const expected=page.startsWith('groups/')?50:1;
    if(info.options!==expected||info.render.triangles<=0||exceptions.length||failures.length||network.some(u=>/^https?:/.test(u)))throw Error('Offline verification failed: '+JSON.stringify({page,info,exceptions,failures,network}));
    records.push({page,expected_sequences:expected,...info,exceptions,failures,external_requests:0});
    console.log('verified',page);
  }finally{ws.close();await fetch(endpoint+'/json/close/'+target.id);}
}
fs.writeFileSync(path.join(root,'reports/threejs_browser_validation.json'),JSON.stringify({generated_utc:new Date().toISOString(),passed:true,records},null,2));
