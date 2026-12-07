/* Three.js r160, offline classic-script viewer. Geometry from evaluator truth. */
(() => {
  'use strict';
  const datasetURL = new URL('../../', document.currentScript.src);
  const DATA = JSON.parse(document.getElementById('scene-data').textContent);
  const ids = Object.keys(DATA);
  const T = window.THREE;
  const COLORS = {A:0x54d5ff,B:0xffbb65,target:0xb6f0c5,blocked:0xf47a86};
  const svgNS = 'http://www.w3.org/2000/svg';
  const el = id => document.getElementById(id);
  const vec = a => new T.Vector3(...a);
  const sum = arr => arr.reduce((a,b)=>a.add(vec(b)),new T.Vector3()).multiplyScalar(1/arr.length);
  const f = (n,k=1)=>Number(n).toLocaleString('en-US',{maximumFractionDigits:k,minimumFractionDigits:k});
  const mainHost=el('main-scene'), orbitHost=el('orbit-scene');
  const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true,alpha:false});
  renderer.setPixelRatio(1);renderer.setClearColor(0x101d2d,1);mainHost.appendChild(renderer.domElement);
  const orbitRenderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
  orbitRenderer.setPixelRatio(1);orbitRenderer.setSize(238,184);orbitRenderer.setClearColor(0x0a1524,1);orbitHost.appendChild(orbitRenderer.domElement);
  let scene,viewCamera,orbitScene,orbitCamera,current,labels=[],center,radius,theta=.85,phi=1.04,extent=1,map;
  let seq=0,drag=null,readyPromise=Promise.resolve();

  function line(points,color,opacity=1,dashed=false,depthTest=true){
    const geo=new T.BufferGeometry().setFromPoints(points);
    const mat=dashed?new T.LineDashedMaterial({color,transparent:true,opacity,dashSize:extent*.012,gapSize:extent*.008,depthTest}):new T.LineBasicMaterial({color,transparent:true,opacity,depthTest});
    const object=new T.Line(geo,mat);if(dashed)object.computeLineDistances();if(!depthTest)object.renderOrder=20;return object;
  }
  function release(s){if(!s)return;s.traverse(o=>{o.geometry?.dispose();if(o.material){(Array.isArray(o.material)?o.material:[o.material]).forEach(m=>m.dispose());}});}
  function satellite(pos,color,scale,tag){
    const g=new T.Group();g.position.copy(pos);
    const body=new T.Mesh(new T.BoxGeometry(scale,scale*.8,scale*.8),new T.MeshPhongMaterial({color,shininess:40}));g.add(body);
    const panelMaterial=new T.MeshPhongMaterial({color:0x255179,emissive:0x071b2b,side:T.DoubleSide});
    for(const sign of [-1,1]){const panel=new T.Mesh(new T.BoxGeometry(scale*1.35,scale*.07,scale*.76),panelMaterial);panel.position.x=sign*scale*1.2;g.add(panel);}
    scene.add(g);labels.push({pos:pos.clone(),text:tag,color:'#'+color.toString(16).padStart(6,'0'),priority:true});
  }
  function earth(s,position,r,withSun){
    const mesh=new T.Mesh(new T.SphereGeometry(r,48,28),new T.MeshPhongMaterial({color:0x22618b,shininess:8,transparent:true,opacity:withSun?.72:.94,depthWrite:!withSun}));
    mesh.position.copy(position);s.add(mesh);
    const wire=new T.Mesh(new T.SphereGeometry(r*1.001,24,12),new T.MeshBasicMaterial({color:0x78b6d4,wireframe:true,transparent:true,opacity:.12}));wire.position.copy(position);s.add(wire);
    if(withSun){const light=new T.DirectionalLight(0xfff0cf,2.2);light.position.copy(vec(current.sunKm).normalize());s.add(light);s.add(new T.AmbientLight(0x56738c,.5));}
  }
  function frustum(cam,name){
    const fx=current.K[0][0],cx=current.K[0][2],fy=current.K[1][1],cy=current.K[1][2];
    const R=cam.rotation;
    const transpose=v=>new T.Vector3(R[0][0]*v.x+R[1][0]*v.y+R[2][0]*v.z,R[0][1]*v.x+R[1][1]*v.y+R[2][1]*v.z,R[0][2]*v.x+R[1][2]*v.y+R[2][2]*v.z);
    const origin=vec(cam.positionKm),dist=[...cam.rangesKm].sort((a,b)=>a-b)[Math.floor(cam.rangesKm.length/2)];
    const corners=[[-.5,-.5],[511.5,-.5],[511.5,511.5],[-.5,511.5]].map(([u,v])=>map(origin.clone().add(transpose(new T.Vector3((u-cx)/fx*dist,(v-cy)/fy*dist,dist)))));
    const originMapped=map(origin);
    corners.forEach(p=>scene.add(line([originMapped,p],COLORS[name],.3)));
    scene.add(line([...corners,corners[0]],COLORS[name],.45));
    const tri=[];for(let k=0;k<4;k++)tri.push(...originMapped.toArray(),...corners[k].toArray(),...corners[(k+1)%4].toArray());
    const geo=new T.BufferGeometry();geo.setAttribute('position',new T.Float32BufferAttribute(tri,3));
    scene.add(new T.Mesh(geo,new T.MeshBasicMaterial({color:COLORS[name],transparent:true,opacity:.024,side:T.DoubleSide,depthWrite:false})));
    return corners;
  }
  function makeMain(){
    release(scene);renderer.renderLists.dispose();scene=new T.Scene();labels=[];
    scene.add(new T.AmbientLight(0xa5c9ef,1.4));const light=new T.DirectionalLight(0xffffff,2);light.position.set(1,2,3);scene.add(light);
    const a=current.camera.A,b=current.camera.B,isGlobal=current.profileIndex===6;
    const origin=isGlobal?new T.Vector3():vec(a.positionKm);
    const R=a.rotation;
    map=p=>{const q=p.clone().sub(origin);return isGlobal?q:new T.Vector3(R[0][0]*q.x+R[0][1]*q.y+R[0][2]*q.z,-(R[1][0]*q.x+R[1][1]*q.y+R[1][2]*q.z),-(R[2][0]*q.x+R[2][1]*q.y+R[2][2]*q.z));};
    const points=[map(vec(a.positionKm)),map(vec(b.positionKm)),...a.targetsKm.map(p=>map(vec(p))),...b.targetsKm.map(p=>map(vec(p)))];
    if(isGlobal)points.push(new T.Vector3(-6378,-6378,-6378),new T.Vector3(6378,6378,6378));
    const box=new T.Box3().setFromPoints(points);center=box.getCenter(new T.Vector3());extent=Math.max(...box.getSize(new T.Vector3()).toArray(),1);
    if(isGlobal){earth(scene,new T.Vector3(),current.earthRadiusKm,true);labels.push({pos:new T.Vector3(0,0,0),text:'地球 · R = 6,378 km',color:'#a8cee8',priority:true});}
    else{
      const grid=new T.GridHelper(extent*1.35,12,0x37536e,0x22394f);grid.position.set(center.x,box.min.y-extent*.13,center.z);grid.material.transparent=true;grid.material.opacity=.4;scene.add(grid);
    }
    const satelliteScale=extent*(isGlobal?.012:.009);
    satellite(points[0],COLORS.A,satelliteScale,`A · ${f(a.time,1)} s`);
    satellite(points[1],COLORS.B,satelliteScale,`B · ${f(b.time,1)} s`);
    if(Math.abs(a.time-b.time)<1e-7){scene.add(line([points[0],points[1]],0xf7e6b4,.8,true));
      const mid=points[0].clone().add(points[1]).multiplyScalar(.5);
      labels.push({pos:mid,text:`基线 ${f(vec(a.positionKm).distanceTo(vec(b.positionKm)),2)} km`,color:'#e3d7b9',priority:true,below:true});
    }
    const sameTime=Math.abs(a.time-b.time)<1e-7;
    for(const [name,cam] of Object.entries(current.camera)){
      const observer=map(vec(cam.positionKm));
      if(!isGlobal)frustum(cam,name);
      // Whole-orbit translation is shown only in the inset, not as clipped local streaks.
      for(let j=0;j<current.N;j++){
        const pos=map(vec(cam.targetsKm[j]));
        if(name==='A'||!sameTime){
          const lit=cam.sunlit[j],col=lit?COLORS.target:0x9c8eba;
          const point=new T.Mesh(new T.SphereGeometry(extent*.0045,12,8),new T.MeshBasicMaterial({color:col,transparent:true,opacity:name==='B'?.65:1}));point.position.copy(pos);scene.add(point);
          if(j<2)labels.push({pos:pos.clone(),text:`${sameTime?'T':name+'时刻 T'}${String(j+1).padStart(2,'0')}`,color:lit?'#b9ecca':'#c2addf'});
          if(j===2&&current.N>2){const rest=cam.targetsKm.slice(2).map(p=>map(vec(p)));const centroid=rest.reduce((a,b)=>a.add(b),new T.Vector3()).multiplyScalar(1/rest.length);
            labels.push({pos:centroid,text:`${sameTime?'':name+'时刻 ' }其余 ${current.N-2} 颗目标`,color:'#b9ecca'});}
        }
        const blocked=!cam.clear[j],rayColor=blocked?COLORS.blocked:COLORS[name];
        const visible=cam.visible[j];
        scene.add(line([observer,pos],rayColor,blocked?.8:visible?.52:.16,blocked||!visible,!blocked));
      }
    }
    if(isGlobal){
      const direction=vec(current.sunKm).normalize();
      const start=direction.clone().multiplyScalar(current.earthRadiusKm*1.3);
      const arrow=new T.ArrowHelper(direction.clone().negate(),start,current.earthRadiusKm*.25,0xffd782,extent*.025,extent*.015);scene.add(arrow);
      labels.push({pos:start,text:'太阳方向（非距离）',color:'#ffdc9c',priority:true});
    }
    const corners=scene.children.filter(o=>o.type==='Line');
    theta=isGlobal?.85:.98;phi=isGlobal?1.05:1.0;
    if(isGlobal){const n=vec(a.positionKm).cross(sum(a.targetsKm)).normalize();if(n.length()>.1){theta=Math.atan2(n.x,n.z);phi=Math.acos(Math.max(-1,Math.min(1,n.y)));}}
    if(current.profileIndex===4){theta=1.12;phi=.92;}
    radius=extent*1.9;viewCamera=new T.PerspectiveCamera(42,mainHost.clientWidth/mainHost.clientHeight,extent*.001,extent*30);
    el('axisnote').textContent=isGlobal?'地心惯性坐标 / km':'A 局部坐标：x 右 / y 上 / z 向后 · km';
    updateCamera();
  }
  function makeOrbit(){
    release(orbitScene);orbitRenderer.renderLists.dispose();orbitScene=new T.Scene();
    earth(orbitScene,new T.Vector3(),current.earthRadiusKm,false);orbitScene.add(new T.AmbientLight(0xc0d6e8,1.5));
    const l=new T.DirectionalLight(0xffffff,2);l.position.set(1,1,1);orbitScene.add(l);
    for(const key of ['A','B','target0'])orbitScene.add(line(current.orbit[key].map(vec),COLORS[key]||COLORS.target,.8));
    for(const cam of ['A','B']){const m=new T.Mesh(new T.SphereGeometry(210,10,6),new T.MeshBasicMaterial({color:COLORS[cam]}));m.position.copy(vec(current.camera[cam].positionKm));orbitScene.add(m);}
    orbitCamera=new T.PerspectiveCamera(42,238/184,100,70000);orbitCamera.position.set(15000,11500,18000);orbitCamera.lookAt(0,0,0);
    orbitRenderer.render(orbitScene,orbitCamera);
  }
  function updateCamera(){
    const h=mainHost.clientHeight,w=mainHost.clientWidth;
    renderer.setSize(w,h,false);viewCamera.aspect=w/h;viewCamera.updateProjectionMatrix();
    viewCamera.position.set(center.x+radius*Math.sin(phi)*Math.sin(theta),center.y+radius*Math.cos(phi),center.z+radius*Math.sin(phi)*Math.cos(theta));
    viewCamera.lookAt(center);renderer.render(scene,viewCamera);drawLabels();
  }
  function drawLabels(){
    const host=el('labels'),w=mainHost.clientWidth,h=mainHost.clientHeight;host.setAttribute('viewBox',`0 0 ${w} ${h}`);host.replaceChildren();
    const boxes=[];
    const ordered=[...labels].sort((a,b)=>(b.priority?1:0)-(a.priority?1:0));
    for(let n=0;n<ordered.length;n++){
      const label=ordered[n],p=label.pos.clone().project(viewCamera);
      if(p.z>1||p.z< -1)continue;
      const px=(p.x+1)*w/2,py=(1-p.y)*h/2;
      if(px<0||px>w||py<0||py>h)continue;
      const width=Math.max(42,label.text.length*(label.priority?8:7)+12),height=23;
      let x=px+12,y=py+(label.below?30:-18);
      if(label.text.startsWith('A ·'))x=px-width-18;
      if(label.text.startsWith('B ·'))y=py+28;
      x=Math.max(10,Math.min(w-width-10,x));y=Math.max(62,Math.min(h-218,y));
      for(let tries=0;tries<22;tries++){
        if(!boxes.some(b=>x<b.x+b.w+4&&x+width>b.x-4&&y<b.y+b.h+4&&y+height>b.y-4))break;
        y+=25;if(y>h-215){y=65;x=Math.max(10,Math.min(w-width-10,x+width+7));}
      }
      boxes.push({x,y,w:width,h:height});
      const lead=document.createElementNS(svgNS,'line');Object.entries({x1:px,y1:py,x2:x+width/2,y2:y+height/2,stroke:label.color,'stroke-width':.65,opacity:.55}).forEach(([k,v])=>lead.setAttribute(k,v));host.appendChild(lead);
      const rect=document.createElementNS(svgNS,'rect');Object.entries({x,y,width,height,rx:4,fill:'#0c1726','fill-opacity':.88,stroke:label.color,'stroke-opacity':.35}).forEach(([k,v])=>rect.setAttribute(k,v));host.appendChild(rect);
      const text=document.createElementNS(svgNS,'text');Object.entries({x:x+6,y:y+16,fill:label.color,'font-size':label.priority?12:11}).forEach(([k,v])=>text.setAttribute(k,v));text.textContent=label.text;host.appendChild(text);
    }
  }
  function drawTimeline(){
    const canvas=el('timeline'),ctx=canvas.getContext('2d');ctx.clearRect(0,0,430,85);ctx.font='10px Microsoft YaHei';
    for(const [k,name] of ['A','B'].entries()){
      const cam=current.camera[name],row=k*38;
      ctx.fillStyle=name==='A'?'#54d5ff':'#ffbb65';ctx.fillText(name,0,row+15);
      const barw=355/cam.counts.length;
      for(let i=0;i<cam.counts.length;i++){const hh=20*cam.counts[i]/current.N;ctx.globalAlpha=.2+cam.counts[i]/current.N*.7;ctx.fillRect(20+i*barw,row+23-hh,Math.max(1,barw-.3),Math.max(1,hh));}
      ctx.globalAlpha=1;ctx.fillStyle='#92aac5';ctx.fillText(`${f(cam.times[0],0)} s`,20,row+35);ctx.fillText(`${f(cam.times.at(-1),0)} s`,342,row+35);
      ctx.strokeStyle='#f2f6ff';const x=20+(cam.frame+.5)*barw;ctx.beginPath();ctx.moveTo(x,row);ctx.lineTo(x,row+24);ctx.stroke();
    }
    el('timeline-note').textContent='白线为当前截图帧；两行分别按各自时间窗绘制。';
  }
  async function drawImages(){
    await Promise.all(['A','B'].map(name=>new Promise((resolve,reject)=>{
      const img=new Image();img.onload=()=>{
        const cv=el('image-'+name),ctx=cv.getContext('2d');ctx.drawImage(img,0,0,512,512);
        const cam=current.camera[name];ctx.lineWidth=3;ctx.font='bold 20px Microsoft YaHei';
        const marked=[];
        for(let j=0;j<current.N;j++)if(cam.visible[j]){
          const [u,v]=cam.uv[j];const near=marked.find(p=>Math.hypot(p.u-u,p.v-v)<6);
          if(near){near.ids.push(j+1);continue;}marked.push({u,v,ids:[j+1]});
        }
        for(const p of marked){ctx.strokeStyle='#7bd6fe';ctx.fillStyle='#bceaff';ctx.beginPath();ctx.arc(p.u,p.v,8,0,Math.PI*2);ctx.stroke();ctx.fillText(p.ids.join('/'),Math.min(470,p.u+11),Math.max(22,p.v-9));}
        el('image-label-'+name).textContent=`${name} · 帧 ${cam.frame} · t=${f(cam.time,1)} s`;
        resolve();};img.onerror=()=>reject(new Error('Image failed: '+img.src));
      img.src=new URL(`data/${current.id}/visualization/frame_${name}.png`,datasetURL).href;
    })));
  }
  function fillText(){
    const a=current.camera.A,b=current.camera.B;
    el('title').textContent=`${String(current.profileIndex+1).padStart(2,'0')} / ${current.title}`;
    el('subtitle').textContent=`${current.id} · 本组 50 对序列中的一例 · ${current.N} 颗目标 · ${current.split} 集`;
    el('timechip').textContent=Math.abs(a.time-b.time)<1e-7?`同步快照 t = ${f(a.time,1)} s`:`错时快照 Δt = ${f(b.time-a.time,1)} s`;
    el('description').textContent=current.profileIndex===7?`${current.stressName}：${current.description}`:current.description;
    const dirs={transverse:'横向',along_los:'沿观测视线',oblique_45:'斜向 45°'};
    const modes={rtn:'RTN 随轨指向',mixed:'A 随轨 / B 惯性',inertial:'惯性固定',centroid:'群质心指向'};
    const visible=name=>current.camera[name].visible.filter(Boolean).length;
    const minrange=Math.min(...a.rangesKm,...b.rangesKm),maxrange=Math.max(...a.rangesKm,...b.rangesKm);
    const cells=[['初始基线 / 方向',`${f(current.initialBaselineKm,1)} km · ${dirs[current.direction]}`],['B 额外滚转',`${f(current.rollB,0)}°`],
      ['目标观测距离',`${f(minrange,1)} – ${f(maxrange,1)} km`],['当前可见且受照 A / B',`${visible('A')} / ${visible('B')}`],
      ['整段共同可见且受照身份',`${current.sharedAny.length} / ${current.N}`],['曝光时间',`${f(current.exposureMs,current.exposureMs<1?2:1)} ms`],
      ['指向策略',modes[current.mode]],['观测条件',current.profileIndex===6?(current.interruption==='earth_shadow'?'地影中断':'地球视线遮挡'):current.stressName]];
    el('metrics').replaceChildren(...cells.map(([label,value])=>{const cell=document.createElement('div');cell.className='metric';const small=document.createElement('small');small.textContent=label;const b=document.createElement('b');b.textContent=value;cell.append(small,b);return cell;}));
    el('footer-id').innerHTML=`数据：data/${current.id}<br>Three.js r${T.REVISION} · 轨道族 ${current.family} · 真实距离，放大标记`;
    drawTimeline();
  }
  async function showScene(id){
    if(!DATA[id])throw new Error('Unknown sequence '+id);
    current=DATA[id];seq++;window.RENDER_READY=false;
    el('selector').value=id;fillText();makeMain();makeOrbit();await drawImages();await document.fonts.ready;
    await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
    renderer.render(scene,viewCamera);drawLabels();orbitRenderer.render(orbitScene,orbitCamera);
    window.RENDER_READY=true;
    window.RENDER_INFO={id,currentFrameA:current.camera.A.frame,currentFrameB:current.camera.B.frame,threeRevision:T.REVISION,
      geometrySource:'evaluation_only truth; km; no random visual positions',screenshotSize:[1600,1000],drawCalls:renderer.info.render.calls,triangles:renderer.info.render.triangles};
    return window.RENDER_INFO;
  }
  for(const id of ids){const opt=document.createElement('option');opt.value=id;opt.textContent=`${id} · ${DATA[id].title}`;el('selector').appendChild(opt);}
  el('selector').onchange=e=>showScene(e.target.value).catch(console.error);
  el('prev').onclick=()=>showScene(ids[(ids.indexOf(current.id)-1+ids.length)%ids.length]);
  el('next').onclick=()=>showScene(ids[(ids.indexOf(current.id)+1)%ids.length]);
  el('reset').onclick=()=>{makeMain();};
  renderer.domElement.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};renderer.domElement.setPointerCapture(e.pointerId);});
  renderer.domElement.addEventListener('pointermove',e=>{if(!drag)return;theta-=(e.clientX-drag.x)*.007;phi=Math.max(.12,Math.min(Math.PI-.12,phi+(e.clientY-drag.y)*.007));drag={x:e.clientX,y:e.clientY};updateCamera();});
  renderer.domElement.addEventListener('pointerup',()=>drag=null);
  renderer.domElement.addEventListener('wheel',e=>{e.preventDefault();radius*=Math.exp(e.deltaY*.001);radius=Math.max(extent*.3,Math.min(extent*8,radius));updateCamera();},{passive:false});
  window.showScene=showScene;window.THREE_SCENES=Object.keys(DATA);window.INIT_READY=showScene(window.INITIAL_SCENE||ids[0]);
})();
