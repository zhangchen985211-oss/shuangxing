"""Export evaluator truth to illustrative Three.js scenes, outside algorithm_input."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import design as d

NAMES=['近基线对照','大基线与滚转','指向变化与部分共同可见','两侧非空但无共同身份',
       '错时观测同一目标','轨迹投影交叉','地球遮挡与地影中断','传感器压力实验']
DESCRIPTIONS=[
    'A、B 在相近轨道上观察同一目标群。即使图像相似，也不能把像素位置直接当成身份。',
    '较大横向基线改变观察方向和目标深度关系；滚转还会改变像面排列。',
    '两台相机的指向策略或视场扫描不同。部分目标可能只进入其中一台相机。',
    'A、B 都有可见目标，但整段序列没有共同身份。正确方法不应强制凑成一一对应。',
    '两台相机在不重叠时间窗观测。画面显示各自实际时刻的位置，不将跨时刻距离称为基线。',
    '两个目标在 A 的像面上接近并重叠，随后分离。目标在三维空间中保持不同距离。',
    '目标可能被地球挡住，或进入地影后失去照明。几何恢复与可检测信号恢复并不等价。',
    '轨道几何保持物理传播，另改变曝光、姿态抖动、采样或传感器缺陷，评估成像困难。']
STRESS={'none':'无额外压力','low_photon':'低光子','saturation':'长曝光 / 饱和',
        'jitter':'姿态抖动','missing_frames':'缺帧','sensor_artifacts':'热像元 / 瞬态伪点'}


def convert(x):
    if isinstance(x,np.ndarray):return np.round(x,7).tolist() if x.dtype.kind=='f' else x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))


def choose_frame(e,a,b):
    pi=e['profile_index'];i=len(a['time_s'])//2;j=len(b['time_s'])//2
    if pi==2:
        va=a['visible_geometry'];vb=b['visible_geometry']
        same=(va&vb).sum(axis=1);union=(va|vb).sum(axis=1)
        valid=(va.sum(axis=1)>0)&(vb.sum(axis=1)>0)
        if valid.any():i=j=int(np.argmin(np.where(valid,np.abs(same/np.maximum(union,1)-.4),np.inf)))
    if pi==6:
        key='earth_clear' if e['family_id']%2==0 else 'sunlit'
        for target in range(a[key].shape[1]):
            ix=np.flatnonzero(a[key][:,target])
            if len(ix)>1:
                hidden=np.flatnonzero(~a[key][ix[0]:ix[-1]+1,target])+ix[0]
                if len(hidden):i=j=int(hidden[len(hidden)//2]);break
    return i,j


def html(scenes,asset_prefix,selected):
    css=(d.ROOT/'visualizations/threejs/style.css').read_text(encoding='utf-8')
    data=json.dumps(scenes,ensure_ascii=False,separators=(',',':'),default=convert).replace('</','<\\/')
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>双星轨迹关联 · 三维场景</title><style>{css}</style></head>
<body><main class="frame" id="capture">
<header><div><div class="eyebrow">TWIN-SATELLITE TRACK ASSOCIATION / RESEARCH DATASET V4</div><h1 id="title"></h1><p id="subtitle"></p></div><div class="header-badge">THREE.JS<br><span>真值几何示意</span></div></header>
<nav><label>序列 <select id="selector"></select></label><button id="prev">上一例</button><button id="next">下一例</button><button id="reset">重置视角</button><span>拖动旋转 · 滚轮缩放</span><b id="timechip"></b></nav>
<section class="workspace"><article class="scene-panel"><div id="main-scene"></div><svg id="labels"></svg><div class="scene-caption">三维观测几何 <span id="axisnote"></span></div><div id="orbit-inset"><div class="inset-title">地心轨道概览</div><div id="orbit-scene"></div></div><div class="scene-legend"><span class="dot a"></span>A 观测星 <span class="dot b"></span>B 观测星 <span class="dot target"></span>目标 <span class="dot blocked"></span>遮挡视线<br><small>位置和线段按比例；卫星标记放大。线框表示理想相机视场。</small></div></article>
<aside><section class="note-card"><div class="section-label">本组要研究什么</div><p id="description"></p></section><section class="image-card"><div class="section-label">对应图像 · 固定拉伸 + 真值标记</div><div class="image-pair"><div><div id="image-label-A"></div><canvas id="image-A" width="512" height="512"></canvas></div><div><div id="image-label-B"></div><canvas id="image-B" width="512" height="512"></canvas></div></div><small>编号来自评测真值，光点重叠时可能共用标记。</small></section><section class="metrics-card"><div class="section-label">这一例的实际条件</div><div id="metrics"></div></section><section class="timeline-card"><div class="section-label">各自时间窗内的可见且受照目标数</div><canvas id="timeline" width="430" height="85"></canvas><div id="timeline-note"></div></section></aside></section>
<footer><div><b>用途边界</b> 图中位姿、身份和视线均来自评测真值，不是算法已知信息。<br>二体轨道 + 理想投影；光度及设备参数为假设实验。</div><div id="footer-id"></div></footer></main>
<script id="scene-data" type="application/json">{data}</script><script>window.INITIAL_SCENE={json.dumps(selected)};</script><script src="{asset_prefix}vendor/three.min.js"></script><script src="{asset_prefix}renderer.js"></script></body></html>'''


def main():
    root=d.ROOT;manifest=json.loads((root/'configs/manifest.json').read_text(encoding='utf-8'))['sequences']
    scenes={};capture=[]
    for k,e in enumerate(manifest):
        folder=root/'data'/e['sequence_id'];config=json.loads((folder/'evaluation_only/configuration.json').read_text(encoding='utf-8'))
        z={cam:np.load(folder/'evaluation_only'/f'{cam}_truth.npz',allow_pickle=False) for cam in ['A','B']}
        ia,ib=choose_frame(e,z['A'],z['B']);idx={'A':ia,'B':ib}
        scene=dict(id=e['sequence_id'],family=e['family_id'],profile=e['profile'],profileIndex=e['profile_index'],
            title=NAMES[e['profile_index']],description=DESCRIPTIONS[e['profile_index']],split=e['split'],
            initialBaselineKm=config['scene']['baseline_km'],direction=config['scene']['direction'],
            mode=config['observation']['mode'],rollB=config['observation']['roll_B'],stress=config['observation']['sensor_stress'],
            stressName=STRESS[config['observation']['sensor_stress']],exposureMs=config['camera']['exposure_s']*1000,
            N=e['metrics']['target_count'],K=d.c.intrinsic(config['camera']).tolist(),
            sunKm=(np.array(config['scene']['sun'])/1000).tolist(),earthRadiusKm=d.c.RE/1000,
            interruption=config['observation'].get('interruption_type'),sharedAny=e['metrics']['shared_ids_anytime'],
            camera={},orbit={},sourceTruthSha={})
        out=folder/'visualization';out.mkdir(exist_ok=True)
        record=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
        for cam in ['A','B']:
            t=z[cam];i=idx[cam];ix=np.unique(np.linspace(0,len(t['time_s'])-1,13).astype(int))
            scene['camera'][cam]=dict(frame=i,time=float(t['time_s'][i]),
                positionKm=t['observer_position_m'][i]/1000,rotation=t['R_eci_to_camera'][i],
                targetsKm=t['target_position_m'][i]/1000,uv=t['uv_px'][i],visible=t['visible_geometry'][i],
                clear=t['earth_clear'][i],sunlit=t['sunlit'][i],fov=t['center_in_fov'][i],
                rangesKm=t['range_m'][i]/1000,signal=t['expected_e_on_sensor'][i],
                trailKm=t['observer_position_m'][ix]/1000,targetTrailsKm=t['target_position_m'][ix]/1000,
                times=t['time_s'],counts=t['visible_geometry'].sum(axis=1))
            scene['sourceTruthSha'][cam]=record['files'][f'evaluation_only/{cam}_truth.npz']['sha256']
            with np.load(folder/'algorithm_input'/f'{cam}.npz',allow_pickle=False) as raw:
                pixels=raw['images'][i]
                view=np.clip((pixels.astype(float)-100)*.5,0,255).astype(np.uint8)
                Image.fromarray(view).save(out/f'frame_{cam}.png')
            el=np.array(config['scene']['cameras'][cam]);period=2*np.pi*np.sqrt(el[0]**3/d.c.MU)
            scene['orbit'][cam]=np.array([d.c.kepler(el,t)[0]/1000 for t in np.linspace(0,period,121)])
        el=np.array(config['scene']['targets'][0]);period=2*np.pi*np.sqrt(el[0]**3/d.c.MU)
        scene['orbit']['target0']=np.array([d.c.kepler(el,t)[0]/1000 for t in np.linspace(0,period,121)])
        # Freeze numerical arrays into JSON types; all units explicit in field names.
        scene=json.loads(json.dumps(scene,default=convert,ensure_ascii=False))
        (out/'scene.json').write_text(json.dumps(scene,ensure_ascii=False,indent=2),encoding='utf-8')
        (out/'viewer.html').write_text(html({scene['id']:scene},'../../../visualizations/threejs/',scene['id']),encoding='utf-8')
        scenes[scene['id']]=scene
        capture.append(dict(id=scene['id'],output=f'data/{scene["id"]}/visualization/scene.png',profile=scene['profile']))
        if (k+1)%50==0:print('prepared scenes',k+1,flush=True)
    groups={};preferred=[(1,0),(11,1),(1,2),(1,3),(1,4),(1,5),(0,6),(40,7)]
    for pi,(fid,_) in enumerate(preferred):
        rep=next(x for x in manifest if x['family_id']==fid and x['profile_index']==pi)
        members=[x for x in manifest if x['profile_index']==pi];name=d.PROFILES[pi]
        folder=root/'groups'/name;folder.mkdir(exist_ok=True)
        rows=[dict(sequence_id=x['sequence_id'],family_id=x['family_id'],split=x['split'],
                   data_path=f'../../data/{x["sequence_id"]}',scene_png=f'../../data/{x["sequence_id"]}/visualization/scene.png',
                   viewer=f'../../data/{x["sequence_id"]}/visualization/viewer.html') for x in members]
        groups[name]=dict(name=NAMES[pi],representative=rep['sequence_id'],members=rows)
        (folder/'sequences.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
        subset={x['sequence_id']:scenes[x['sequence_id']] for x in members}
        (folder/'viewer.html').write_text(html(subset,'../../visualizations/threejs/',rep['sequence_id']),encoding='utf-8')
        text=f'# {NAMES[pi]}\n\n本组 50 对序列。overview.png 使用代表序列 {rep["sequence_id"]} 的真实几何快照；每条数据另有自己的截图。\n\n'
        text+='|序列|划分|数据|三维截图|交互查看|\n|---|---|---|---|---|\n'
        for row in rows:text+=f'|{row["sequence_id"]}|{row["split"]}|[目录]({row["data_path"]})|[截图]({row["scene_png"]})|[查看]({row["viewer"]})|\n'
        (folder/'README.md').write_text(text,encoding='utf-8')
    special={}
    for fid,label in [(1,'earth_shadow'),(0,'low_photon'),(10,'saturation'),(20,'jitter'),(30,'missing_frames'),(40,'sensor_artifacts')]:
        pi=6 if label=='earth_shadow' else 7
        special[label]=next(x['sequence_id'] for x in manifest if x['family_id']==fid and x['profile_index']==pi)
    index=root/'visualizations/threejs/index.html'
    index.write_text(html(scenes,'',groups['control']['representative']),encoding='utf-8')
    d.c.save_json(root/'visualizations/threejs/capture_manifest.json',dict(sequences=capture,groups=groups,supplementary=special))
    print('Prepared',len(scenes),'scenes and',len(groups),'groups',flush=True)


def refresh_html():
    manifest=json.loads((d.ROOT/'visualizations/threejs/capture_manifest.json').read_text(encoding='utf-8'))
    scenes={}
    for item in manifest['sequences']:
        folder=d.ROOT/'data'/item['id']/'visualization'
        scene=json.loads((folder/'scene.json').read_text(encoding='utf-8'));scenes[item['id']]=scene
        (folder/'viewer.html').write_text(html({item['id']:scene},'../../../visualizations/threejs/',item['id']),encoding='utf-8')
    for group,info in manifest['groups'].items():
        subset={x['sequence_id']:scenes[x['sequence_id']] for x in info['members']}
        (d.ROOT/'groups'/group/'viewer.html').write_text(html(subset,'../../visualizations/threejs/',info['representative']),encoding='utf-8')
    (d.ROOT/'visualizations/threejs/index.html').write_text(html(scenes,'',manifest['groups']['control']['representative']),encoding='utf-8')
    print('Refreshed HTML for',len(scenes),'sequences')


if __name__=='__main__':
    if '--html-only' in sys.argv:refresh_html()
    else:main()
