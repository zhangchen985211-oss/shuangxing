"""Build paper records and scientific figures from completed artifacts only."""
from collections import Counter
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
import design as d

NAMES=['近基线对照','大基线与滚转','指向及部分可见','无共同身份','错时观测','轨迹投影交叉','物理中断恢复','传感器压力']


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,content):path.write_text(content,encoding='utf-8')
def fmt(x):return '未定义' if x is None else f'{100*x:.1f}%'


def figures(entries):
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    plt.rcParams['font.size']=10
    fig,axes=plt.subplots(1,3,figsize=(15,4.4),layout='constrained')
    counts=[sum(e['profile_index']==i for e in entries) for i in range(8)]
    axes[0].barh(NAMES[::-1],counts[::-1],color='#347aab');axes[0].set_xlabel('成对序列数');axes[0].set_title('8 类场景，每类 50 对')
    for i,n in enumerate(counts[::-1]):axes[0].text(n+.3,i,str(n),va='center')
    axes[0].set_xlim(0,59)
    for pi,col in [(0,'#347aab'),(1,'#d16f32')]:
        vals=[e['metrics']['transverse_baseline_range_ratio_median'] for e in entries if e['profile_index']==pi]
        axes[1].hist(vals,bins=np.logspace(-3,1,20),alpha=.65,label=NAMES[pi],color=col)
    axes[1].set_xscale('log');axes[1].set_xlabel('横向基线 / 群中心距离');axes[1].set_ylabel('序列数');axes[1].set_title('实际几何条件分布');axes[1].legend()
    ds=[e['metrics']['median_step_px'] for e in entries]
    grouped=[[ds[i] for i,e in enumerate(entries) if e['profile_index']==pi and ds[i] is not None] for pi in range(8)]
    axes[2].boxplot(grouped,orientation='horizontal',tick_labels=NAMES,showfliers=False)
    axes[2].set_xscale('symlog',linthresh=.1);axes[2].set_xlabel('相邻有效观测位移 / pixel');axes[2].set_title('不同时间采样下的像面运动')
    fig.savefig(d.ROOT/'reports/01_coverage.png',dpi=160);fig.savefig(d.ROOT/'reports/01_coverage.pdf');plt.close(fig)

    chosen=[next(e for e in entries if e['family_id']==fid and e['profile_index']==pi) for fid,pi in [(0,0),(1,1),(0,5),(0,3)]]
    fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    for col,e in enumerate(chosen):
        for row,cam in enumerate(['A','B']):
            z=np.load(d.ROOT/'data'/e['sequence_id']/'evaluation_only'/f'{cam}_truth.npz')
            uv=z['uv_px'];valid=z['visible_geometry']
            for j in range(uv.shape[1]):
                arr=uv[:,j].copy();arr[~valid[:,j]]=np.nan
                axes[row,col].plot(arr[:,0],arr[:,1],'.-',ms=2,lw=.9,label=f'{j+1}')
                ix=np.flatnonzero(valid[:,j])
            if row==0:axes[row,col].legend(title='目标 ID',ncol=2,fontsize=8,loc='upper left')
            axes[row,col].set_xlim(-.5,511.5);axes[row,col].set_ylim(511.5,-.5);axes[row,col].set_aspect('equal')
            axes[row,col].set_title(f'{NAMES[e["profile_index"]]} {e["sequence_id"]} / {cam}')
            axes[row,col].set_xlabel('u / pixel');axes[row,col].set_ylabel('v / pixel')
    fig.suptitle('几何真值轨迹：颜色和编号仅用于检查，原始图像不含身份提示',fontsize=14)
    fig.savefig(d.ROOT/'reports/02_truth_tracks.png',dpi=160);fig.savefig(d.ROOT/'reports/02_truth_tracks.pdf');plt.close(fig)

    # Actual images with explicitly marked enlarged crops; never paint fake points.
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',13)
    canvas=Image.new('RGB',(1280,790),'#132131');draw=ImageDraw.Draw(canvas)
    for col,e in enumerate(chosen):
        for row,cam in enumerate(['A','B']):
            z=np.load(d.ROOT/'data'/e['sequence_id']/'algorithm_input'/f'{cam}.npz');raw=z['images'][30]
            view=Image.fromarray(np.clip((raw.astype(float)-100)*.5,0,255).astype(np.uint8))
            x=col*320;y=row*370+40
            canvas.paste(view.resize((300,300),Image.Resampling.NEAREST).convert('RGB'),(x+10,y))
            draw.text((x+10,y-28),f'{NAMES[e["profile_index"]]} / {cam}',fill='white',font=font)
            truth=np.load(d.ROOT/'data'/e['sequence_id']/'evaluation_only'/f'{cam}_truth.npz')
            good=np.flatnonzero(truth['visible_geometry'][30]);j=int(good[0]) if len(good) else None
            if j is not None:
                u,v=truth['uv_px'][30,j];cx=int(np.clip(round(u),20,491));cy=int(np.clip(round(v),20,491))
                crop=view.crop((cx-20,cy-20,cx+20,cy+20)).resize((112,112),Image.Resampling.NEAREST)
                canvas.paste(crop.convert('RGB'),(x+186,y+180));draw.rectangle((x+185,y+179,x+298,y+292),outline='#77cfff')
                draw.text((x+12,y+304),f'{e["sequence_id"]}  t={float(z["timestamps_s"][30]):g} s',font=small,fill='white')
                draw.text((x+186,y+160),'40×40 px 局部放大',font=small,fill='#77cfff')
    draw.text((12,755),'真实模拟像素的固定拉伸预览；右下角为局部放大，不是额外目标。算法读取原始 uint16。',font=font,fill='white')
    canvas.save(d.ROOT/'reports/03_image_preview.png')

    fig,axes=plt.subplots(2,2,figsize=(12,6),layout='constrained')
    for row,fid in enumerate([0,1]):
        e=next(e for e in entries if e['family_id']==fid and e['profile_index']==6)
        for col,cam in enumerate(['A','B']):
            z=np.load(d.ROOT/'data'/e['sequence_id']/'evaluation_only'/f'{cam}_truth.npz')
            status=np.where(~z['earth_clear'],0,np.where(~z['sunlit'],1,np.where(~z['center_in_fov'],2,3)))
            axes[row,col].imshow(status.T,aspect='auto',origin='lower',interpolation='nearest',vmin=0,vmax=3,
                extent=[0,z['time_s'][-1]/60,.5,status.shape[1]+.5],cmap=matplotlib.colors.ListedColormap(['#17242e','#796799','#d6a661','#55a786']))
            axes[row,col].set_title(f'{"地球遮挡" if fid==0 else "地影"} {e["sequence_id"]} / {cam}')
            axes[row,col].set_xlabel('合成 epoch 后 / min');axes[row,col].set_ylabel('目标 ID')
    fig.suptitle('几何状态：深灰=地球遮挡，紫=地影，黄=出视场，绿=几何可见；不代表已检测',fontsize=13)
    fig.savefig(d.ROOT/'reports/04_visibility_events.png',dpi=160);plt.close(fig)


def main():
    manifest=read(d.ROOT/'configs/manifest.json');entries=manifest['sequences']
    validation=read(d.ROOT/'reports/validation.json');physics=read(d.ROOT/'reports/physics_diagnostics.json')
    baseline=read(d.ROOT/'baselines/results.json')
    assert validation['sequences']==400 and not read(d.ROOT/'reports/preflight.json')['failed_acceptance']
    assert len(list((d.ROOT/'data').glob('S*/complete.json')))==400
    assert not list((d.ROOT/'data').glob('*.partial'))
    environment=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
        packages={name:importlib.metadata.version(name) for name in ['numpy','scipy','Pillow','matplotlib']},
        generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dataset_version=d.VERSION,
        generator_sha256=d.fingerprint())
    d.c.save_json(d.ROOT/'reports/environment.json',environment)
    write(d.ROOT/'requirements-lock.txt','\n'.join(f'{k}=={v}' for k,v in environment['packages'].items())+'\n')
    template=dict(status='template_incomplete',device_model=None,notice='Values and sources required; all v4 data remains assumed.',
        parameters={key:dict(value=None,unit=d.c.UNITS[key],source=None) for key in d.c.default_camera()})
    d.c.save_json(d.ROOT/'configs/device_parameters_template.json',template)
    field_docs=(d.ROOT/'docs/真值字段与坐标约定.md').read_text(encoding='utf-8').splitlines()
    example=np.load(d.ROOT/'data'/entries[0]['sequence_id']/'evaluation_only/A_truth.npz',allow_pickle=False)
    fields={}
    for key in example.files:
        row=next((line for line in field_docs if line.startswith('|'+key+'|')),None)
        assert row is not None,'Undocumented truth field: '+key
        parts=row.split('|')
        fields[key]=dict(dtype=str(example[key].dtype),example_shape=list(example[key].shape),
                         dimensions_and_units=parts[2],meaning=parts[3])
    d.c.save_json(d.ROOT/'configs/schema.json',dict(version=d.VERSION,truth_npz_fields=fields,
        note='example_shape is not a fixed-size constraint: F, N and artifact rows vary by sequence. See dimensions_and_units.',
        image_dtype='uint16',image_order=['frame','v','u'],pixel_origin=0,time_unit='second since synthetic epoch'))
    figures(entries)
    events=dict(asynchronous_with_shared_identity=sum(e['profile_index']==4 and len(e['metrics']['shared_ids_anytime'])>0 for e in entries),
        projected_crossing_cases=sum(bool(e['metrics']['crossing_separate_merge_separate']) for e in entries),
        designed_crossing_cases=sum(e['profile_index']==5 and bool(e['metrics']['crossing_separate_merge_separate']) for e in entries),
        disjoint_both_nonempty=sum(e['profile_index']==3 and not e['metrics']['shared_ids_anytime'] and min(e['metrics']['visible_ids_A'],e['metrics']['visible_ids_B'])>0 for e in entries),
        earth_clear_recovery_cases=sum(any(e['metrics']['earth_clear_recovery'].values()) for e in entries),
        sunlit_recovery_cases=sum(any(e['metrics']['sunlit_recovery'].values()) for e in entries),
        fov_recovery_cases=sum(any(e['metrics']['fov_recovery'].values()) for e in entries))
    rows=[];sensor=Counter();wide=set();signal_cases=0;empty_frames=0
    for e in entries:
        config=read(d.ROOT/'data'/e['sequence_id']/'evaluation_only/configuration.json')
        stats=read(d.ROOT/'data'/e['sequence_id']/'evaluation_only/render_statistics.json')
        sensor[config['observation']['sensor_stress']]+=1
        if e['profile_index']==1:wide.add((config['scene']['baseline_km'],config['scene']['direction'],config['observation']['roll_B']))
        for cam in ['A','B']:
            z=np.load(d.ROOT/'data'/e['sequence_id']/'evaluation_only'/f'{cam}_truth.npz')
            empty_frames+=int(np.sum(~z['visible_geometry'].any(axis=1)))
        rows.append(dict(sequence_id=e['sequence_id'],family_id=e['family_id'],split=e['split'],profile=e['profile'],
                         baseline_km=config['scene']['baseline_km'],direction=config['scene']['direction'],
                         roll_B_deg=config['observation']['roll_B'],sensor_stress=config['observation']['sensor_stress'],
                         target_count=e['metrics']['target_count'],frames_A=e['frames_A'],frames_B=e['frames_B'],
                         shared_ids_anytime=len(e['metrics']['shared_ids_anytime']),
                         shared_ids_with_any_signal=len(stats['shared_ids_with_deposited_signal']),
                         median_step_px=e['metrics']['median_step_px'],
                         baseline_range_ratio=e['metrics']['transverse_baseline_range_ratio_median']))
    d.c.save_csv(d.ROOT/'reports/sequence_catalog.csv',rows)
    total_bytes=sum(x['bytes'] for x in validation['per_sequence'])
    saturation=sum(cam['actual_fullwell_pixels'] for seq in validation['per_sequence'] for cam in seq['cameras'].values())
    stat=dict(pairs=400,families=50,raw_frames=validation['raw_frames'],data_bytes=total_bytes,events=events,
              profiles=dict(Counter(e['profile'] for e in entries)),sensor_stress=dict(sensor),wide_combinations=len(wide),
              geometric_empty_camera_frames=empty_frames,actual_fullwell_pixel_exposures=saturation)
    d.c.save_json(d.ROOT/'reports/dataset_statistics.json',stat)
    line=["# 研究版验收与基线报告",'',
        f"已完成 **400 对序列、50 个基础轨道族、{validation['raw_frames']:,} 帧 512×512 原始图像**。数据和真值文件约 {total_bytes/1e9:.2f} GB（十进制），原始像素采用无损 uint16 NPZ。当前 400 对均为假设器件及光度参数实验，没有真实设备参数实验数据。",'',
        '## 1. 数据划分和覆盖', '',
        '按整个轨道族分成训练 35 族/280 对、验证 5 族/40 对、测试 10 族/80 对。普通时间窗 120 秒；错时组使用不重叠窗口；物理中断组覆盖一个参考轨道周期。缺帧组保留真实时间间隔。', '',
        '|已验证条件|序列数|','|---|---:|',
        f"|不同时间窗中存在共同身份|{events['asynchronous_with_shared_identity']}|",
        f"|专门构造并验收的投影交叉|{events['designed_crossing_cases']}|",
        f"|含先分离、重叠、再分离事件（含自然出现）|{events['projected_crossing_cases']}|",
        f"|两边非空且无共同身份，含 PSF 尾部检查|{events['disjoint_both_nonempty']}|",
        f"|地球视线遮挡后几何恢复|{events['earth_clear_recovery_cases']}|",
        f"|地影中断后光照恢复|{events['sunlit_recovery_cases']}|",
        f"|中心出视场后返回|{events['fov_recovery_cases']}|",'',
        f"大基线组实际覆盖 {len(wide)} 种基线档位、方向和滚转组合。低光子、饱和、姿态抖动、缺帧、传感器伪点各 10 对，每一类都覆盖 6/8/10/12/16 颗目标。全数据含 {empty_frames:,} 个几何空相机帧；它们不是一个独立的整段空序列测试组。",'',
        '![覆盖统计](01_coverage.png)','',
        '## 2. 实际验证', '',
        f"全部 {len(validation['per_sequence'])} 对通过文件哈希、逐帧未压缩像素哈希、uint16/尺寸/时间戳、真值数组、输入隔离、独立齐次投影、旋转矩阵和共同时间的极几何检查。轨道族划分无交叉。",'',
        f"独立 Cartesian DOP853 对照检查 {validation['independent_orbits']['state_propagations']} 个状态传播，最大位置差 {validation['independent_orbits']['max_position_difference_m']:.6g} m。这是同一二体模型内的数值一致性，不是相对真实任务的精度。",'',
        f"固定种子重生成 {physics['exact_regeneration_sequence']} 的 A 相机全部帧，与交付像素逐一相同。50 次选定曝光的 5 点/21 点积分比较，最大相对 L1 差为 {physics['quadrature_5_vs_21_max_relative_L1']:.3g}。背景噪声抽查均值 {physics['background_mean_dn']:.4f} DN，方差 {physics['background_variance_dn2']:.4f} DN²，理论近似分别为 101.025 和 {physics['expected_variance_dn2']:.4f}。",'',
        f"全数据记录了 {saturation:,} 个实际达到满阱的像素曝光事件。不能将饱和图像当作线性光度样本。连续碰撞安全、全部阴影边界的积分收敛和外部高保真传播器尚未验证。",'',
        '## 3. 测试集基线结果', '',
        '下表参数来自训练与验证族，测试族没有参与门限选择。返回集合召回是“已存在可评价 B 对应轨迹”的条件召回，必须和前端检出结果一起读。', '',
        '|方法|A 查询轨迹|确认数|确认精确率|确认覆盖率|返回集合召回|平均集合大小|无共同身份组错误确认|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,data in baseline['association'].items():
        m=data['results']['test']
        line.append(f"|{name}|{m['queries']}|{m['match']}|{fmt(m['confirmed_precision'])}|{fmt(m['confirmed_coverage'])}|{fmt(m['returned_set_recall'])}|{m['mean_returned_set_size']:.2f}|{m['negative_false_confirmed']}|")
    detect=baseline['detection_tracking']['test']
    line+=['',f"端到端前端在规定的孤立且≥20 e 真值子集上，测试检测召回 {fmt(detect['recall_on_eligible_isolated_truth'])}，检测精确率 {fmt(detect['precision_excluding_difficult_truth_neighborhoods'])}；共生成 {detect['tracklets']:,} 个轨迹片段，其中 {detect['mapped_tracklets']:,} 个满足评估身份条件。检测计分排除了低信号和混合邻域，因此不是全部物理目标的检测率。",'',
        '`oracle_` 使用完美像点和真值分组，是有额外信息的诊断；`end_to_end_` 才从原始图像出发。没有确认时精确率记为未定义，不记为 100%。全部三态数量、分场景结果和门限网格保存在 `baselines/results.json`。', '',
        f"80 个测试序列中，端到端基线有 {baseline['association']['end_to_end_flux_motion']['results']['test']['sequences_without_A_tracks']} 个没有可用 A 轨迹，另有 {baseline['association']['end_to_end_flux_motion']['results']['test']['sequences_without_B_tracks']} 个没有可用 B 轨迹（集合可能重叠）。这些序列单独记为序列级无法判定，不能被轨迹级分母掩盖。确认覆盖只有约 4%–5%，且仍有错误确认，当前基线并不具备可靠自动关联能力。",'',
        '## 4. 图像与真值示例','',
        '![原始信号预览](03_image_preview.png)','',
        '![轨迹真值检查](02_truth_tracks.png)','',
        '![遮挡和光照状态](04_visibility_events.png)','',
        '## 5. 对数据集论文的含义','',
        '本版已形成可复现的研究材料：原始图像、逐帧身份和状态、光度与可见性、独立随机种子、轨道族划分、完整性记录、物理一致性检查以及可重跑的三态基线。它支持研究方案的比较和失效分析。','',
        '还不能直接宣称覆盖所有航天成像条件、具有真实设备验证或具有明确的新颖性。正式论文需补充相关公开数据集的系统比较、独立传播器或真实观测交叉验证、更强基线、按轨道族的置信区间和外部分布测试。完整限制与发布前记录在 docs/数据卡与论文记录.md。']
    write(d.ROOT/'reports/研究版验收与基线报告.md','\n'.join(line)+'\n')
    # Reference sources checked read-only; no certification or implemented package claim.
    sources=read(d.ROOT/'docs/source_register.json')
    refs=['# 方法资料来源与使用范围','', '|资料|用途|访问记录|','|---|---|---|']
    refs += [f"|[{s['name']}]({s['url']})|{s['scope']}|{s['checked_utc']}; HTTP {s.get('http_status','failed')}|" for s in sources]
    write(d.ROOT/'docs/方法资料来源.md','\n'.join(refs)+'\n')
    # Inventory uses hashes audited by validate.py for large data; hashes fresh auxiliary files.
    inventory={}
    for e in entries:
        folder=d.ROOT/'data'/e['sequence_id'];rec=read(folder/'complete.json')
        for rel,meta in rec['files'].items():inventory[f'data/{e["sequence_id"]}/{rel}']=meta
        p=folder/'complete.json';inventory[p.relative_to(d.ROOT).as_posix()]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    for p in d.ROOT.rglob('*'):
        if not p.is_file() or 'data' in p.relative_to(d.ROOT).parts or '__pycache__' in p.parts or p.name=='release_inventory.json':continue
        inventory[p.relative_to(d.ROOT).as_posix()]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    d.c.save_json(d.ROOT/'reports/release_inventory.json',dict(version=d.VERSION,files=inventory,
        note='Inventory excludes itself; raw data hashes were fully checked by validate.py.'))
    archive=d.ROOT.parent/'双星研究数据集_v4_源码与报告.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in d.ROOT.rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts:continue
            rel=p.relative_to(d.ROOT)
            if rel.parts[0]=='data':continue
            if rel.parts[:2]==('baselines','extractions'):continue
            z.write(p,'双星研究数据集_v4/'+rel.as_posix())
    print(json.dumps(stat,ensure_ascii=False,indent=2),flush=True)
    print('Report bundle:',archive,flush=True)


if __name__=='__main__':
    if '--figures-only' in sys.argv:figures(read(d.ROOT/'configs/manifest.json')['sequences'])
    else:main()
