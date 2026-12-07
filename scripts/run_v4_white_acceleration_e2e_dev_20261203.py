"""Cold-start end-to-end post-hoc development comparison on the fixed 32-scene roster."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

import run_v4_1_dev_preflight as isolated
import run_v4_affine_trial as affine
import run_v4_fresh_dev_arms_20261123 as base
import run_v4_fresh_dev_arms_scoring_20261123 as metric
import v4_affine_trial_worker as affine_worker
import v4_f0_track_worker as frontend
import v4_motion_covariance_probe_20261203 as probe
from dualstar.io.v4_reader import read_public_sequence
from v4_1_dev_public_probe import public_arrays
from v4_candidate_artifacts import digest


ROOT = probe.ROOT
SOURCE_RUN = ROOT / 'runs/20261202_v4_ua_uac_uaf_fallback_replication_v1_1'
SOURCE_DATA = ROOT / 'data/v4_fresh_dev/v4_ua_uac_uaf_fallback_replication_v1_1'
PUBLIC = SOURCE_DATA / 'payload/anonymous_stage'
RUN = ROOT / 'runs/20261203_v4_white_acceleration_e2e_dev_v5'
ARMS = probe.ARMS
WORKER = 'scripts/v4_white_acceleration_end_to_end_worker_20261203.py'
EXPECTED = {
    'prediction_registration.json': 'b54529bcf12e715507bd52ddf3476eebca9df0d17338d31a07c8d4d1e673db73',
    'predictions/predictions_frozen.json': '5964a97ba0037b4a1064df61b8692a038bbb9c8b91487ef1fade8982f4ca56c7',
    'scoring/score_authorization.json': '73e0e3f54146887e4bf403dee428adbdad58e2afab69041e1e8b243170dc4336',
    'scoring/initial_evaluation.json': '7bb646935bb504064a3342e0dc994e822a4aef5af8acbc99c95d82acd8504e51',
    'scoring/evaluation_replay.json': 'c08bfe50672d424033930cda1a913cf1c8aed51bb7c08e7233ccceb7f9be1c5f',
    'scoring/evaluation_lock.json': 'a379847e778b74caf7ee0e0eb8b9e958d727a181076bc34654cec1490a063155',
    'scoring/summary.json': '515fb31fa62b282f340aab207bd8cabb5d75b0dcf6762c790d3bf6fd352ee2fb',
}
APP = tuple(dict.fromkeys((*affine.APP, WORKER, 'scripts/v4_motion_covariance_probe_20261203.py')))
MEMORY_BYTES, FILE_BYTES, WALL_S, OUTER_S = 2**31, 64*2**20, 60., 65.
PARALLEL_FAMILIES = 2
SMOKE_SCENES = ('S3748', 'S7186')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def load(path):
    return json.loads(Path(path).read_bytes())


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload=encode(value)
    with path.open('xb') as stream:
        stream.write(payload)


def runtime():
    result = base._runtime()
    return result


def contract():
    original = load(SOURCE_RUN/'prediction_registration.json')
    lock = load(SOURCE_RUN/'predictions/predictions_frozen.json')
    score = load(SOURCE_RUN/'scoring/initial_evaluation.json')
    replay = load(SOURCE_RUN/'scoring/evaluation_replay.json')
    require(score['batch_id'] == original['batch_id'] and replay['replayed_equal'] is True
            and replay['paired_runs_verified'] == 96 and lock['terminal_rows'] == 96,
            'Source run is not a completed, replayed development experiment')
    for relative, expected in EXPECTED.items():
        require(probe.file_sha(SOURCE_RUN/relative) == expected, f'Original frozen source artifact changed: {relative}')
    require(original['role'] == 'fresh_dev_only' and original['may_open_truth'] is False
            and original['release_authorized'] is False and len(original['roster']) == 32,
            'Source cohort is not the fixed non-release synthetic development roster')
    require(digest(ROOT/'dualstar_assoc/dualstar/f0_tracking.py')
            == original['source_sha256']['dualstar_assoc/dualstar/f0_tracking.py'],
            'Production tracker source changed from original registration')
    jobs = {}
    for arm in ARMS:
        job = affine_worker.job_config('UA')
        if arm == ARMS[1]:
            job = {**job, 'arm': arm, 'tracking_process_model': {
                'name': arm, 'reference_dt_s': 2.0, 'spectral_density_rad2_s3': 3e-5**2*2.,
                'normalization': 'equal_velocity_process_variance_at_reference_cadence'}}
        jobs[arm] = job
    sources = {name: digest(ROOT/name) for name in APP}
    extra = ('scripts/run_v4_white_acceleration_e2e_dev_20261203.py',
             'dualstar_assoc/tests/test_motion_covariance_probe_20261203.py',
             'scripts/v4_fresh_dev_arm_worker.py', 'scripts/v4_fresh_dev_arms.py',
             'scripts/run_v4_fresh_dev_arms_20261123.py', 'scripts/run_v4_fresh_dev_arms_scoring_20261123.py',
             'scripts/run_v4_fullwindow_refit_20261126.py')
    sources.update({name:digest(ROOT/name) for name in extra})
    return {'kind':'v4_white_acceleration_posthoc_e2e_development_comparison_20261203',
            'scope':'posthoc_reanalysis_of_already_scored_synthetic_development_roster',
            'independent_performance_validation':False, 'new_samples':0, 'roster':original['roster'],
            'scenes':original['scenes'], 'source_batch':original['batch_id'],
            'original_prediction_lock_sha256':probe.file_sha(SOURCE_RUN/'predictions/predictions_frozen.json'),
            'original_evaluation_sha256':probe.file_sha(SOURCE_RUN/'scoring/initial_evaluation.json'),
            'original_replay_sha256':probe.file_sha(SOURCE_RUN/'scoring/evaluation_replay.json'),
            'original_registration_sha256':probe.file_sha(SOURCE_RUN/'prediction_registration.json'),
            'original_known_lineage_families':original.get('known_exclusion_families'),
            'unknown_history_excluded':False, 'source_sha256':sources, 'jobs':jobs, 'arms':list(ARMS),
            'runtime':runtime(), 'resources':{'wall_s':WALL_S,'outer_s':OUTER_S,
                'memory_bytes':MEMORY_BYTES,'file_bytes':FILE_BYTES,'threads':1},
            'parallel_families':PARALLEL_FAMILIES,'frozen_inputs_manifest_sha256':original['public_manifest_sha256'],
            'labels_seen_before_this_comparison':True,'may_open_truth_after_public_prediction_lock':True,
            'truth_usage':'posthoc_development_only_not_independent_validation',
            'association_method_shared':'g0-v4-uf-affine-width32-local-refit-v1',
            'primary_diagnostics':['UA_locked_control_reproduction','S3748_identity_and_edges',
                                   'scene_exact','TP_FP_FN','latency_memory','all_32_roster'],
            'release_authorized':False}


def manifest(reg):
    previous = load(SOURCE_RUN/'predictions/public_manifest.json')
    require(previous['role']=='fresh_dev_only' and previous['roster']==reg['roster'], 'Public manifest role/roster differs')
    files = {}
    for sid in reg['roster']:
        for name in ('A.npz','B.npz','camera.json'):
            rel=f'{sid}/algorithm_input/{name}'
            p=PUBLIC/rel
            actual=probe.file_sha(p)
            require(actual==previous['files'][rel],f'Frozen public input changed: {rel}')
            files[rel]=actual
    return {'role':reg['scope'],'roster':reg['roster'],'files':files,
            'source_manifest_sha256':reg['frozen_inputs_manifest_sha256']}


def prepare():
    require(not RUN.exists(), 'E2E development output already exists; never overwrite')
    reg=contract(); mani=manifest(reg)
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                       if x.startswith('MemAvailable:')))*1024
    cpus=len(os.sched_getaffinity(0)); disk=shutil.disk_usage(ROOT).free
    require(available>=10*2**30 and cpus>=4 and disk>=2*2**30, 'Insufficient resources for paired cold-start workers')
    RUN.mkdir(mode=0o700)
    publish(RUN/'registration.json',reg)
    publish(RUN/'registration_lock.json',{'registration_sha256':probe.file_sha(RUN/'registration.json')})
    publish(RUN/'public_manifest.json',mani)
    publish(RUN/'launch.json',{'host_namespaces':isolated.namespace_ids(),
                              'python':sys.version.split()[0],'executable':sys.executable,
                              'available_memory_bytes':available,'affinity_cpus':cpus})
    for arm in ARMS:
        publish(RUN/f'{arm}_job.json',reg['jobs'][arm])
    (RUN/'app').mkdir(mode=0o700)
    for rel,expected in reg['source_sha256'].items():
        dst=RUN/'app'/rel; dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes((ROOT/rel).read_bytes()); dst.chmod(0o444)
        require(probe.file_sha(dst)==expected,f'Worker snapshot mismatch: {rel}')
    publish(RUN/'smoke_plan.json',{'scenes':list(SMOKE_SCENES),'arms':list(ARMS),
          'must_reproduce_previous_UA':True,'must_admit_S3748_under_new_tracker':True,
          'must_leave_S7186_refused':True,'truth_opened':False})
    return {'status':'E2E_DEVELOPMENT_CONTRACT_AND_SOURCES_FROZEN','scenes':len(reg['roster']),
            'arms':len(ARMS),'public_files':len(mani['files']),'parallel_families':PARALLEL_FAMILIES}


HOST_RUNNER = 'scripts/run_v4_white_acceleration_e2e_dev_20261203.py'


def verify_contract(allow_host_replay_update=False):
    reg=load(RUN/'registration.json')
    require(probe.file_sha(RUN/'registration.json')==load(RUN/'registration_lock.json')['registration_sha256'],
            'E2E registration changed')
    note_path=RUN/'recovery_validation.json'
    note=load(note_path) if note_path.is_file() else None
    update_path=RUN/'runner_update_record.json'
    update=load(update_path) if update_path.is_file() else None
    allow_host_replay_update=allow_host_replay_update or note is not None
    current=contract()
    if allow_host_replay_update:
        expected=json.loads(json.dumps(reg))
        expected['source_sha256'][HOST_RUNNER]=current['source_sha256'][HOST_RUNNER]
        require(current==expected,
                'Only the post-prediction host validation runner may differ from registration')
        if note is not None:
            require(note['registration_sha256']==probe.file_sha(RUN/'registration.json')
                    and note['registered_runner_sha256']==reg['source_sha256'][HOST_RUNNER],
                    'Host validation recovery note differs from its source hashes')
            expected_live=(update['current_runner_sha256'] if update is not None
                           else note['current_runner_sha256'])
            require(current['source_sha256'][HOST_RUNNER]==expected_live,
                    'Current host runner differs from its recorded update')
            if update is not None:
                require(update['registration_sha256']==probe.file_sha(RUN/'registration.json')
                        and update['previous_runner_sha256']==note['current_runner_sha256']
                        and update['prediction_lock_sha256']==probe.file_sha(RUN/'predictions/predictions_frozen.json')
                        and (not (RUN/'scoring/score_authorization.json').exists()
                             or update['score_authorization_sha256']==probe.file_sha(
                                 RUN/'scoring/score_authorization.json')),
                        'Host runner update record is not bound to the frozen predictions')
    else:
        require(current==reg,'Current source/input/config differs from frozen E2E contract')
    require(manifest(reg)==load(RUN/'public_manifest.json'),'Public input manifest changed')
    for name,expected in reg['source_sha256'].items():
        live=probe.file_sha(ROOT/name)
        require(probe.file_sha(RUN/'app'/name)==expected
                and (live==expected or (allow_host_replay_update and name==HOST_RUNNER
                                        and live==current['source_sha256'][HOST_RUNNER])),
                f'Frozen worker source changed: {name}')
    for arm in ARMS:
        require(load(RUN/f'{arm}_job.json')==reg['jobs'][arm],f'Job config changed: {arm}')
    return reg


def command(arm,sid,output,deadline):
    job=RUN/f'{arm}_job.json'; scene=PUBLIC/sid
    argv=isolated._command(WORKER,APP,job,output,scene=scene)
    source_map={f'/app/{p}':str(RUN/'app'/p) for p in APP}
    for i,flag in enumerate(argv[:-2]):
        if flag=='--ro-bind' and argv[i+2] in source_map:
            argv[i+1]=source_map.pop(argv[i+2])
    require(not source_map,'Missing read-only worker snapshot mount')
    limit=argv.index('/usr/bin/prlimit')
    argv.insert(limit+1,f'--fsize={FILE_BYTES}:{FILE_BYTES}')
    require(argv[-1] == sid, 'Isolation launcher scene argument differs')
    return [*argv[:-1],sid,str(deadline),arm]


def run_task(arm,sid,task_root=RUN/'predictions'):
    task=task_root/arm/sid; task.mkdir(parents=True)
    output=task/'payload'; output.mkdir()
    start=time.monotonic(); deadline=start+WALL_S; rc=None; error=None
    log=task/'worker.log'
    try:
        with log.open('xb') as stream:
            proc=subprocess.run(command(arm,sid,output,deadline),stdin=subprocess.DEVNULL,stdout=stream,
                                stderr=subprocess.STDOUT,timeout=max(.01,start+OUTER_S-time.monotonic()),check=False)
        rc=proc.returncode
        if rc==0 and time.monotonic()<deadline and (output/'result.json').is_file():
            res=load(output/'result.json')
            t={'status':'candidate' if res['prediction'] and res['prediction']['state']=='candidate_only'
               else 'refused' if not res['admission']['admitted'] else
               'solver_timeout' if res['prediction'] and res['prediction']['diagnostics']['timed_out'] else 'undetermined',
               'returncode':rc,'process_wall_s':time.monotonic()-start,
               'verified_commit_wall_s':None,'error':None}
            return {'arm':arm,'sid':sid,'start':start,'status':t['status'],'result':res,
                    'terminal':t,'worker_log_sha256':probe.file_sha(log)}
        status='wall_timeout' if time.monotonic()>=deadline or rc==124 else 'worker_error'
        t={'status':status,'returncode':rc,'process_wall_s':time.monotonic()-start,
           'verified_commit_wall_s':None,'error':None,
           'payload_sha256':{p.name:probe.file_sha(p) for p in output.iterdir() if p.is_file()},
           'opaque_id':sid,'arm':arm}
        publish(task/'terminal.json',t)
        return {'arm':arm,'sid':sid,'start':start,'status':status,'result':None,'terminal':t,
                'worker_log_sha256':probe.file_sha(log)}
    except (subprocess.TimeoutExpired,OSError) as exc:
        if not log.exists(): publish(log,{'error':str(exc)})
        status='wall_timeout' if isinstance(exc,subprocess.TimeoutExpired) else 'worker_error'
        t={'status':status,'returncode':rc,'process_wall_s':time.monotonic()-start,
           'verified_commit_wall_s':None,'error':str(exc),
           'payload_sha256':{p.name:probe.file_sha(p) for p in output.iterdir() if p.is_file()},
           'opaque_id':sid,'arm':arm}
        publish(task/'terminal.json',t)
        return {'arm':arm,'sid':sid,'start':start,'status':status,'result':None,'terminal':t,
                'worker_log_sha256':probe.file_sha(log)}


def isolation_check(iso,sid,host_namespaces):
    require(iso['backend']=='bwrap_unshare_all' and iso['unavailable']['/home/DATA'] is True
            and all(iso['thread_environment'][k]=='1' for k in isolated.THREAD_ENV)
            and set(iso['namespaces'])==set(host_namespaces)
            and all(iso['namespaces'][k]!=host_namespaces[k] for k in iso['namespaces']),
            f'Worker isolation receipt invalid: {sid}')
    require(iso['writable']=={'/output':True,'/tmp':True}
            and all(iso['read_only'].get(p) is True for p in
                    ('/','/config.json','/runtime','/usr','/lib','/lib64','/app','/input')),
            f'Worker read-only mounts invalid: {sid}')
    mounts={p:set(flags.split(',')) for p,flags in iso['mounts']}
    allowed={'/','/config.json','/runtime','/usr','/lib','/lib64','/dev','/proc','/tmp','/output',f'/input/{sid}',
             *(f'/app/{x}' for x in APP)}
    require(set(mounts)<=allowed|{p for p in mounts if p.startswith('/dev/')},'Unexpected worker mount')
    require(f'/input/{sid}' in mounts and 'ro' in mounts[f'/input/{sid}']
            and 'rw' not in mounts[f'/input/{sid}'],
            f'Public scene mount is not read only: {sid}')
    require(not any('truth' in p or 'evaluation' in p or 'legacy' in p for p in mounts),
            'Worker has a truth/evaluation/legacy mount')


def validate_task(task,reg,task_root=RUN/'predictions',*,commit=True,recovered=False):
    arm,sid,res=task['arm'],task['sid'],task['result']; scene=next(x for x in reg['scenes'] if x['opaque_id']==sid)
    taskdir=task_root/arm/sid
    if res is None:
        require(task['status'] in ('wall_timeout','worker_error')
                and task['terminal']['status']==task['status'],
                f'Missing result without a terminal failure: {arm}/{sid}')
        return {**task,'status':task['status']}
    require(res['opaque_id']==sid and res['arm']==arm
            and res['job_sha256']==probe.file_sha(RUN/f'{arm}_job.json'),
            f'Worker output identity/job mismatch: {arm}/{sid}')
    isolation_check(res['isolation'],sid,load(RUN/'launch.json')['host_namespaces'])
    resources=res['resources']
    require(resources['address_space_limits']==[MEMORY_BYTES]*2 and resources['file_size_limits']==[FILE_BYTES]*2
            and resources['library_threads'] and set(resources['library_threads'])=={1}
            and resources['opencv_threads']==1 and resources['versions']==reg['runtime']
            and 0<resources['worker_peak_rss_kib']<MEMORY_BYTES//1024,
            f'Worker resource receipt invalid: {arm}/{sid}')
    sequence=read_public_sequence(PUBLIC,sid)
    require(res['arrays']==public_arrays(sequence) and res['failure'] is None,
            f'Worker input digest or error mismatch: {arm}/{sid}')
    original=load(SOURCE_RUN/'predictions/UA'/sid/'payload/result.json')
    original_lock=load(SOURCE_RUN/'predictions/predictions_frozen.json')
    require(probe.file_sha(SOURCE_RUN/'predictions/UA'/sid/'payload/result.json')
            ==original_lock['scene_artifacts']['UA'][sid]['payload/result.json'],
            f'Historical UA source receipt is not locked: {sid}')
    require(res['tracking']['frames']==original['tracking']['frames']
            and res['tracking']['windows']==original['tracking']['windows']
            and res['frontend_refit']==original['frontend_refit']
            and res['arrays']==original['arrays'],
            f'Cold-start detections/window differ from frozen UA: {arm}/{sid}')
    model=probe.private_tracker(arm)
    from v4_f0_worker import pair_windows
    cfg=reg['jobs'][arm]
    windows=pair_windows(sequence,cfg['exposures'])
    require(res['tracking']['windows']==windows,
            f'Cold-start exposure-pairing replay differs: {arm}/{sid}')
    frames=res['tracking']['frames']
    tracking={'opaque_id':sid,'frames':frames,'windows':windows}
    from unittest.mock import patch
    with patch.object(frontend,'track_camera',model.track_camera):
        tracking['variants']=frontend.track_windows(frames,windows,cfg)
    require(res['tracking']==tracking,f'Cold-start tracker replay differs: {arm}/{sid}')
    batch,decision=base.dev.admitted(res['tracking'],sequence.camera,cfg)
    require(decision==res['admission'],f'Admission replay differs: {arm}/{sid}')
    if batch is None:
        require(res['prediction'] is None and res['sidecar'] is None,f'Prediction on refused scene: {arm}/{sid}')
        state='refused'
    else:
        require(res['sidecar'] is None and res['prediction'] is not None,f'Unexpected UA solver handoff: {arm}/{sid}')
        pred=res['prediction']
        require(pred['method']==cfg['solver']['method'] and pred['objective_version']==affine_worker.g0.VERSION,
                f'Solver identity changed: {arm}/{sid}')
        base._replay_candidate(pred,batch,batch,cfg['solver']['method'])
        state='solver_timeout' if pred['diagnostics']['timed_out'] else 'candidate' if pred['state']=='candidate_only' else 'undetermined'
    # Check the fresh baseline against the previously locked UA winner, not
    # timing diagnostics or host namespace IDs.
    if arm==ARMS[0]:
        oldterminal=load(SOURCE_RUN/f'predictions/UA/{sid}/terminal.json')
        require(state==oldterminal['status'],f'Fresh UA control terminal differs from old frozen run: {sid}')
        require(res['tracking']==original['tracking'] and res['admission']==original['admission'],
                f'Original tracker control differs from locked UA: {sid}')
        oldwinner=affine.old._winner(original['prediction']); newwinner=affine.old._winner(res['prediction'])
        require(oldwinner==newwinner,f'Fresh UA control solver decision differs from old frozen output: {sid}')
    if commit:
        terminal={'opaque_id':sid,'arm':arm,'status':state,
                  'returncode':None if recovered else 0,
                  'process_wall_s':None if recovered else task['terminal']['process_wall_s'],
                  'verified_commit_wall_s':None,'error':None,
                  'payload_sha256':{'result.json':probe.file_sha(taskdir/'payload/result.json')},
                  'wall_measurement_status':('elapsed_time_not_recoverable' if recovered else 'measured')}
        commit_wall=None if recovered else time.monotonic()-task['start']
        terminal['verified_commit_wall_s']=(commit_wall if commit_wall is None or commit_wall<WALL_S else None)
        require(recovered or terminal['verified_commit_wall_s'] is not None,
                f'Cold-start task exceeded registered wall limit: {arm}/{sid}')
        publish(taskdir/'verified_commit.json',{'result_sha256':probe.file_sha(taskdir/'payload/result.json'),
              'disposition':state,'wall_s':commit_wall,
              'validation':'public_input_tracking_admission_solver_witness_replayed',
              'elapsed_time_recovered':not recovered})
        publish(taskdir/'terminal.json',terminal)
        return {**task,'terminal':terminal,'status':state}
    terminal=task['terminal']
    require(terminal['status']==state and terminal['opaque_id']==sid and terminal['arm']==arm,
            f'Locked terminal differs from replay: {arm}/{sid}')
    receipt=load(taskdir/'verified_commit.json')
    require(receipt['result_sha256']==probe.file_sha(taskdir/'payload/result.json')
            and receipt['disposition']==state
            and receipt['wall_s']==terminal['verified_commit_wall_s'],
            f'Locked verification receipt differs: {arm}/{sid}')
    return {**task,'status':state}


def process_tasks(scenes,task_root):
    require(not task_root.exists(),'Task output already exists; never overwrite')
    task_root.mkdir(mode=0o700,parents=True)
    order=[]
    for row in scenes:
        pair=ARMS if row['index']%2==0 else ARMS[::-1]
        for arm in pair:
            order.append({'ordinal':len(order)+1,'sid':row['opaque_id'],'arm':arm})
    publish(task_root/'execution_order.json',order)
    reg=load(RUN/'registration.json')
    ordered={(item['sid'],item['arm']):item['ordinal'] for item in order}
    results=[]
    verified=[]
    with ThreadPoolExecutor(max_workers=PARALLEL_FAMILIES*2) as pool:
        futures={pool.submit(run_task,item['arm'],item['sid'],task_root):item for item in order}
        for future in as_completed(futures):
            task=future.result()
            verified.append(validate_task(task,reg,task_root,commit=True))
    verified.sort(key=lambda row:ordered[(row['sid'],row['arm'])])
    return order,verified


def artifact_tree(root):
    files={}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Unexpected symlink in frozen output: {path}')
        if path.is_file(): files[path.relative_to(root).as_posix()]=probe.file_sha(path)
    return files


def task_lock(task_root,roster,order,verified,kind,recovery_sha=None):
    details={arm:{} for arm in ARMS}
    for sid in roster:
        for arm in ARMS:
            folder=task_root/arm/sid
            terminal=load(folder/'terminal.json')
            require(terminal['opaque_id']==sid and terminal['arm']==arm,
                    f'Terminal identity differs: {arm}/{sid}')
            details[arm][sid]={'terminal_sha256':probe.file_sha(folder/'terminal.json'),
                               'artifacts':artifact_tree(folder),
                               'status':terminal['status'],
                               'commit_wall_s':terminal['verified_commit_wall_s']}
    shared={}
    for sid in roster:
        left=task_root/ARMS[0]/sid/'payload/result.json'
        right=task_root/ARMS[1]/sid/'payload/result.json'
        if left.is_file() and right.is_file():
            a,b=load(left),load(right)
            require(a['arrays']==b['arrays'] and a['tracking']['frames']==b['tracking']['frames']
                    and a['tracking']['windows']==b['tracking']['windows'],
                    f'Paired cold-start detections differ: {sid}')
            shared[sid]=sha256(encode({'arrays':a['arrays'],'frames':a['tracking']['frames'],
                                      'windows':a['tracking']['windows']})).hexdigest()
        else:
            shared[sid]=None
    result={'kind':kind,'registration_sha256':probe.file_sha(RUN/'registration.json'),
            'roster':list(roster),'arms':list(ARMS),'execution_order':order,
            'execution_order_sha256':probe.file_sha(task_root/'execution_order.json'),
            'scene_artifacts':details,'public_observation_sha256':shared}
    if recovery_sha is not None:
        result['recovery_validation_sha256']=recovery_sha
    return result


def smoke():
    reg=verify_contract()
    smoke_root=RUN/'smoke'
    require(not smoke_root.exists(),'Smoke already started; do not overwrite')
    smoke_rows=[row for row in reg['scenes'] if row['opaque_id'] in SMOKE_SCENES]
    require({row['opaque_id'] for row in smoke_rows}==set(SMOKE_SCENES),
            'Registered smoke scenes are missing')
    order,verified=process_tasks(smoke_rows,smoke_root/'tasks')
    by={(row['sid'],row['arm']):row for row in verified}
    checks={}
    for sid in SMOKE_SCENES:
        control=by[(sid,ARMS[0])]
        variant=by[(sid,ARMS[1])]
        checks[sid]={'control_status':control['status'],'variant_status':variant['status'],
                     'control_admitted':bool(control['result'] and control['result']['admission']['admitted']),
                     'variant_admitted':bool(variant['result'] and variant['result']['admission']['admitted'])}
    require(checks['S3748']['control_status']=='refused'
            and checks['S3748']['variant_admitted']
            and checks['S7186']['control_status']=='refused'
            and checks['S7186']['variant_status']=='refused',
            f'Public end-to-end smoke gate failed: {checks}')
    roster=list(SMOKE_SCENES)
    lock=task_lock(smoke_root/'tasks',roster,order,verified,
                   'white_acceleration_cold_start_public_smoke_v1')
    lock['truth_opened']=False
    lock['gate']={'S3748_new_admission':True,'S7186_remains_refused':True,
                  'UA_control_reproduced':True,'pass':True}
    publish(smoke_root/'predictions_frozen.json',lock)
    publish(smoke_root/'summary.json',{'status':'PASS_PUBLIC_END_TO_END_SMOKE',
            'checks':checks,'tasks':len(verified),'truth_opened':False,
            'prediction_lock_sha256':probe.file_sha(smoke_root/'predictions_frozen.json')})
    return {'status':'PASS_PUBLIC_END_TO_END_SMOKE','checks':checks,
            'prediction_lock_sha256':probe.file_sha(smoke_root/'predictions_frozen.json')}


def verify_smoke(reg):
    summary=load(RUN/'smoke/summary.json')
    lock=load(RUN/'smoke/predictions_frozen.json')
    require(summary['status']=='PASS_PUBLIC_END_TO_END_SMOKE'
            and summary['truth_opened'] is False
            and summary['prediction_lock_sha256']==probe.file_sha(RUN/'smoke/predictions_frozen.json')
            and lock['registration_sha256']==probe.file_sha(RUN/'registration.json')
            and lock['roster']==list(SMOKE_SCENES)
            and lock['gate']['pass'] is True,
            'Smoke lock or gate is invalid')
    root=RUN/'smoke/tasks'
    require(lock['scene_artifacts']==task_lock(root,lock['roster'],lock['execution_order'],[],
            'white_acceleration_cold_start_public_smoke_v1')['scene_artifacts'],
            'Smoke artifacts changed after lock')
    return lock


def run_predictions():
    reg=verify_contract()
    verify_smoke(reg)
    pred_root=RUN/'predictions'
    order,verified=process_tasks(reg['scenes'],pred_root)
    lock=task_lock(pred_root,reg['roster'],order,verified,
                   'white_acceleration_cold_start_predictions_v1')
    lock['truth_opened']=False
    publish(pred_root/'predictions_frozen.json',lock)
    return {'status':'PREDICTIONS_FROZEN','tasks':len(verified),
            'terminal_counts':{status:sum(row['status']==status for row in verified)
                               for status in sorted({row['status'] for row in verified})},
            'prediction_lock_sha256':probe.file_sha(pred_root/'predictions_frozen.json')}


def recovered_state(result):
    if result['prediction'] and result['prediction']['state']=='candidate_only':
        return 'candidate'
    if not result['admission']['admitted']:
        return 'refused'
    if result['prediction'] and result['prediction']['diagnostics']['timed_out']:
        return 'solver_timeout'
    return 'undetermined'


def recover_predictions():
    """Lock completed public outputs after recovering a host-side scheduling failure."""
    reg=verify_contract(allow_host_replay_update=True)
    verify_smoke(reg)
    root=RUN/'predictions'
    require(root.is_dir() and (root/'execution_order.json').is_file()
            and not (root/'predictions_frozen.json').exists()
            and not (RUN/'scoring').exists(),
            'Recovery requires completed unscored outputs with no prediction lock')
    order=load(root/'execution_order.json')
    expected_order=[]
    for row in reg['scenes']:
        for arm in (ARMS if row['index']%2==0 else ARMS[::-1]):
            expected_order.append({'ordinal':len(expected_order)+1,'sid':row['opaque_id'],'arm':arm})
    require(order==expected_order,'Recovered prediction execution order differs from registration')
    output_hashes={}
    for item in order:
        folder=root/item['arm']/item['sid']
        require(folder.is_dir() and (folder/'payload/result.json').is_file()
                and (folder/'worker.log').is_file()
                and not (folder/'terminal.json').exists()
                and not (folder/'verified_commit.json').exists(),
                f'Worker completion inventory is partial: {item["arm"]}/{item["sid"]}')
        output_hashes[f'{item["arm"]}/{item["sid"]}']={
            'result_sha256':probe.file_sha(folder/'payload/result.json'),
            'worker_log_sha256':probe.file_sha(folder/'worker.log')}
    note_path=RUN/'recovery_validation.json'
    note={'kind':'post_prediction_host_validation_recovery_v1',
          'registration_sha256':probe.file_sha(RUN/'registration.json'),
          'registered_runner_sha256':reg['source_sha256'][HOST_RUNNER],
          'current_runner_sha256':probe.file_sha(ROOT/HOST_RUNNER),
          'reason':'The original launcher collected every completed worker before replaying results, so host receipt replay ran after the registered per-task wall clock. Worker outputs exist for all 64 tasks and the launcher emitted no failure terminals; exact per-task elapsed receipts were not persisted.',
          'worker_results':output_hashes,'tasks':len(order),
          'truth_opened':False,'scoring_started':False,
          'timing_disposition':'Exact worker and host-commit wall times are unavailable; do not claim timing-gate success.'}
    if note_path.exists():
        require(load(note_path)==note,'Existing recovery note differs; no overwrite')
    else:
        publish(note_path,note)
    reg=verify_contract()
    verified=[]
    for item in order:
        arm,sid=item['arm'],item['sid']
        folder=root/arm/sid
        result=load(folder/'payload/result.json')
        status=recovered_state(result)
        task={'arm':arm,'sid':sid,'result':result,'status':status,
              'terminal':{'opaque_id':sid,'arm':arm,'status':status,'returncode':None,
                          'process_wall_s':None,'verified_commit_wall_s':None,
                          'error':None,'payload_sha256':{'result.json':probe.file_sha(folder/'payload/result.json')}},
              'worker_log_sha256':probe.file_sha(folder/'worker.log'),'start':None}
        if (folder/'verified_commit.json').exists():
            task['terminal']=load(folder/'terminal.json')
            verified.append(validate_task(task,reg,root,commit=False))
        else:
            verified.append(validate_task(task,reg,root,commit=True,recovered=True))
    lock=task_lock(root,reg['roster'],order,verified,
                   'white_acceleration_cold_start_predictions_v1',probe.file_sha(note_path))
    lock['truth_opened']=False
    lock['timing_measurements_recovered']=False
    if not (root/'predictions_frozen.json').exists():
        publish(root/'predictions_frozen.json',lock)
    else:
        require(load(root/'predictions_frozen.json')==lock,'Existing prediction lock differs; no overwrite')
    replay=verify_predictions()
    return {'status':'PREDICTIONS_FROZEN_AFTER_HOST_VALIDATION_RECOVERY',
            'tasks':len(verified),'terminal_counts':replay['terminal_counts'],
            'timing_measurements_recovered':False,
            'prediction_lock_sha256':probe.file_sha(root/'predictions_frozen.json')}


def record_runner_update():
    reg=load(RUN/'registration.json')
    require(probe.file_sha(RUN/'registration.json')==load(RUN/'registration_lock.json')['registration_sha256'],
            'E2E registration changed')
    recovery=load(RUN/'recovery_validation.json')
    current=contract()
    expected=json.loads(json.dumps(reg))
    expected['source_sha256'][HOST_RUNNER]=current['source_sha256'][HOST_RUNNER]
    require(current==expected,'Runner update changed more than the post-prediction host scorer')
    for name,pinned in reg['source_sha256'].items():
        require(probe.file_sha(RUN/'app'/name)==pinned,
                f'Frozen source snapshot changed: {name}')
        if name!=HOST_RUNNER:
            require(probe.file_sha(ROOT/name)==pinned,
                    f'Non-runner registered source changed: {name}')
    pred_lock=RUN/'predictions/predictions_frozen.json'
    auth=RUN/'scoring/score_authorization.json'
    evaluation=RUN/'scoring/initial_evaluation.json'
    contacts=RUN/'scoring/label_access_initial'
    expected_contacts={f'{i:03}_{sid}.json' for i,sid in enumerate(reg['roster'],1)}
    require(pred_lock.is_file() and auth.is_file() and evaluation.is_file() and evaluation.stat().st_size==0
            and {p.name for p in contacts.glob('*.json')}==expected_contacts,
            'Scoring recovery state differs from the recorded failed serialization')
    update={'kind':'posthoc_host_runner_scoring_recovery_v1',
            'registration_sha256':probe.file_sha(RUN/'registration.json'),
            'registered_runner_sha256':reg['source_sha256'][HOST_RUNNER],
            'previous_runner_sha256':recovery['current_runner_sha256'],
            'current_runner_sha256':current['source_sha256'][HOST_RUNNER],
            'prediction_lock_sha256':probe.file_sha(pred_lock),
            'score_authorization_sha256':probe.file_sha(auth),
            'failed_evaluation_bytes':0,'existing_initial_contacts':len(expected_contacts),
            'purpose':'Make empty timing summaries JSON null and resume the already authorized posthoc scoring; prediction outputs and lock are unchanged.',
            'truth_usage':'scoring had already completed all registered label accesses before the first serialization failure.'}
    path=RUN/'runner_update_record.json'
    if path.exists(): require(load(path)==update,'Existing runner update record differs')
    else: publish(path,update)
    verify_contract()
    return {'status':'HOST_RUNNER_UPDATE_RECORDED',
            'runner_update_sha256':probe.file_sha(path),
            'prediction_lock_unchanged':probe.file_sha(pred_lock)==update['prediction_lock_sha256']}


def verify_predictions():
    reg=verify_contract()
    verify_smoke(reg)
    root=RUN/'predictions'
    lock=load(root/'predictions_frozen.json')
    require(lock['registration_sha256']==probe.file_sha(RUN/'registration.json')
            and lock['roster']==reg['roster'] and lock['arms']==list(ARMS)
            and lock['truth_opened'] is False
            and lock['execution_order_sha256']==probe.file_sha(root/'execution_order.json'),
            'Prediction lock differs from registration')
    recovery_path=RUN/'recovery_validation.json'
    recovery_sha=probe.file_sha(recovery_path) if recovery_path.is_file() else None
    require(lock.get('recovery_validation_sha256')==recovery_sha,
            'Prediction lock recovery provenance differs')
    current=task_lock(root,reg['roster'],lock['execution_order'],[],
                      'white_acceleration_cold_start_predictions_v1',recovery_sha)
    require(lock['scene_artifacts']==current['scene_artifacts'],
            'Prediction artifacts changed after lock')
    require(lock['public_observation_sha256']==current['public_observation_sha256'],
            'Paired cold-start frames differ from the lock')
    verified=[]
    for arm in ARMS:
        for sid in reg['roster']:
            folder=root/arm/sid
            terminal=load(folder/'terminal.json')
            expected=lock['scene_artifacts'][arm][sid]['artifacts']
            require(artifact_tree(folder)==expected,'Locked scene artifact digest differs')
            payload={p.name:probe.file_sha(p) for p in (folder/'payload').iterdir() if p.is_file()}
            require(payload==terminal['payload_sha256'],'Terminal payload hashes differ')
            result_path=folder/'payload/result.json'
            if (folder/'verified_commit.json').is_file():
                require(result_path.is_file(),'Verified worker result is missing')
                task={'arm':arm,'sid':sid,'result':load(result_path),'status':terminal['status'],
                      'terminal':terminal,'worker_log_sha256':probe.file_sha(folder/'worker.log'),
                      'start':0.0}
                replay=validate_task(task,reg,root,commit=False)
                verified.append(replay)
            else:
                require(terminal['status'] in ('worker_error','wall_timeout'),
                        f'Missing verified commit for a terminal result: {arm}/{sid}')
                task={'arm':arm,'sid':sid,'result':None,'status':terminal['status'],
                      'terminal':terminal,'worker_log_sha256':probe.file_sha(folder/'worker.log')}
                verified.append(validate_task(task,reg,root,commit=False))
    receipt={'status':'PREDICTION_LOCK_REPLAY_VERIFIED','registration_sha256':probe.file_sha(RUN/'registration.json'),
             'prediction_lock_sha256':probe.file_sha(root/'predictions_frozen.json'),
             'tasks':len(verified),'truth_opened':False,
             'terminal_counts':{status:sum(row['status']==status for row in verified)
                                for status in sorted({row['status'] for row in verified})}}
    verify_path=root/'verification.json'
    if not verify_path.exists(): publish(verify_path,receipt)
    else: require(load(verify_path)==receipt,'Prediction verification receipt changed')
    return receipt


def score_rows(*,record_contacts,phase):
    reg=verify_contract()
    verify_predictions()
    pred_root=RUN/'predictions'
    lock_sha=probe.file_sha(pred_root/'predictions_frozen.json')
    source_auth=load(SOURCE_RUN/'scoring/score_authorization.json')
    truth_files=source_auth['truth_files_sha256']
    expected_truth={f'private_truth/{sid}/{side}_truth.npz'
                    for sid in reg['roster'] for side in ('A','B')}
    require(set(truth_files)==expected_truth,'Pinned development truth inventory differs')
    auth_path=RUN/'scoring/score_authorization.json'
    if phase=='initial':
        auth={'kind':'white_acceleration_posthoc_development_score_authorization_v1',
              'registration_sha256':probe.file_sha(RUN/'registration.json'),
              'prediction_lock_sha256':lock_sha,
              'source_truth_manifest_sha256':probe.file_sha(SOURCE_RUN/'scoring/score_authorization.json'),
              'truth_files_sha256':truth_files,'truth_usage':'posthoc_development_only',
              'independent_performance_validation':False,'release_authorized':False}
        (RUN/'scoring').mkdir(mode=0o700,exist_ok=True)
        if auth_path.exists(): require(load(auth_path)==auth,'Existing scoring authorization differs')
        else: publish(auth_path,auth)
    else:
        auth=load(auth_path)
        require(auth['prediction_lock_sha256']==lock_sha
                and auth['registration_sha256']==probe.file_sha(RUN/'registration.json')
                and auth['truth_files_sha256']==truth_files,
                'Scoring authorization differs from locked predictions')
    auth_sha=probe.file_sha(auth_path)
    contacts=RUN/'scoring'/f'label_access_{phase}'
    if record_contacts:
        contacts.mkdir(mode=0o700,exist_ok=True)
        expected_names={f'{i:03}_{sid}.json' for i,sid in enumerate(reg['roster'],1)}
        require({p.name for p in contacts.iterdir()}<=expected_names,
                'Unexpected existing label-access contact')
    rows={arm:[] for arm in ARMS}
    original_data=metric.runner.DATA
    metric.runner.DATA=SOURCE_DATA
    try:
        for ordinal,scene in enumerate(reg['scenes'],1):
            sid=scene['opaque_id']
            require(probe.file_sha(pred_root/'predictions_frozen.json')==lock_sha
                    and probe.file_sha(auth_path)==auth_sha,
                    'Prediction lock or score authorization changed before label access')
            if record_contacts:
                contact={'phase':phase,'opaque_id':sid,'ordinal':ordinal,
                         'prediction_lock_sha256':lock_sha,'authorization_sha256':auth_sha,
                         'truth_files_sha256':{side:truth_files[f'private_truth/{sid}/{side}_truth.npz']
                                               for side in ('A','B')},
                         'purpose':'score_locked_posthoc_development_predictions'}
                contact_path=contacts/f'{ordinal:03}_{sid}.json'
                if contact_path.exists(): require(load(contact_path)==contact,'Existing label contact differs')
                else: publish(contact_path,contact)
            sequence=read_public_sequence(PUBLIC,sid)
            truth=metric._read_truth(sid,scene['n'],sequence,truth_files)
            for arm in ARMS:
                folder=pred_root/arm/sid
                terminal=load(folder/'terminal.json')
                result=None
                if (folder/'verified_commit.json').is_file():
                    commit=load(folder/'verified_commit.json')
                    result_path=folder/'payload/result.json'
                    require(commit['result_sha256']==probe.file_sha(result_path)
                            and commit['disposition']==terminal['status'],
                            f'Prediction commit differs before scoring: {arm}/{sid}')
                    result=load(result_path)
                score=metric.score_terminal(terminal,result,truth,metric.contract.PRIMARY_EXPOSURES)
                row={'opaque_id':sid,'n':scene['n'],'baseline_km':scene['baseline_km'],
                     'terminal':terminal['status'],'admitted':bool(result and result['admission']['admitted']),
                     'commit_wall_s':terminal['verified_commit_wall_s'],
                     'worker_peak_rss_kib':result['resources']['worker_peak_rss_kib'] if result else None,
                     'worker_phase_s':result['phase_s'] if result else None,
                     'score':score}
                if result:
                    row['tracking_sha256']=probe.file_sha(folder/'payload/result.json')
                    row['admission']=result['admission']
                rows[arm].append(row)
    finally:
        metric.runner.DATA=original_data
    require(probe.file_sha(pred_root/'predictions_frozen.json')==lock_sha
            and probe.file_sha(auth_path)==auth_sha,
            'Prediction lock or score authorization changed during scoring')
    summaries={}
    for arm in ARMS:
        selected=rows[arm]
        edges={key:sum(row['score']['edges'][key] for row in selected) for key in ('TP','FP','FN')}
        edge_den=edges['TP']+edges['FP']
        recall_den=edges['TP']+edges['FN']
        f1den=2*edges['TP']+edges['FP']+edges['FN']
        exact=sum(bool(row['score']['scene_exact']) for row in selected)
        times=[row['commit_wall_s'] for row in selected if row['commit_wall_s'] is not None]
        summaries[arm]={'families':len(selected),'scene_exact':exact,
                        'scene_exact_rate':exact/len(selected) if selected else None,
                        'candidate_outputs':sum(row['terminal']=='candidate' for row in selected),
                        'terminal_counts':{name:sum(row['terminal']==name for row in selected)
                                           for name in sorted({row['terminal'] for row in selected})},
                        'edges':{**edges,'precision':edges['TP']/edge_den if edge_den else None,
                                 'recall':edges['TP']/recall_den if recall_den else None,
                                 'f1':2*edges['TP']/f1den if f1den else None},
                        'admitted':sum(row['admitted'] for row in selected),
                        'median_commit_wall_s':float(np.median(times)) if times else None}
    control={row['opaque_id']:row for row in rows[ARMS[0]]}
    variant={row['opaque_id']:row for row in rows[ARMS[1]]}
    gained=[sid for sid in reg['roster'] if variant[sid]['score']['scene_exact']
            and not control[sid]['score']['scene_exact']]
    lost=[sid for sid in reg['roster'] if control[sid]['score']['scene_exact']
          and not variant[sid]['score']['scene_exact']]
    delta={key:summaries[ARMS[1]]['edges'][key]-summaries[ARMS[0]]['edges'][key]
           for key in ('TP','FP','FN')}
    evaluation={'kind':'white_acceleration_posthoc_development_evaluation_v1',
                'scope':'already_scored_synthetic_development_roster; posthoc_reanalysis',
                'independent_performance_validation':False,'new_samples':0,
                'operational_timing_status':('exact_elapsed_times_not_recoverable_from_host_runner_outputs'
                    if (RUN/'recovery_validation.json').is_file() else 'measured_from_verified_commit_receipts'),
                'post_prediction_runner_update_sha256':(probe.file_sha(RUN/'runner_update_record.json')
                    if (RUN/'runner_update_record.json').is_file() else None),
                'registration_sha256':probe.file_sha(RUN/'registration.json'),
                'prediction_lock_sha256':lock_sha,'authorization_sha256':auth_sha,
                'truth_usage':'posthoc_development_only',
                'arms':summaries,'paired':{'roster_size':len(reg['roster']),
                    'scene_exact_gained':gained,'scene_exact_lost':lost,
                    'scene_exact_net_change':len(gained)-len(lost),'edge_delta_variant_minus_control':delta,
                    'newly_admitted':[sid for sid in reg['roster']
                                      if not control[sid]['admitted'] and variant[sid]['admitted']],
                    'newly_refused':[sid for sid in reg['roster']
                                     if control[sid]['admitted'] and not variant[sid]['admitted']]},
                'rows':rows}
    return evaluation


def score_initial():
    path=RUN/'scoring/initial_evaluation.json'
    if path.exists():
        require(path.stat().st_size==0,'A nonempty evaluation already exists; do not overwrite')
        path.unlink()
    result=score_rows(record_contacts=True,phase='initial')
    publish(path,result)
    return {'status':'POSTHOC_DEVELOPMENT_SCORE_WRITTEN','evaluation_sha256':probe.file_sha(path)}


def verify_score():
    path=RUN/'scoring/initial_evaluation.json'
    auth_path=RUN/'scoring/score_authorization.json'
    auth=load(auth_path)
    replay=score_rows(record_contacts=False,phase='replay')
    require(replay==load(path),'Posthoc evaluation replay differs')
    contacts={p.name:probe.file_sha(p) for p in sorted((RUN/'scoring/label_access_initial').glob('*.json'))}
    roster=load(RUN/'registration.json')['roster']
    require(set(contacts)=={f'{i:03}_{sid}.json' for i,sid in enumerate(roster,1)},
            'Initial label-access contact inventory is incomplete')
    for ordinal,sid in enumerate(roster,1):
        contact=load(RUN/'scoring/label_access_initial'/f'{ordinal:03}_{sid}.json')
        require(contact['opaque_id']==sid and contact['ordinal']==ordinal
                and contact['prediction_lock_sha256']==auth['prediction_lock_sha256']
                and contact['authorization_sha256']==probe.file_sha(auth_path),
                f'Label-access record differs: {sid}')
    lock={'registration_sha256':probe.file_sha(RUN/'registration.json'),
          'prediction_lock_sha256':probe.file_sha(RUN/'predictions/predictions_frozen.json'),
          'authorization_sha256':probe.file_sha(auth_path),'contact_sha256':contacts,
          'evaluation_sha256':probe.file_sha(path),'replay_equal':True,
          'release_authorized':False}
    lock_path=RUN/'scoring/evaluation_lock.json'
    if not lock_path.exists(): publish(lock_path,lock)
    else: require(load(lock_path)==lock,'Evaluation lock differs on replay')
    return {'status':'POSTHOC_EVALUATION_REPLAY_VERIFIED',
            'evaluation_sha256':probe.file_sha(path),
            'evaluation_lock_sha256':probe.file_sha(lock_path),
            'replayed_equal':True}


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=('prepare','smoke','predict','recover-predictions','record-runner-update',
                                        'verify-predictions','score','verify-score'))
    step=parser.parse_args().step
    os.umask(0o077)
    if step=='prepare': result=prepare()
    elif step=='smoke': result=smoke()
    elif step=='predict': result=run_predictions()
    elif step=='recover-predictions': result=recover_predictions()
    elif step=='record-runner-update': result=record_runner_update()
    elif step=='verify-predictions': result=verify_predictions()
    elif step=='score': result=score_initial()
    else: result=verify_score()
    print(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True))


if __name__=='__main__': main()
