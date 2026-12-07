"""The new F0 candidate must exactly reproduce locked, previously-used DEV outputs."""

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import time

from audit_v4_1_g2_preflight import scene_view
import run_v4_1_dev_preflight as view
import run_v4_1_full_dev as dev
from run_v4_1_sealed_batch import dump, sync_dir
from v4_candidate_artifacts import ROOT, digest, load, require
from v4_f0_worker import namespace_ids


NAME = 'shuangxing_v41_dev_exact_f0_replay_20261120'
ID = '20261120_v4_1_dev_exact_f0_replay_v1'
RUN = ROOT / 'runs' / ID
OUTPUT = ROOT / 'reports' / f'{ID}_receipt.json'
BENCH = ROOT / 'reports/20261120_v4_1_dev_f0_background_v1_receipt.json'
WORKER = 'scripts/v4_1_dev_exact_f0_worker.py'
EXTRA = (WORKER, 'dualstar_assoc/dualstar/f0_exact.py', 'dualstar_assoc/dualstar/f0_background_exact.py')
APP = (*dev.APP, *EXTRA)


def prediction_without_clock(prediction):
    if prediction is None:
        return None
    result = deepcopy(prediction)
    del result['elapsed_s']
    del result['diagnostics']['rank_wall_s']
    return result


def compare(result, baseline):
    require(all(result[k] == baseline[k] for k in ('opaque_id', 'job_sha256', 'arrays', 'tracking', 'admission')),
            'Original inputs, F0 peaks, tracks or admission differ')
    require(prediction_without_clock(result['prediction']) == prediction_without_clock(baseline['prediction']),
            'Candidate output changed beyond timing')


def isolation(sid, iso, host):
    added = {f'/app/{x}' for x in EXTRA}
    extra_mounts = [(p, opt) for p, opt in iso['mounts'] if p in added]
    require(len(extra_mounts) == len(added) and {p for p, _ in extra_mounts} == added
            and all('ro' in opt.split(',') and 'rw' not in opt.split(',') for _, opt in extra_mounts), 'Read-only backend source mounts differ')
    dev.check_isolation(sid, {**iso, 'mounts': [(p, opt) for p, opt in iso['mounts'] if p not in added]}, host)


def main():
    require(len(sys.argv) == 1 and os.environ.get('STY', '').endswith('.' + NAME) and Path(sys.prefix).name == 'shuangxing',
            'Use the dedicated DEV screen and shuangxing environment')
    os.umask(0o077)
    require(not OUTPUT.exists() and not OUTPUT.is_symlink(), 'Existing replay receipt')
    bench = load(BENCH)
    require(bench['status'] == 'DEV_MEDIAN_COMPONENT_EXACT_NO_METHOD_FREEZE' and bench['exact_frames'] == 68
            and bench['formal_payload_read'] is False, 'No applicable bench receipt')
    bench_reg = BENCH.with_name(BENCH.name.replace('_receipt.json', '_registration.json'))
    require(bench['registration_sha256'] == digest(bench_reg)
            and load(bench_reg)['files_sha256'][EXTRA[-1]] == digest(ROOT / EXTRA[-1]), 'Median source differs from the benchmark')
    reg = dev.require_registered()
    m, lock, previous = dev.verify_predictions(dev.RUN, reg)  # No truth or scores.
    require(len(previous) == 2 and all(term['status'] == 'solved' and pred is not None for term, pred in previous), 'Need both frozen DEV candidates')
    RUN.mkdir(mode=0o700)
    sync_dir(RUN.parent)
    host = namespace_ids()
    job = dev.RUN / 'cold_job.json'
    registered = {k: digest(ROOT / k) for k in (*dict.fromkeys(APP), Path(__file__).relative_to(ROOT).as_posix(),
                                               'scripts/audit_v4_1_g2_preflight.py')}
    dump(RUN / 'registration.json', {'id': ID, 'scope': 'old_dev_public_only_no_scoring',
                                    'benchmark_sha256': digest(BENCH), 'prior_prediction_lock_sha256': lock,
                                    'frozen_dev_job_sha256': digest(job), 'sources_sha256': registered, 'wall_budget_s': dev.BUDGET_S,
                                    'candidate_only': True, 'thresholds_unchanged': True, 'public_release': False})
    rows = []
    public = dev.RUN / 'public'
    try:
        for i, (sid, (term, prior)) in enumerate(zip(dev.roster(reg), previous, strict=True)):
            out = RUN / f'dev-{i}'
            out.mkdir(mode=0o700)
            pins = {k: h for k, h in m['files'].items() if k.startswith(sid + '/')}
            source = scene_view(public, sid, pins)
            payload = out / 'payload'
            payload.mkdir(mode=0o700)
            cmd = view._command(WORKER, APP, job, payload, scene=source)
            with (out / 'worker.log').open('xb') as log:
                t0 = time.monotonic()
                deadline = t0 + dev.BUDGET_S
                subprocess.run([*cmd, str(deadline)], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               timeout=max(0., deadline-time.monotonic()), check=True)
            result_path = payload / 'result.json'
            require({p.name for p in payload.iterdir()} == {'result.json'}, 'Incomplete worker output')
            result = load(result_path)
            isolation(sid, result['isolation'], host)
            resources = result['resources']
            require(resources['address_space_limits'] == [2**31]*2 and resources['opencv_threads'] == 1
                    and set(resources['library_threads']) == {1}, 'Candidate runtime exceeds frozen limits')
            compare(result, prior)
            scene_view(public, sid, pins)
            dump(out / 'validated_candidate.json', {'result_sha256': digest(result_path), 'same_non_timing_output': True})
            wall = time.monotonic() - t0
            require(wall < dev.BUDGET_S, 'DEV candidate verification missed deadline')
            row = {'dev_ordinal': i, 'reference_end_to_end_s': term['validated_commit_wall_s'],
                   'end_to_end_s': wall, 'reference_f0_s': prior['phase_s']['f0'], 'new_f0_s': result['phase_s']['f0'],
                   'peaks_tracks_admission_and_candidate_unchanged': True}
            rows.append(row)
            dump(out / 'terminal.json', {'status': 'DEV_REPLAY_MATCHED_ON_TIME', **row})
            print(f'{i+1}/2 developer replay: identical non-timing output, {wall:.3f}s end-to-end', flush=True)
        require(digest(dev.RUN / dev.LOCK) == lock and all(digest(ROOT / k) == h for k, h in registered.items()), 'Baseline or candidate drift during replay')
        dump(OUTPUT, {'status': 'EXACT_F0_END_TO_END_DEV_MATCH_NO_FORMAL_GRANT', 'scenes': len(rows), 'rows': rows,
                      'registration_sha256': digest(RUN / 'registration.json'), 'screen': os.environ['STY'], 'budget_s': dev.BUDGET_S,
                      'formal_payload_read': False, 'dev_truth_or_scores_read': False, 'release_authorized': False, 'scoring_authorized': False})
    except BaseException:
        dump(RUN / 'failed.json', {'status': 'DEV_REPLAY_STOPPED', 'completed_scenes': len(rows), 'eligible_for_formal_score': False})
        raise


if __name__ == '__main__':
    main()
