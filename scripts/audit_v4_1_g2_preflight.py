"""Validate one-scene view construction on consumed dev inputs, not on a formal solver."""

from pathlib import Path
import os
import re
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

from dualstar.io.v4_reader import PUBLIC_FILES, sequence_id
import run_v4_1_dev_preflight as view
import run_v4_1_full_dev as dev
import run_v4_1_sealed_batch as sealed
from v4_candidate_artifacts import ROOT, digest, load, require
from v4_f0_worker import namespace_ids


OUT = ROOT / 'reports/v4_1_g2_view_preflight_20261120.json'


def scene_view(public, sid, files):
    """Prove three pinned leaves before a single-scene mount; no role grant."""
    sid = sequence_id(sid)
    scene, data = public / sid, public / sid / 'algorithm_input'
    require(public.resolve() == public and scene.resolve() == scene and scene.is_dir()
            and data.resolve() == data and data.is_dir() and {p.name for p in scene.iterdir()} == {'algorithm_input'},
            'Unexpected single-scene view tree')
    require(set(files) == {f'{sid}/algorithm_input/{p}' for p in PUBLIC_FILES}
            and {p.name for p in data.iterdir()} == PUBLIC_FILES, 'Unexpected single-scene leaf set')
    for name in PUBLIC_FILES:
        path = data / name
        st = path.lstat()
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_dev == public.stat().st_dev,
                'Linked or non-regular solver input')
        expected = files[f'{sid}/algorithm_input/{name}']
        require(digest(path) == expected, 'Single-scene input digest mismatch')
    return scene


def anonymous_roster(manifest):
    groups = {}
    for rel, h in manifest.items():
        m = re.fullmatch(r'anonymous_stage/(S[0-9]{4})/algorithm_input/(A\.npz|B\.npz|camera\.json)', rel)
        require(m is not None and type(h) is str and re.fullmatch(r'[0-9a-f]{64}', h) is not None,
                'Malformed sealed anonymous manifest')
        groups.setdefault(m[1], set()).add(m[2])
    require(len(groups) == 60 and all(group == PUBLIC_FILES for group in groups.values()), 'Incomplete anonymous roster')
    return len(groups)


def g1_public_inventory():
    receipt = load(sealed.PUBLIC_RECEIPT)
    require(receipt == load(sealed.ATTEMPT / 'bundle_commit.json') and not (sealed.ATTEMPT / 'attempt_failed.json').exists()
            and receipt['status'] == 'G1_SEALED_GENERATION_PASSED_NO_RELEASE_OR_SCORING'
            and receipt['registration_sha256'] == digest(sealed.SPEC_LOCK) and receipt['generation_authorized'] is True
            and receipt['families'] == 60 and receipt['anonymous_files'] == 180
            and all(receipt[k] is False for k in sealed.batch.FLAGS)
            and receipt['role_counts_per_n'] == {str(n): dict.fromkeys(sealed.batch.ROLES, 10) for n in (6, 8)}, 'No eligible G1 commit')
    path = sealed.ATTEMPT / 'bundle/anonymous_manifest.json'
    sha = digest(path)
    require(sha == receipt['anonymous_manifest_sha256'], 'Anonymous manifest drifted')
    count = anonymous_roster(load(path))
    require(digest(path) == sha, 'Anonymous manifest changed during audit')
    return {'generation_receipt_sha256': digest(sealed.PUBLIC_RECEIPT), 'anonymous_manifest_sha256': sha,
            'known_scenes': count, 'anonymous_files': 3 * count, 'role_counts_per_n': receipt['role_counts_per_n']}


def probe_consumed_dev():
    reg = dev.require_registered()
    manifest, lock = dev.check_public(dev.RUN, reg)
    host = namespace_ids()
    with TemporaryDirectory(prefix='.v41-g2-probe-', dir=ROOT / 'data') as tmp:
        run = Path(tmp)
        cfg = run / 'job.json'
        sealed.dump(cfg, {'window': reg['development']['window'], 'address_space_bytes': view.AS_BYTES})
        events = []
        for index, sid in enumerate(dev.roster(reg)):
            path = dev.RUN / 'public'
            pins = {k: h for k, h in manifest['files'].items() if k.startswith(sid + '/')}
            source = scene_view(path, sid, pins)
            output = run / f'probe-{index}'
            output.mkdir(mode=0o700)
            argv = view._command(view.PROBE, view.PROBE_APP, cfg, output, scene=source)
            subprocess.run(argv, stdin=subprocess.DEVNULL, close_fds=True, timeout=20, check=True)
            require({p.name for p in output.iterdir()} == {'probe.json'}, 'Unexpected probe output')
            row = load(output / 'probe.json')
            view._check_probe(row, manifest['scenes'][sid], sid, host, digest(cfg))
            scene_view(path, sid, pins)
            events.append({'purpose': 'read_anonymous_dev_pixels_for_mount_contract', 'scene_ordinal': index,
                           'role': 'dev_only', 'worker_code_sha256': digest(ROOT / view.PROBE),
                           'probe_sha256': digest(output / 'probe.json'), 'same_locked_input_before_and_after': True,
                           'network_namespace_unshared': True, 'private_and_other_scene_not_mounted': True})
    return {'dev_public_lock_sha256': lock, 'n_dev_views': len(events), 'audit_events': events}


def main():
    require(len(sys.argv) == 1 and sys.executable == sealed.PYTHON, 'Use the existing shuangxing environment')
    os.umask(0o077)
    require(not OUT.exists() and not OUT.is_symlink(), 'G2 preflight receipt exists')
    known = g1_public_inventory()
    dev_summary = probe_consumed_dev()
    require(g1_public_inventory() == known and dev_summary['n_dev_views'] == 2, 'G2 evidence changed during the probe')
    sealed.dump(OUT, {'status': 'G2_VIEW_PREFLIGHT_PASSED_NO_FORMAL_GRANT', **known, **dev_summary,
                      'source_sha256': digest(Path(__file__).resolve()), 'formal_inputs_mounted_or_read_by_solver': False,
                      'formal_truth_read_for_scoring': False, 'unconfined_same_uid_isolation_claimed': False,
                      'eligible_for_automatic_score': False, 'release_authorized': False, 'scoring_authorized': False})
    print('G2 intake: 60 anonymous manifest entries; two previously-used views passed actual one-scene mount checks. No formal grant.')


if __name__ == '__main__':
    main()
