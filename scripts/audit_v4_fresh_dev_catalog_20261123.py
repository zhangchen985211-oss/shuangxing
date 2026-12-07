"""Check the known v4 family exclusion catalog, without sampling or opening payloads.

The public launcher mounts the exact pinned numerical snapshot plus two sealed
provenance files read-only. The isolated worker returns counts and commitments,
never the reserved IDs, random streams, or state vectors.
"""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/home/ps/anaconda3/envs/shuangxing/bin/python'
BUNDLE_ID = '20261120_v4_1_sealed_v1'
SEALED_ROOT = Path('data/.v4_1_sealed') / BUNDLE_ID
REG_PATH = Path('reports') / (BUNDLE_ID + '_registration.json')
REG_SHA = '819e3dce6f41b63952348251b0bfcf69478ef145597a9df657c6f5169dc6bde1'
RECEIPT_PATH = Path('reports/v4_1_sealed_generation_receipt_20261120.json')
RECEIPT_SHA = '1ea23b02d2aaeabe2067d419bd6fe6685ffe53c7d29e093be05c8458daf8415e'
PRIVATE_FILES = ('generation_qa.json', 'lineage.json')
OUTPUT = Path('runs/20261123_v4_fresh_dev_catalog_v1/catalog_preflight.json')
MEMORY = 2**31
THREADS = dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'), '1')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pinned(path, expected):
    require(path.is_file() and path.resolve() == path and path.stat().st_size <= 2**21,
            'Invalid declared catalog file')
    content = path.read_bytes()
    require(sha256(content).hexdigest() == expected, 'Catalog source or commitment differs')
    return content


def inspect_catalog():
    import design
    import numpy as np
    from threadpoolctl import threadpool_info
    import v4_1_batch as batch

    frozen, provenance = Path('/frozen'), Path('/provenance')
    require(all(os.statvfs(p).f_flag & os.ST_RDONLY for p in (frozen, provenance)), 'Inputs must be read-only')
    require({p.name for p in provenance.iterdir()} == set(PRIVATE_FILES) and
            all(not Path(p).exists() for p in ('/home/DATA', '/frozen/legacy/data', '/payload', '/input', '/solver')),
            'Only provenance and the numerical snapshot may be mounted')
    require(resource.getrlimit(resource.RLIMIT_AS) == (MEMORY, MEMORY) and
            {p['num_threads'] for p in threadpool_info()} == {1}, 'Unexpected worker limits')
    reg = json.loads(pinned(frozen / 'registration.json', REG_SHA))
    receipt = json.loads(pinned(frozen / 'sealed_public_receipt.json', RECEIPT_SHA))
    require(reg['batch_id'] == receipt['batch_id'] == BUNDLE_ID == batch.BATCH_ID and
            receipt['registration_sha256'] == REG_SHA and receipt['families'] == 60 and
            receipt['status'] == 'G1_SEALED_GENERATION_PASSED_NO_RELEASE_OR_SCORING' and
            np.__version__ == reg['numpy'] and design.fingerprint() == reg['legacy_generator_sha256'],
            'Wrong registered environment or sealed batch')
    dev = json.loads(pinned(frozen / 'metadata/dev.json', reg['worker_snapshot_sha256']['metadata/dev.json']))
    catalog = batch.reconstruct_catalog(
        design, json.loads(pinned(frozen / 'metadata/manifest.json', reg['worker_snapshot_sha256']['metadata/manifest.json'])),
        dev['legacy'], dev['development'],
        json.loads(pinned(frozen / 'metadata/full_dev_receipt.json', reg['worker_snapshot_sha256']['metadata/full_dev_receipt.json'])),
    )
    require(catalog.evidence == receipt['archive'] and len(catalog.rows) == 52, 'Historical replay differs')
    qa = json.loads(pinned(provenance / 'generation_qa.json', receipt['qa_sha256']))
    require(qa['status'] == 'GENERATION_QA_PASSED_PRIVATE_ONLY' and qa['families'] == 60 and
            qa['batch_id'] == BUNDLE_ID and qa['registration_sha256'] == REG_SHA and
            qa['anonymous_manifest_sha256'] == receipt['anonymous_manifest_sha256'], 'Wrong QA commitment')
    lineage = json.loads(pinned(provenance / 'lineage.json', qa['lineage_sha256']))
    require(lineage['coordinates'] == batch.COORDINATES and lineage['archive_evidence'] == catalog.evidence,
            'Incompatible coordinate system or archive')
    rows, batch_streams = lineage['rows'], lineage['batch_streams']
    role_counts = Counter((str(row['n']), row['role']) for row in rows)
    require(dict(role_counts) == {(n, role): count for n, roles in receipt['role_counts_per_n'].items()
                                  for role, count in roles.items()}, 'Registered strata or roles are incomplete')
    checks = batch.check_batch(catalog, rows, batch_streams)
    require(checks == lineage['checks'] == receipt['dedup'], 'Effective stream or orbit check differs')
    return {
        'status': 'KNOWN_CATALOG_REPLAY_OK_NO_NEW_FAMILIES',
        'scope': 'known source disjointness preflight, not a claim of statistical independence',
        'legacy_control_families': catalog.evidence['legacy_control_families'],
        'consumed_dev_families': catalog.evidence['consumed_dev_families'],
        'sealed_families': len(rows),
        'known_exclusion_families': len(catalog.rows) + len(rows),
        'sealed_role_counts_per_n': receipt['role_counts_per_n'],
        'sealed_against_old_family_pairs_replayed': checks['archive_family_comparisons'],
        'sealed_within_batch_family_pairs_replayed': checks['within_batch_family_comparisons'],
        'sealed_track_pairs_replayed': checks['single_track_comparisons'],
        'sealed_effective_streams_replayed': checks['new_effective_streams'],
        'sealed_orbit_thresholds': {'position_m': checks['position_m'], 'velocity_m_s': checks['velocity_m_s']},
        'source_commitments': {'registration_sha256': REG_SHA, 'public_receipt_sha256': RECEIPT_SHA,
                               'generator_sha256': reg['legacy_generator_sha256'],
                               'lineage_sha256': qa['lineage_sha256']},
        'unrecorded_history': 'unknown',
        'provenance_only_readonly': True,
        'official_frames_labels_scores_or_root_key_mounted': False,
        'new_samples_generated': False,
        'release_authorized': False,
        'scoring_authorized': False,
    }


def _cmd(snapshot, private_dir):
    cmd = ['/usr/bin/bwrap', '--die-with-parent', '--unshare-all', '--unshare-user', '--cap-drop', 'ALL', '--clearenv']
    for p in ('/usr', '/lib', '/lib64'):
        cmd += ['--ro-bind', p, p]
    cmd += ['--ro-bind', str(Path(sys.prefix).resolve()), '/runtime', '--ro-bind', str(snapshot), '/frozen',
            '--dir', '/provenance']
    for name in PRIVATE_FILES:
        path = private_dir / name
        st = path.lstat()
        require(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_mode & 0o077 == 0,
                'Invalid sealed provenance file')
        cmd += ['--ro-bind', str(path), '/provenance/' + name]
    cmd += ['--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp', '--remount-ro', '/', '--chdir', '/tmp']
    for k, v in {**THREADS, 'PYTHONPATH': '/frozen/scripts:/frozen/package:/frozen/legacy/src',
                 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}.items():
        cmd += ['--setenv', k, v]
    return cmd + ['/usr/bin/prlimit', f'--as={MEMORY}:{MEMORY}', '--', '/runtime/bin/python', '-B',
                  '/frozen/scripts/catalog_audit.py', '--worker']


def launch():
    require(sys.executable == PYTHON, 'Use the existing shuangxing environment')
    official = ROOT / SEALED_ROOT
    require(not (ROOT / OUTPUT).exists() and not (ROOT / OUTPUT.parent).exists(), 'Use a new preflight output directory')
    reg_bytes = pinned(ROOT / REG_PATH, REG_SHA)
    receipt = pinned(ROOT / RECEIPT_PATH, RECEIPT_SHA)
    reg = json.loads(reg_bytes)
    with TemporaryDirectory(prefix='v4-fresh-catalog-') as temp:
        snapshot = Path(temp)
        # The same immutable source bytes used for the sealed generation, but
        # copied into a private shadow that contains no payloads or solver.
        for name, expected in reg['worker_snapshot_sha256'].items():
            source = pinned(official / 'snapshot' / name, expected)
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source)
        (snapshot / 'registration.json').write_bytes(reg_bytes)
        (snapshot / 'sealed_public_receipt.json').write_bytes(receipt)
        script = Path(__file__).read_bytes()
        (snapshot / 'scripts/catalog_audit.py').write_bytes(script)
        process = subprocess.run(_cmd(snapshot, official / 'bundle/private'), capture_output=True, check=False, timeout=20)
        require(process.returncode == 0, 'Isolated catalog preflight failed (no private worker output relayed)')
        result = json.loads(process.stdout)
    require(result['status'] == 'KNOWN_CATALOG_REPLAY_OK_NO_NEW_FAMILIES' and
            result['known_exclusion_families'] == 112 and result['new_samples_generated'] is False,
            'Unexpected isolated catalog preflight result')
    result['audit_source_sha256'] = sha256(script).hexdigest()
    out = ROOT / OUTPUT
    out.parent.mkdir(mode=0o700)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        print(json.dumps(inspect_catalog(), sort_keys=True, allow_nan=False))
    elif not sys.argv[1:]:
        os.umask(0o077)
        launch()
    else:
        raise SystemExit('Unsupported mode')
