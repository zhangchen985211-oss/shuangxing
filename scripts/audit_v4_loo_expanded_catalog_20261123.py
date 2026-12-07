"""Recheck 124 recorded family exclusions without rendering or reading payloads."""

from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

import audit_v4_fresh_dev_catalog_20261123 as archive
import run_v4_fresh_dev_batch_20261123 as first


APP = 'scripts/audit_v4_loo_expanded_catalog_20261123.py'
OUTPUT = Path('runs/20261123_v4_loo_expanded_catalog_v1/catalog_preflight.json')
FIRST_ROOT = Path('runs') / first.BATCH
FIRST_DATA = Path('data/v4_fresh_dev') / first.BATCH
FIRST_REG_SHA = '30b690ff4f64729b6115cd95abf30457e21500a2730b3f0b7adc6fd361abde79'
FIRST_RECEIPT_SHA = '1bbfcdf0106fb6b0998f2bac27ab377a57677dc1df398e305aaa0df5e37ce63c'
FIRST_META = Path('/previous_provenance')
FILES = ('generation_qa.json', 'lineage.json')
SOURCE_FILES = (
    'catalog_preflight.json', 'registration.json', 'sealed_public_receipt.json',
    'legacy/src/design.py', 'legacy/src/generate.py', 'legacy/src/legacy_geometry.py', 'legacy/src/orbit_core.py',
    'metadata/dev.json', 'metadata/full_dev_receipt.json', 'metadata/manifest.json',
    'scripts/v4_1_batch.py', 'scripts/v4_1_dev_family.py', 'scripts/v4_1_full_dev_lineage.py',
    'scripts/v4_1_g1_rendering.py', 'scripts/v4_1_g1_sampling.py', 'scripts/v4_candidate_artifacts.py',
    first.AUDIT_MODULE, first.APP,
)
STATUS = 'EXPANDED_KNOWN_CATALOG_REPLAY_OK_NO_NEW_FAMILIES'
require = archive.require


def _extend(known, lineage, expected_checks):
    from v4_1_batch import Catalog, COORDINATES

    require(lineage['batch_id'] == first.BATCH and lineage['namespace'] == first.NAMESPACE
            and lineage['coordinates'] == COORDINATES, 'Wrong development provenance')
    rows, id_seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    checks = first._check_plan(known, rows, id_seed)
    require(checks == lineage['checks'] == expected_checks and checks['known_families'] == 112
            and checks['new_families'] == 12, 'Recorded exclusion checks differ on replay')
    ids = known.reserved_ids | {r['opaque_id'] for r in rows}
    seeds = (*known.seeds, id_seed, *(r['seeds'][domain] for r in rows for domain in first.DOMAINS))
    return Catalog(known.rows + rows, ids, seeds, known.forbidden_root_values, {}), checks


def _first_bindings(snapshot):
    reg = json.loads(archive.pinned(snapshot / 'previous_registration.json', FIRST_REG_SHA))
    receipt = json.loads(archive.pinned(snapshot / 'previous_receipt.json', FIRST_RECEIPT_SHA))
    require(reg['contract'] == first.contract() and receipt['status'] == first.STATUS
            and receipt['batch_id'] == first.BATCH and receipt['registration_sha256'] == FIRST_REG_SHA
            and receipt['families'] == 12 and receipt['frames'] == 1464
            and receipt['data_path'] == FIRST_DATA.as_posix()
            and receipt['formal_payload_scores_or_key_mounted'] is False
            and all(receipt[k] is False for k in first.FLAGS), 'Wrong source generation receipt')
    return reg, receipt


def _catalog(previous=FIRST_META):
    import design
    import numpy as np

    require(os.statvfs(previous).f_flag & os.ST_RDONLY and {p.name for p in previous.iterdir()} == set(FILES),
            'Previous batch metadata mount differs')
    reg, receipt = _first_bindings(first.FROZEN)
    require(np.__version__ == reg['numpy'], 'Previous development runtime differs')
    for name in SOURCE_FILES:
        archive.pinned(first.FROZEN / name, reg['frozen_sha256'][name])
    qa = json.loads(archive.pinned(previous / 'generation_qa.json', receipt['generation_qa_sha256']))
    bindings = ('registration_sha256', 'frames', 'lineage_sha256', 'anonymous_manifest_sha256', *first.FLAGS)
    require(all(qa[k] == receipt[k] for k in bindings), 'Previous QA provenance differs')
    lineage = json.loads(archive.pinned(previous / 'lineage.json', receipt['lineage_sha256']))
    known = first._known_catalog(design)
    expanded, checks = _extend(known, lineage, receipt['dedup'])
    require(len(expanded.rows) == 124 and len(expanded.reserved_ids) == len(known.reserved_ids) + 12
            and len(expanded.seeds) == len(known.seeds) + 85, 'Incomplete exclusion catalog')
    return expanded, checks


def _worker():
    require(all(not Path(p).exists() for p in ('/stage', '/input', '/payload', '/home/DATA', '/solver')),
            'Unexpected preflight mount')
    catalog, checks = _catalog()
    return {
        'status': STATUS, 'scope': 'deduplication against recorded sources only',
        'previous_known_families': checks['known_families'], 'added_consumed_development_families': checks['new_families'],
        'known_exclusion_families': len(catalog.rows), 'reserved_id_entries': len(catalog.reserved_ids),
        'reserved_stream_entries': len(catalog.seeds), 'first_development_dedup_replay': checks,
        'source_commitments': {'first_catalog_preflight_sha256': first.PREFLIGHT_SHA,
                               'first_development_registration_sha256': FIRST_REG_SHA,
                               'first_development_generation_receipt_sha256': FIRST_RECEIPT_SHA},
        'prior_batch_root_keys_mounted': False, 'frames_labels_or_scores_mounted': False,
        'unrecorded_history': 'unknown', 'new_samples_generated': False, **first.FLAGS,
    }


def _command(snapshot, previous):
    official = archive.ROOT / archive.SEALED_ROOT / 'bundle/private'
    cmd = archive._cmd(snapshot, official)
    mount = ['--dir', str(FIRST_META)]
    for name in FILES:
        src = previous / name
        st = src.lstat()
        require(src.resolve() == src and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_mode & 0o077 == 0,
                'Invalid previous batch metadata file')
        mount += ['--ro-bind', str(src), str(FIRST_META / name)]
    insert_at = cmd.index('--remount-ro')
    return cmd[:insert_at] + mount + cmd[insert_at:-2] + ['/frozen/' + APP, '--worker']


def _audit():
    require(sys.executable == archive.PYTHON, 'Use the existing shuangxing environment')
    root = archive.ROOT
    upstream = root / FIRST_ROOT
    script = (root / APP).read_bytes()
    with TemporaryDirectory(prefix='v4-expanded-catalog-') as temp:
        snapshot = Path(temp)
        (snapshot / 'previous_registration.json').write_bytes(archive.pinned(upstream / 'registration.json', FIRST_REG_SHA))
        (snapshot / 'previous_receipt.json').write_bytes(archive.pinned(upstream / 'generation_receipt.json', FIRST_RECEIPT_SHA))
        reg, _ = _first_bindings(snapshot)
        for name in SOURCE_FILES:
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.pinned(upstream / 'source_snapshot' / name, reg['frozen_sha256'][name]))
        (snapshot / APP).write_bytes(script)
        proc = subprocess.run(_command(snapshot, root / FIRST_DATA / 'private'),
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=30, check=False)
        require(proc.returncode == 0, 'Isolated catalog replay failed (private worker output withheld)')
        result = json.loads(proc.stdout)
    require(result['status'] == STATUS and result['known_exclusion_families'] == 124
            and result['new_samples_generated'] is False, 'Unexpected expanded catalog result')
    return first._bytes({**result, 'audit_source_sha256': sha256(script).hexdigest()})


def main(args):
    os.umask(0o077)
    if args == ['--worker']:
        sys.stdout.buffer.write(first._bytes(_worker()))
    elif args in (['write'], ['verify']):
        output = archive.ROOT / OUTPUT
        data = _audit()
        if args == ['write']:
            output.parent.mkdir(mode=0o700)
            first._create(output, data)
        else:
            require(output.read_bytes() == data, 'Expanded catalog receipt differs on replay')
        print(f'{STATUS}: 124 recorded families, sha256={sha256(data).hexdigest()}')
    else:
        raise SystemExit('Usage: audit_v4_loo_expanded_catalog_20261123.py {write,verify}')


if __name__ == '__main__':
    main(sys.argv[1:])
