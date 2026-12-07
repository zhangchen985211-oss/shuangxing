"""Replay 156 recorded family exclusions for C/U without generating a batch."""

from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

if __name__ == '__main__':
    sys.dont_write_bytecode = True

import audit_v4_loo_expanded_catalog_20261123 as expanded


archive, first, require = expanded.archive, expanded.first, expanded.require
APP = 'scripts/audit_v4_cu_fresh_dev_catalog_20261124.py'
BATCH = '20261124_v4_fresh_dev_cl_v1'
CL_APP = 'scripts/run_v4_fresh_dev_batch_cl_20261124.py'
CL_DATA = Path('data/v4_fresh_dev') / BATCH
CL_REG_SHA = 'e30730f767543971cba40a6739338cecc516d5c31629bd970474860fef880e07'
CL_RECEIPT_SHA = '6e5b4e73f4b30da174f21420418e5ada73d5ebfd1533982cf38995468e20557c'
OUTPUT = Path('runs/20261124_v4_cu_catalog_v1/catalog_preflight.json')
STATUS = 'CU_KNOWN_CATALOG_REPLAY_OK_NO_NEW_FAMILIES'
FROZEN = Path('/frozen')
CL_META = Path('/consumed_provenance')
REPLAY_FILES = (*expanded.SOURCE_FILES, expanded.APP, CL_APP, 'expanded_catalog_preflight.json',
                'previous_registration.json', 'previous_receipt.json')
CL_REG = 'fresh_registration.json'
CL_RECEIPT = 'consumed_receipt.json'


def _snapshot_sources(source, snapshot, hashes):
    # Verify the full registered snapshot, but expose only the replay dependencies.
    require(set(REPLAY_FILES) <= hashes.keys(), 'Registered source snapshot is incomplete')
    for name, expected in hashes.items():
        content = archive.pinned(source / name, expected)
        if name in REPLAY_FILES:
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)


def _read_lineage(private, receipt):
    require(os.statvfs(private).f_flag & os.ST_RDONLY
            and {p.name for p in private.iterdir()} == set(expanded.FILES),
            'Consumed batch provenance mount differs')
    qa = json.loads(archive.pinned(private / 'generation_qa.json', receipt['generation_qa_sha256']))
    bindings = ('registration_sha256', 'frames', 'lineage_sha256', 'anonymous_manifest_sha256',
                *first.FLAGS)
    require(all(qa[k] == receipt[k] for k in bindings), 'Consumed batch QA provenance differs')
    return json.loads(archive.pinned(private / 'lineage.json', receipt['lineage_sha256']))


def _extend(known, lineage, expected_checks, cl):
    from v4_1_batch import Catalog, COORDINATES

    require(lineage['batch_id'] == BATCH == cl.BATCH and lineage['namespace'] == cl.NAMESPACE
            and lineage['coordinates'] == COORDINATES, 'Wrong consumed development provenance')
    rows, id_seed = tuple(lineage['rows']), lineage['opaque_id_seed']
    checks = cl._check_plan(known, rows, id_seed)
    require(checks == lineage['checks'] == expected_checks and checks['known_families'] == 124
            and checks['new_families'] == 32, 'Consumed development exclusion checks differ on replay')
    ids = known.reserved_ids | {r['opaque_id'] for r in rows}
    seeds = (*known.seeds, id_seed, *(r['seeds'][domain] for r in rows for domain in cl.DOMAINS))
    require(len(known.rows) + len(rows) == 156 and len(ids) == len(known.reserved_ids) + 32
            and len(seeds) == len(known.seeds) + 225, 'Incomplete C/U exclusion catalog')
    return Catalog(known.rows + rows, ids, seeds, known.forbidden_root_values, {}), checks


def _catalog():
    require(os.statvfs(FROZEN).f_flag & os.ST_RDONLY
            and all(not Path(p).exists() for p in ('/stage', '/input', '/payload', '/home/DATA',
                                                  '/solver', '/private_truth', '/scores')),
            'Unexpected catalog worker mount')
    reg = json.loads(archive.pinned(FROZEN / CL_REG, CL_REG_SHA))
    receipt = json.loads(archive.pinned(FROZEN / CL_RECEIPT, CL_RECEIPT_SHA))
    for name in REPLAY_FILES:
        archive.pinned(FROZEN / name, reg['frozen_sha256'][name])

    import design
    import numpy as np
    import run_v4_fresh_dev_batch_cl_20261124 as cl

    require(reg['contract'] == cl.contract() and reg['numpy'] == np.__version__ and reg['python'] == sys.version
            and reg['formal_payload_scores_or_key_mounted'] is False
            and receipt['status'] == cl.STATUS and receipt['batch_id'] == BATCH
            and receipt['registration_sha256'] == CL_REG_SHA and receipt['data_path'] == CL_DATA.as_posix()
            and receipt['families'] == 32 and receipt['frames'] == 3904
            and receipt['formal_payload_scores_or_key_mounted'] is False
            and all(receipt[k] is False for k in cl.FLAGS), 'Wrong consumed development registration or receipt')
    lineage = _read_lineage(CL_META, receipt)
    # This also replays the sealed and 12-family checks against the 124-family commitment.
    return _extend(cl._known_catalog(design), lineage, receipt['dedup'], cl)


def _worker():
    catalog, checks = _catalog()
    return {'known_exclusion_families': len(catalog.rows), 'reserved_id_entries': len(catalog.reserved_ids),
            'reserved_stream_entries': len(catalog.seeds), 'consumed_development_dedup_replay': checks}


def _command(snapshot, private):
    cmd = expanded._command(snapshot, archive.ROOT / expanded.FIRST_DATA / 'private')
    mount = ['--dir', str(CL_META)]
    for name in expanded.FILES:
        src = private / name
        st = src.lstat()
        require(src.resolve() == src and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_mode & 0o077 == 0,
                'Invalid consumed batch provenance file')
        mount += ['--ro-bind', str(src), str(CL_META / name)]
    insert_at = cmd.index('--remount-ro')
    return cmd[:insert_at] + mount + cmd[insert_at:-2] + [f'/frozen/{APP}', '--worker']


def _audit():
    require(sys.executable == archive.PYTHON, 'Use the existing shuangxing environment')
    root = archive.ROOT
    upstream = root / 'runs' / BATCH
    source = upstream / 'source_snapshot'
    reg_bytes = archive.pinned(upstream / 'registration.json', CL_REG_SHA)
    receipt_bytes = archive.pinned(upstream / 'generation_receipt.json', CL_RECEIPT_SHA)
    archive.pinned(source / CL_REG, CL_REG_SHA)
    hashes = json.loads(reg_bytes)['frozen_sha256']
    receipt = json.loads(receipt_bytes)
    script = (root / APP).read_bytes()
    with TemporaryDirectory(prefix='v4-cu-catalog-') as temp:
        snapshot = Path(temp)
        _snapshot_sources(source, snapshot, hashes)
        (snapshot / CL_REG).write_bytes(reg_bytes)
        (snapshot / CL_RECEIPT).write_bytes(receipt_bytes)
        (snapshot / APP).write_bytes(script)
        previous = json.loads((snapshot / 'expanded_catalog_preflight.json').read_bytes())
        proc = subprocess.run(_command(snapshot, root / CL_DATA / 'private'), stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=45, check=False)
        require(proc.returncode == 0, 'Isolated C/U catalog replay failed (private worker output withheld)')
        try:
            result = json.loads(proc.stdout)
        except (ValueError, UnicodeError):
            raise ValueError('Invalid isolated C/U catalog result') from None
    expected = {'known_exclusion_families': 156, 'reserved_id_entries': previous['reserved_id_entries'] + 32,
                'reserved_stream_entries': previous['reserved_stream_entries'] + 225,
                'consumed_development_dedup_replay': receipt['dedup']}
    require(result == expected, 'Unexpected isolated C/U catalog result')
    return first._bytes({
        **expected, 'status': STATUS, 'scope': 'deduplication against recorded sources only',
        'previous_known_families': 124, 'added_consumed_development_families': 32,
        'first_development_dedup_replay': previous['first_development_dedup_replay'],
        'source_commitments': {**previous['source_commitments'],
                               'expanded_catalog_preflight_sha256': hashes['expanded_catalog_preflight.json'],
                               'consumed_development_registration_sha256': CL_REG_SHA,
                               'consumed_development_generation_receipt_sha256': CL_RECEIPT_SHA,
                               'consumed_development_generation_qa_sha256': receipt['generation_qa_sha256'],
                               'consumed_development_lineage_sha256': receipt['lineage_sha256']},
        'upstream_source_snapshot_sha256': hashes, 'audit_source_sha256': sha256(script).hexdigest(),
        'prior_batch_root_keys_mounted': False, 'frames_labels_or_scores_mounted': False,
        'unrecorded_history': 'unknown', 'new_samples_generated': False, **first.FLAGS,
    })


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
            st = output.lstat()
            require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, 'Invalid C/U catalog receipt')
            archive.pinned(output, sha256(data).hexdigest())
        print(f'{STATUS}: 156 recorded families, new samples=0, sha256={sha256(data).hexdigest()}')
    else:
        raise SystemExit('Usage: audit_v4_cu_fresh_dev_catalog_20261124.py {write,verify}')


if __name__ == '__main__':
    main(sys.argv[1:])
