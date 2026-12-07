"""Isolated producer and read-only bundle verifier. No method or scoring path."""

import os
from pathlib import Path
import resource
import secrets
import stat
import sys
import time

import design  # Frozen numerical sources only, mounted by the launcher.
import numpy as np
from threadpoolctl import threadpool_info

import v4_1_batch as batch
from v4_1_g1_entry import _camera_doc, _check_staging, _write_anonymous, _write_private
from v4_1_g1_entry_qa import check_fixture_scene
from v4_1_g1_rendering import CONTROL_TIMES, render_control_camera
from v4_candidate_artifacts import digest, load, require


FROZEN = Path('/frozen')
STAGE = Path('/stage')
EVENTS = Path('/events')
SIDES = ('A', 'B')
MEMORY = 2**31
FILE_LIMIT = 64 * 2**20
ATTEMPT_LIMIT = 8 * 2**30
DISK_RUN_FLOOR = 10 * 2**30


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def create(path, data):
    with path.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    sync_dir(path.parent)


def record(path, value):
    create(path, batch.json_bytes(value))
    return digest(path)


def ensure_private_tree(root):
    for p in (root, *root.rglob('*')):
        st = p.lstat()
        require((stat.S_ISDIR(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink == 1))
                and (st.st_mode & 0o077) == 0 and st.st_dev == root.stat().st_dev, 'Invalid file in the private tree')


def inputs():
    limits = resource.getrlimit(resource.RLIMIT_AS), resource.getrlimit(resource.RLIMIT_FSIZE)
    pools = [p['num_threads'] for p in threadpool_info()]
    require(limits == ((MEMORY, MEMORY), (FILE_LIMIT, FILE_LIMIT)) and bool(pools) and set(pools) == {1},
            'Production runtime does not match the frozen limits')
    require(all(not Path(p).exists() for p in ('/home/DATA', '/legacy/data', '/input', '/solver')), 'Unexpected host or solver mount')
    require(bool(os.statvfs(FROZEN).f_flag & os.ST_RDONLY), 'Source inputs must be mounted read-only')
    reg = load(FROZEN / 'registration.json')
    require(reg['batch_id'] == batch.BATCH_ID and reg['n_families'] == len(batch.SLOTS) and reg['no_replacement'] is True
            and reg['numpy'] == np.__version__ and reg['budget']['nominal_payload_budget_bytes'] == ATTEMPT_LIMIT
            and reg['budget']['minimum_free_while_running_bytes'] == DISK_RUN_FLOOR
            and all(reg[k] is False for k in batch.FLAGS), 'Unexpected batch registration')
    for name, expected in reg['worker_snapshot_sha256'].items():
        p = FROZEN / name
        require(p.resolve() == p and digest(p) == expected, 'Frozen worker snapshot changed')
    require(design.fingerprint() == reg['legacy_generator_sha256'], 'Frozen legacy inputs differ')
    dev = load(FROZEN / 'metadata/dev.json')
    catalog = batch.reconstruct_catalog(design, load(FROZEN / 'metadata/manifest.json'), dev['legacy'], dev['development'],
                                        load(FROZEN / 'metadata/full_dev_receipt.json'))
    require(len(catalog.rows) == 52, 'Archive coverage differs from the versioned intake')
    return reg, catalog


def require_pre_seed(reg, catalog):
    path = Path('/approval.json')
    require(bool(os.statvfs(path).f_flag & os.ST_RDONLY), 'Pre-seed receipt must be read-only')
    receipt = load(path)
    require(receipt['generation_authorized'] is True and receipt['human_signoff_claimed'] is False
            and all(receipt[k] is False for k in batch.FLAGS) and receipt['catalog'] == catalog.evidence
            and receipt['registration_sha256'] == digest(FROZEN / 'registration.json')
            and receipt['project_disk']['allocation_probe_bytes'] == reg['budget']['nominal_payload_budget_bytes'],
            'Pre-seed receipt does not match this run')


def make_plan(catalog, seed, assignments, split_sha):
    jobs, streams = batch.proposals(design, catalog, seed, assignments, split_sha)
    rows = [row for row, _ in jobs]
    checks = batch.check_batch(catalog, rows, streams)
    return jobs, {'coordinates': batch.COORDINATES, 'archive_evidence': catalog.evidence, 'batch_streams': streams,
                  'rows': rows, 'checks': checks}


def generate(reg, catalog):
    require(STAGE.is_dir() and not any(STAGE.iterdir()) and EVENTS.is_dir() and not any(EVENTS.iterdir())
            and STAGE.stat().st_dev == EVENTS.stat().st_dev and bool(os.statvfs(STAGE).f_flag & os.ST_RDONLY) is False,
            'Attempt is not new and writable on one device; no redraw or overwrite')

    def event(index, kind, **data):
        return record(EVENTS / f'{index:04d}.json', {'event': kind, **data})

    start = time.monotonic()
    registration_sha = digest(FROZEN / 'registration.json')
    event(0, 'ARCHIVE_AND_RUNTIME_VERIFIED', registration_sha256=registration_sha, archive_sha256=batch.commitment(catalog.evidence))
    # No write access to old sources or old datasets. No solver is invoked.
    private = STAGE / 'private'
    private.mkdir(mode=0o700)
    sync_dir(STAGE)
    seed = secrets.token_bytes(32)
    create(private / 'root_key.bin', seed)
    assignments = batch.plan_split(seed)
    split_sha = record(private / 'split.json', assignments)
    event(1, 'ENTROPY_AND_SPLIT_LOCKED', split_sha256=split_sha, registration_sha256=registration_sha)
    jobs, lineage = make_plan(catalog, seed, assignments, split_sha)
    lineage_sha = record(private / 'lineage.json', lineage)
    event(2, 'ALL_SLOTS_CHECKED_BEFORE_RENDER', lineage_sha256=lineage_sha, **lineage['checks'])
    print(f'preflight passed: {len(catalog.rows)} archived + {len(jobs)} new families; render starts', flush=True)

    payload = STAGE / 'payload'
    paths = [payload / name for name in ('private_truth', 'anonymous_stage')]
    payload.mkdir(mode=0o700)
    for p in paths:
        p.mkdir(mode=0o700)
    for p in (STAGE, payload):
        sync_dir(p)
    camera, times = _camera_doc(design), np.array(CONTROL_TIMES, dtype=np.float64)
    offsets, weights = design.c.gaussian_nodes(design.c.default_camera(), 5)
    files, frames, total_bytes = {}, 0, 0
    for i, (row, geometry) in enumerate(jobs):
        space = os.statvfs(STAGE)
        require(space.f_bavail * space.f_frsize >= DISK_RUN_FLOOR and space.f_favail >= 1000,
                'Filesystem fell below the per-slot storage guard')
        event(3 + 2*i, 'SLOT_STARTED', slot=i)
        sid = row['opaque_id']
        streams = {s: batch.streams_for(row, s) for s in SIDES}
        rendered = {s: render_control_camera(design, geometry, s, times, streams=streams[s]) for s in SIDES}
        truth_path, public_path = paths[0] / sid, paths[1] / sid / 'algorithm_input'
        truth = _write_private(truth_path, rendered)
        public = _write_anonymous(public_path, rendered, times, camera)
        for d in (truth_path, public_path, public_path.parent, *paths):
            sync_dir(d)
        local = {s: batch.rng(streams[s].local_id).permutation(row['n']).astype(np.int32) + offset
                 for s, offset in zip(SIDES, (101, 201), strict=True)}
        hashes = {s: rendered[s][2]['frame_sha256_le_uint16'] for s in SIDES}
        added = check_fixture_scene(paths[1], truth_path, sid, {'anonymous': public, 'private': truth},
                                    times=times, camera_doc=camera,
                                    proposal={'n': row['n'], 'targets': row['target_states'], 'observers': row['observer_states']},
                                    local_ids=local, frame_hashes=hashes, offsets=offsets, weights=weights)
        del rendered
        leaves = {f'private_truth/{sid}/{p}': h for p, h in truth.items()} | {
            f'anonymous_stage/{sid}/algorithm_input/{p}': h for p, h in public.items()}
        total_bytes += sum((payload / p).stat().st_size for p in leaves)
        require(total_bytes <= ATTEMPT_LIMIT, 'Production payload exceeds the frozen storage budget')
        files.update(leaves)
        frames += added
        event(4 + 2*i, 'SLOT_QA_PASSED', slot=i, frames=added, file_manifest_sha256=batch.commitment(leaves))
        if (i + 1) % 5 == 0:
            print(f'{i+1}/{len(jobs)} families rendered and read back', flush=True)

    require(frames == len(batch.SLOTS) * 122 and digest(private / 'split.json') == split_sha
            and digest(private / 'lineage.json') == lineage_sha, 'Incomplete payload or private lock changed')
    ensure_private_tree(STAGE)
    _check_staging(payload, [row['opaque_id'] for row, _ in jobs], files)
    public_files = {k: v for k, v in files.items() if k.startswith('anonymous_stage/')}
    public_sha = record(STAGE / 'anonymous_manifest.json', public_files)
    qa = {'status': 'GENERATION_QA_PASSED_PRIVATE_ONLY', 'batch_id': batch.BATCH_ID, 'frames': frames, 'families': len(jobs),
          'payload_bytes': total_bytes, 'registration_sha256': registration_sha, 'split_sha256': split_sha,
          'lineage_sha256': lineage_sha, 'anonymous_manifest_sha256': public_sha, 'all_payload_files_sha256': files,
          'render_and_qa_elapsed_s': round(time.monotonic() - start, 3), **batch.FLAGS}
    qa_sha = record(private / 'generation_qa.json', qa)
    event(3 + 2 * len(jobs), 'FULL_BUNDLE_READY_FOR_READ_ONLY_AUDIT', generation_qa_sha256=qa_sha)


def verify(reg, catalog):
    require(bool(os.statvfs(STAGE).f_flag & os.ST_RDONLY) and bool(os.statvfs(EVENTS).f_flag & os.ST_RDONLY),
            'Bundle audit must not have a write mount')
    ensure_private_tree(STAGE)
    ensure_private_tree(EVENTS)
    private = STAGE / 'private'
    require({p.name for p in STAGE.iterdir()} == {'private', 'payload', 'anonymous_manifest.json'}
            and {p.name for p in private.iterdir()} == {'root_key.bin', 'split.json', 'lineage.json', 'generation_qa.json'},
            'Unexpected private bundle tree')
    seed = (private / 'root_key.bin').read_bytes()
    assignments = load(private / 'split.json')
    qa = load(private / 'generation_qa.json')
    registration_sha = digest(FROZEN / 'registration.json')
    jobs, lineage = make_plan(catalog, seed, assignments, qa['split_sha256'])
    require(qa['status'] == 'GENERATION_QA_PASSED_PRIVATE_ONLY' and qa['batch_id'] == batch.BATCH_ID
            and qa['families'] == len(jobs) and qa['frames'] == 122 * len(jobs) and qa['registration_sha256'] == registration_sha
            and all(qa[k] is False for k in batch.FLAGS) and digest(private / 'lineage.json') == qa['lineage_sha256'] == batch.commitment(lineage)
            and digest(private / 'split.json') == qa['split_sha256'] == batch.commitment(assignments), 'Batch did not replay from its locked state')
    files = qa['all_payload_files_sha256']
    roster = [row['opaque_id'] for row, _ in jobs]
    _check_staging(STAGE / 'payload', roster, files)
    require(len(files) == len(jobs)*5 and qa['payload_bytes'] <= ATTEMPT_LIMIT
            and qa['payload_bytes'] == sum((STAGE / 'payload' / k).stat().st_size for k in files), 'Payload size/count differs')
    anonymous = STAGE / 'anonymous_manifest.json'
    require(qa['anonymous_manifest_sha256'] == digest(anonymous) and load(anonymous) == {
        k: v for k, v in files.items() if k.startswith('anonymous_stage/')}, 'Anonymous allowlist changed')
    n = len(jobs)
    require({p.name for p in EVENTS.iterdir()} == {f'{i:04d}.json' for i in range(4 + 2*n)}, 'Attempt journal is incomplete')
    def entry(i, expect):
        r = load(EVENTS / f'{i:04d}.json')
        require(r == expect, 'Attempt journal differs from the locked receipts')
    entry(0, {'event': 'ARCHIVE_AND_RUNTIME_VERIFIED', 'registration_sha256': registration_sha,
              'archive_sha256': batch.commitment(catalog.evidence)})
    entry(1, {'event': 'ENTROPY_AND_SPLIT_LOCKED', 'split_sha256': qa['split_sha256'], 'registration_sha256': registration_sha})
    entry(2, {'event': 'ALL_SLOTS_CHECKED_BEFORE_RENDER', 'lineage_sha256': qa['lineage_sha256'], **lineage['checks']})
    for i, sid in enumerate(roster):
        leaves = {k: v for k, v in files.items() if k.split('/')[1] == sid}
        require(len(leaves) == 5, 'Incomplete anonymous/private file set')
        entry(3+2*i, {'event': 'SLOT_STARTED', 'slot': i})
        entry(4+2*i, {'event': 'SLOT_QA_PASSED', 'slot': i, 'frames': 122, 'file_manifest_sha256': batch.commitment(leaves)})
    entry(3+2*n, {'event': 'FULL_BUNDLE_READY_FOR_READ_ONLY_AUDIT', 'generation_qa_sha256': digest(private / 'generation_qa.json')})
    return {'status': 'BUNDLE_READ_ONLY_VERIFIED', 'batch_id': batch.BATCH_ID, 'frames': qa['frames'], 'families': qa['families'],
            'payload_files': len(files), 'payload_bytes': qa['payload_bytes'], 'anonymous_files': len(load(anonymous)),
            'registration_sha256': registration_sha, 'qa_sha256': digest(private / 'generation_qa.json'),
            'anonymous_manifest_sha256': qa['anonymous_manifest_sha256'], 'elapsed_generation_s': qa['render_and_qa_elapsed_s'],
            'role_counts_per_n': {'6': dict.fromkeys(batch.ROLES, 10), '8': dict.fromkeys(batch.ROLES, 10)},
            'archive': catalog.evidence, 'dedup': lineage['checks'], 'journal_entries': 4+2*n, **batch.FLAGS}


def main():
    require(len(sys.argv) == 2 and sys.argv[1] in ('catalog', 'generate', 'verify'), 'Unsupported sealed batch operation')
    os.umask(0o077)
    reg, catalog = inputs()
    if sys.argv[1] != 'catalog':
        require_pre_seed(reg, catalog)
    if sys.argv[1] == 'generate':
        generate(reg, catalog)
    else:
        result = catalog.evidence if sys.argv[1] == 'catalog' else verify(reg, catalog)
        sys.stdout.buffer.write(batch.json_bytes(result))


if __name__ == '__main__':
    main()
