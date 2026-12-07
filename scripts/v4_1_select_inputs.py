"""Custody-only metadata. No label archive or held-out pixels are opened here."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
import stat

from audit_v4_1_g2_preflight import g1_public_inventory
import run_v4_1_full_dev as dev
import run_v4_1_sealed_batch as sealed
from dualstar.io.v4_reader import PUBLIC_FILES, sequence_id
from v4_candidate_artifacts import ROOT, digest, load, require

G2 = ROOT / 'reports/v4_1_g2_view_preflight_20261120.json'
HASH = re.compile(r'[a-f0-9]{64}')
TRUTH_NAMES = ('A_truth.npz', 'B_truth.npz')


@dataclass(frozen=True)
class Inputs:
    role: str
    public: Path
    private: Path
    rows: dict

    def document(self):
        return {'assigned_role': self.role, 'scenes': self.rows}


def checked_file(path, maximum=None):
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and path.resolve() == path
            and (maximum is None or 0 < st.st_size <= maximum), 'Unexpected artifact: not a bounded unlinked regular file')
    return path


def pinned_document(path, expected):
    checked_file(path, 2**20)
    require(digest(path) == expected, 'Pinned custody metadata changed')
    doc = load(path)
    require(digest(path) == expected, 'Custody metadata changed while reading')
    return doc


def select_rows(lineage, split, anonymous, all_files):
    # Coverage check operates on metalists, not on any of the payloads.
    rows = lineage['rows']
    spec = sealed.batch
    expect = [{k: row[k] for k in ('n', 'index', 'role')} for row in rows]
    require(expect == split and tuple((r['n'], r['index']) for r in expect) == spec.SLOTS,
            'Lineage and frozen role slots disagree')
    require(all(type(r['n']) is int and type(r['index']) is int for r in expect)
            and Counter((r['n'], r['role']) for r in rows) == {(n, role): 10 for n in (6, 8) for role in spec.ROLES},
            'Role or stratum counts disagree')
    ids = {sequence_id(r['opaque_id']) for r in rows}
    require(len(ids) == 60, 'Duplicate opaque scene')
    pub = {f'anonymous_stage/{s}/algorithm_input/{name}' for s in ids for name in PUBLIC_FILES}
    truth = {f'private_truth/{s}/{name}' for s in ids for name in TRUTH_NAMES}
    require(anonymous.keys() == pub and all_files.keys() == pub | truth
            and all(all_files[p] == h for p, h in anonymous.items())
            and all(isinstance(h, str) and HASH.fullmatch(h) for h in all_files.values()), 'Payload metadata coverage differs')
    out = {}
    for r in sorted(rows, key=lambda x: x['opaque_id']):
        if r['role'] != 'select':
            continue
        sid = r['opaque_id']
        require(r['baseline_km'] in spec.BASELINES_KM, 'Unexpected declared baseline')
        out[sid] = {'n': r['n'], 'baseline_km': r['baseline_km'],
                    'public_sha256': {f'{sid}/algorithm_input/{p}': anonymous[f'anonymous_stage/{sid}/algorithm_input/{p}']
                                      for p in sorted(PUBLIC_FILES)},
                    'truth_sha256': {p: all_files[f'private_truth/{sid}/{p}'] for p in TRUTH_NAMES}}
    return out


def formal_inputs():
    inventory = g1_public_inventory()
    preflight = load(checked_file(G2))
    require(preflight['status'] == 'G2_VIEW_PREFLIGHT_PASSED_NO_FORMAL_GRANT'
            and preflight['formal_inputs_mounted_or_read_by_solver'] is False
            and preflight['formal_truth_read_for_scoring'] is False
            and preflight['n_dev_views'] == 2 and all(preflight[k] is False for k in sealed.batch.FLAGS)
            and all(preflight[k] == inventory[k] for k in inventory), 'G2 preflight does not apply to this G1 commit')
    bundle = sealed.ATTEMPT / 'bundle'
    for p in (sealed.ATTEMPT, bundle, bundle / 'private', bundle / 'payload/anonymous_stage', bundle / 'payload/private_truth'):
        sealed._private_dir(p)
    receipt = load(sealed.PUBLIC_RECEIPT)
    qa = pinned_document(bundle / 'private/generation_qa.json', receipt['qa_sha256'])
    require(qa['status'] == 'GENERATION_QA_PASSED_PRIVATE_ONLY' and qa['batch_id'] == receipt['batch_id'] == sealed.batch.BATCH_ID
            and all(qa[k] == receipt[k] for k in ('families', 'frames', 'registration_sha256', 'anonymous_manifest_sha256'))
            and all(qa[k] is False for k in sealed.batch.FLAGS), 'Generation QA not applicable')
    anonymous = pinned_document(bundle / 'anonymous_manifest.json', qa['anonymous_manifest_sha256'])
    lineage = pinned_document(bundle / 'private/lineage.json', qa['lineage_sha256'])
    split = pinned_document(bundle / 'private/split.json', qa['split_sha256'])
    require(lineage['checks'] == receipt['dedup'] and lineage['archive_evidence'] == receipt['archive'], 'Lineage QA drifted')
    rows = select_rows(lineage, split, anonymous, qa['all_payload_files_sha256'])
    return Inputs('select', bundle / 'payload/anonymous_stage', bundle / 'payload/private_truth', rows)


def dev_inputs():
    reg = dev.require_registered()
    manifest, lock = dev.check_public(dev.RUN, reg)
    qa = load(dev.RUN / 'generation_audit.json')
    require(qa['status'] == 'FULL_FRAME_DEV_EXPORT_VALIDATED' and qa['release_authorized'] is False
            and lock == load(G2)['dev_public_lock_sha256'], 'Old dev QA or G2 link differs')
    rows = {r['opaque_id']: r for r in reg['development']['scenes']}
    return Inputs('dev_only', dev.RUN / 'public', dev.RUN / 'evaluation_only', {
        sid: {'n': rows[sid]['target_count'],
              'public_sha256': {f'{sid}/algorithm_input/{p}': manifest['files'][f'{sid}/algorithm_input/{p}'] for p in sorted(PUBLIC_FILES)},
              'truth_sha256': {p: qa['private_sha256'][f'{sid}/{p}'] for p in TRUTH_NAMES}}
        for sid in sorted(rows)})
