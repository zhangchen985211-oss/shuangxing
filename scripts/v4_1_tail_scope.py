"""Extract one authorized role from the committed custody metadata, not payloads."""

from collections import Counter

import run_v4_1_sealed_batch as sealed
from audit_v4_1_g2_preflight import g1_public_inventory
from dualstar.io.v4_reader import PUBLIC_FILES, sequence_id
from v4_1_select_inputs import G2, HASH, TRUTH_NAMES, Inputs, checked_file, pinned_document
from v4_candidate_artifacts import load, require

ROLES = ('check', 'test')
STRATA = (6, 8)
PER_STRATUM = 10
FAMILIES = len(STRATA) * PER_STRATUM


def scoped_rows(role, lineage, split, anonymous, all_files):
    require(role in ROLES, 'Only check/test are supported by this continuation')
    rows = lineage['rows']
    keys = ('n', 'index', 'role')
    assignments = [{k: r[k] for k in keys} for r in rows]
    spec = sealed.batch
    require(assignments == split and tuple((r['n'], r['index']) for r in assignments) == spec.SLOTS,
            'Lineage and locked split differ')
    require(all(type(r['n']) is int and type(r['index']) is int for r in assignments)
            and Counter((r['n'], r['role']) for r in assignments) == {(n, k): PER_STRATUM for n in STRATA for k in spec.ROLES},
            'Locked role/stratum counts differ')
    ids = {sequence_id(r['opaque_id']) for r in rows}
    require(len(ids) == len(rows) == 60, 'Missing or duplicate opaque scenes')
    pub = {f'anonymous_stage/{sid}/algorithm_input/{f}' for sid in ids for f in PUBLIC_FILES}
    truth = {f'private_truth/{sid}/{f}' for sid in ids for f in TRUTH_NAMES}
    require(anonymous.keys() == pub and all_files.keys() == pub | truth
            and all(all_files[p] == h for p, h in anonymous.items())
            and all(isinstance(h, str) and HASH.fullmatch(h) for h in all_files.values()), 'Sealed metadata file coverage differs')
    scoped = {}
    for row in sorted(rows, key=lambda r: r['opaque_id']):
        if row['role'] != role:
            continue
        sid = row['opaque_id']
        require(row['baseline_km'] in spec.BASELINES_KM, 'Unexpected baseline metadata')
        scoped[sid] = {'n': row['n'], 'baseline_km': row['baseline_km'],
                       'public_sha256': {f'{sid}/algorithm_input/{f}': anonymous[f'anonymous_stage/{sid}/algorithm_input/{f}']
                                         for f in sorted(PUBLIC_FILES)},
                       'truth_sha256': {f: all_files[f'private_truth/{sid}/{f}'] for f in TRUTH_NAMES}}
    return scoped


def custody_inputs(role):
    # The runner calls this only after deriving that role's grant. Nothing
    # here traverses a payload subdirectory or opens the private root key.
    require(role in ROLES, 'Unsupported formal role')
    inventory = g1_public_inventory()
    preflight = load(checked_file(G2))
    require(preflight['status'] == 'G2_VIEW_PREFLIGHT_PASSED_NO_FORMAL_GRANT'
            and preflight['formal_inputs_mounted_or_read_by_solver'] is False
            and preflight['formal_truth_read_for_scoring'] is False
            and preflight['n_dev_views'] == 2 and all(preflight[k] is False for k in sealed.batch.FLAGS)
            and all(preflight[k] == v for k, v in inventory.items()), 'G2 and G1 commit do not match')
    bundle = sealed.ATTEMPT / 'bundle'
    public = bundle / 'payload/anonymous_stage'
    private = bundle / 'payload/private_truth'
    for p in (sealed.ATTEMPT, bundle, bundle / 'private', public, private):
        sealed._private_dir(p)
    receipt = load(checked_file(sealed.PUBLIC_RECEIPT))
    qa = pinned_document(bundle / 'private/generation_qa.json', receipt['qa_sha256'])
    require(qa['status'] == 'GENERATION_QA_PASSED_PRIVATE_ONLY' and qa['batch_id'] == receipt['batch_id'] == sealed.batch.BATCH_ID
            and all(qa[k] == receipt[k] for k in ('families', 'frames', 'registration_sha256', 'anonymous_manifest_sha256'))
            and all(qa[k] is False for k in sealed.batch.FLAGS), 'Sealed generation QA is not applicable')
    anonymous = pinned_document(bundle / 'anonymous_manifest.json', qa['anonymous_manifest_sha256'])
    lineage = pinned_document(bundle / 'private/lineage.json', qa['lineage_sha256'])
    split = pinned_document(bundle / 'private/split.json', qa['split_sha256'])
    require(lineage['checks'] == receipt['dedup'] and lineage['archive_evidence'] == receipt['archive'], 'Sealed lineage evidence changed')
    return Inputs(role, public, private, scoped_rows(role, lineage, split, anonymous, qa['all_payload_files_sha256']))
