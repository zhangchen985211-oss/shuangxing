"""Independent read-only audit of the one generated v4 roster; never reads truth contents."""

from hashlib import sha256
import json
from pathlib import Path

import audit_v4_c_ua_independent_catalog_v4_20261201 as frozen_catalog
from v4_candidate_artifacts import ROOT, require

BATCH_ID = 'v4_c_ua_independent_replication_v4'
RUN_DIR_NAME = '20261201_v4_c_ua_independent_replication_v4'
DATA_REL = f'data/v4_fresh_dev/{BATCH_ID}'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def regular(relative):
    path = ROOT / relative
    require(path.resolve() == path and path.is_file() and not path.is_symlink(),
            f'Unsafe/missing audit file: {relative}')
    return path


def audit():
    expected_runs = {batch for batch, *_ in frozen_catalog.BATCHES}
    observed = {p.parent.name for p in (ROOT / 'runs').glob('*/generation_receipt.json')
                if p.is_file() and 'dedup' in json.loads(p.read_bytes())}
    # Run-directory names include dates; receipt batch_id is the non-date logical ID.
    require(observed == expected_runs | {RUN_DIR_NAME},
            f'Unexpected committed generation directories: {sorted(observed ^ (expected_runs | {RUN_DIR_NAME}))}')

    total, unique_rows, keys = 112, 0, set()
    rows_report = []
    for batch, receipt_sha, expected_known, new_count, lineage_sha in frozen_catalog.BATCHES:
        receipt_path = regular(f'runs/{batch}/generation_receipt.json')
        require(digest(receipt_path) == receipt_sha, f'Historical receipt hash changed: {batch}')
        receipt = json.loads(receipt_path.read_bytes())
        actual_id = {'v4_ua_bridge_pair_v1_guarded_v2': 'v4_ua_bridge_pair_v1',
                     '20261130_v4_c_ua_gap_validation_v1': 'v4_c_ua_gap_validation_v1'}.get(batch, batch)
        require(receipt['batch_id'] == actual_id
                and receipt['dedup']['known_families'] == expected_known
                and receipt['dedup']['new_families'] == new_count
                and receipt['lineage_sha256'] == lineage_sha
                and expected_known == total,
                f'Historical family-chain receipt differs: {batch}')
        run = ROOT / 'runs' / batch
        registrations = [p for p in (run/'generation_registration.json', run/'registration.json') if p.is_file()]
        require(sum(digest(p) == receipt['registration_sha256'] for p in registrations) == 1,
                f'Historical registration binding differs: {batch}')
        data_path = receipt['data_path']
        require(isinstance(data_path, str) and not Path(data_path).is_absolute()
                and '..' not in Path(data_path).parts, f'Unsafe historical data path: {batch}')
        lineage_path = regular(f'{data_path}/private/lineage.json')
        require(digest(lineage_path) == lineage_sha, f'Historical lineage hash changed: {batch}')
        lineage = json.loads(lineage_path.read_bytes())
        require(lineage['batch_id'] == actual_id and len(lineage['rows']) == new_count
                and lineage['checks'] == receipt['dedup']
                and receipt['dedup']['archive_family_pairs'] == expected_known*new_count,
                f'Historical lineage differs: {batch}')
        for row in lineage['rows']:
            key = (lineage['namespace'], actual_id, row['n'], row['index'], row['baseline_km'])
            require(type(row['n']) is int and type(row['index']) is int
                    and 0 <= row['index'] < new_count and key not in keys,
                    f'Duplicate/malformed historical lineage key: {batch}/{key}')
            keys.add(key)
        total += new_count
        unique_rows += new_count
        rows_report.append({'batch_id': batch, 'known_before': expected_known, 'new': new_count,
                            'receipt_sha256': receipt_sha, 'lineage_sha256': lineage_sha})

    orphan_rel, committed_rel, orphan_sha = frozen_catalog.INTERRUPTED_DUPLICATE
    require(digest(regular(orphan_rel)) == digest(regular(committed_rel)) == orphan_sha,
            'Interrupted UF lineage copy differs from its committed counterpart')
    hidden = [p.relative_to(ROOT/'data/v4_fresh_dev').as_posix()
              for p in (ROOT/'data/v4_fresh_dev').rglob('lineage.json')
              if any(part.startswith('.') for part in p.relative_to(ROOT/'data/v4_fresh_dev').parts)]
    require(hidden == [Path(orphan_rel).relative_to('data/v4_fresh_dev').as_posix()],
            'Unexpected hidden/interrupted lineage exists')
    require(total == 508 and unique_rows == 396 and len(keys) == unique_rows,
            'Historical known-family base differs from the registered 508 families')

    run = ROOT / 'runs' / RUN_DIR_NAME
    receipt_path = regular(f'runs/{RUN_DIR_NAME}/generation_receipt.json')
    receipt = json.loads(receipt_path.read_bytes())
    generation_registration = regular(f'runs/{RUN_DIR_NAME}/generation_registration.json')
    data = ROOT / DATA_REL
    stage = data.with_name(f'.{BATCH_ID}.incomplete')
    require(receipt['batch_id'] == BATCH_ID and receipt['data_path'] == DATA_REL
            and receipt['dedup']['known_families'] == 508 and receipt['dedup']['new_families'] == 32
            and receipt['dedup']['archive_family_pairs'] == 508*32
            and receipt['dedup']['within_batch_family_pairs'] == 496
            and receipt['dedup']['no_replacement'] is True
            and all(receipt['dedup'][k] == 0 for k in ('recorded_id_conflicts','stream_conflicts','orbit_conflicts'))
            and receipt['registration_sha256'] == digest(generation_registration)
            and receipt['unknown_history_excluded'] is False
            and receipt['solver_invoked'] is False and receipt['scoring_authorized'] is False
            and receipt['release_authorized'] is False,
            'Current v4 generation receipt differs from the fixed design')
    lineage_path = regular(f'{DATA_REL}/private/lineage.json')
    manifest_path = regular(f'{DATA_REL}/anonymous_manifest.json')
    qa_path = regular(f'{DATA_REL}/private/generation_qa.json')
    roster_path = regular(f'{DATA_REL}/public_roster.json')
    lineage, manifest, qa = (json.loads(p.read_bytes()) for p in (lineage_path, manifest_path, qa_path))
    require(digest(lineage_path) == receipt['lineage_sha256']
            and lineage['batch_id'] == BATCH_ID and len(lineage['rows']) == 32
            and lineage['checks'] == receipt['dedup']
            and digest(manifest_path) == receipt['anonymous_manifest_sha256']
            and digest(qa_path) == receipt['generation_qa_sha256']
            and digest(roster_path) == receipt['public_roster_sha256']
            and len(manifest) == 96 and len(qa['payload_files']) == 160
            and all(qa['payload_files'].get(k) == v for k, v in manifest.items())
            and qa['anonymous_manifest_sha256'] == receipt['anonymous_manifest_sha256']
            and qa['lineage_sha256'] == receipt['lineage_sha256']
            and qa['registration_sha256'] == receipt['registration_sha256']
            and qa['solver_invoked'] is False and qa['scoring_authorized'] is False
            and len(json.loads(roster_path.read_bytes())) == 32,
            'Current v4 manifest/QA/lineage binding differs')
    public_count = sum(p.is_file() for p in (data/'payload/anonymous_stage').rglob('*'))
    truth_count = sum(p.is_file() for p in (data/'payload/private_truth').rglob('*'))
    require(public_count == receipt['public_files'] == 96
            and truth_count == receipt['private_truth_files'] == 64
            and not stage.exists()
            and not (run/'predictions').exists() and not (run/'scoring').exists(),
            'Current v4 post-generation path/file-count or no-scoring boundary differs')
    return {'status': 'PASS_KNOWN_CATALOG_RECONCILED', 'known_unique_families': total,
            'new_lineage_rows': unique_rows, 'committed_batches': rows_report,
            'interrupted_copy': {'path': orphan_rel, 'duplicate_of': committed_rel,
                                 'sha256': orphan_sha, 'additional_unique_families': 0},
            'full_source_catalog_coverage': False, 'unknown_history_excluded': False}


def candidate_summary():
    receipt = json.loads(regular(f'runs/{RUN_DIR_NAME}/generation_receipt.json').read_bytes())
    return {'status': receipt['status'], 'batch_id': BATCH_ID, 'run_directory': RUN_DIR_NAME,
            'families': receipt['families'], 'frames': receipt['frames'],
            'receipt_sha256': digest(regular(f'runs/{RUN_DIR_NAME}/generation_receipt.json')),
            'lineage_sha256': receipt['lineage_sha256'], 'solver_invoked': receipt['solver_invoked'],
            'scoring_authorized': receipt['scoring_authorized'], 'release_authorized': receipt['release_authorized'],
            'truth_contents_read': False}


if __name__ == '__main__':
    result = {'catalog_audit': audit(), 'candidate': candidate_summary()}
    print(json.dumps(result, sort_keys=True, indent=2))
