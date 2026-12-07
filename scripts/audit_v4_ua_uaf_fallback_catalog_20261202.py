"""Read-only reconciliation of the 572 known exclusion families for UAF validation."""

from hashlib import sha256
import json
from pathlib import Path

import audit_v4_c_ua_independent_catalog_v4_20261201 as historical
from v4_candidate_artifacts import ROOT, require


C_UA_RUN = '20261201_v4_c_ua_independent_replication_v4'
C_UA_ID = 'v4_c_ua_independent_replication_v4'
C_UA_RECEIPT_SHA = 'f2702fbbfc8cbdb989508ee6324293f200bc858afe3b77796507e0eb78ee2a88'
C_UA_LINEAGE_SHA = '5c65a4734b6ba5e1f2c4e53b89a5abe3cd348d63c8d04b0050ef01ff7fe2bea5'

UAC_RUN = '20261202_v4_ua_uac_adaptive_replication_v1'
UAC_ID = 'v4_ua_uac_adaptive_replication_v1'
UAC_RECEIPT_SHA = '9b96496ec1eafdecfbd2c1b0b52bbb34846c8fceff0050cdd0eae804d9770d37'
UAC_REGISTRATION_SHA = 'f7647079273cb29bc237520655d53c3ab9bf89bfd38ed1cb69683514a1122241'
UAC_LINEAGE_SHA = '569815d390c98035b3600609bc787e5417c718981fdfb04e33a5d1e045a0b3b0'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def regular(relative):
    path = ROOT / relative
    require(path.resolve() == path and path.is_file() and not path.is_symlink(),
            f'Unsafe or missing catalog file: {relative}')
    return path


def _check_batch(run_name, batch_id, receipt_sha, lineage_sha, expected_known, expected_new):
    receipt_path = regular(f'runs/{run_name}/generation_receipt.json')
    require(digest(receipt_path) == receipt_sha, f'Generation receipt hash changed: {run_name}')
    receipt = json.loads(receipt_path.read_bytes())
    dedup = receipt['dedup']
    require(receipt['batch_id'] == batch_id
            and dedup['known_families'] == expected_known
            and dedup['new_families'] == expected_new
            and dedup['archive_family_pairs'] == expected_known * expected_new
            and dedup['within_batch_family_pairs'] == expected_new * (expected_new - 1) // 2
            and dedup['no_replacement'] is True
            and all(dedup[key] == 0 for key in ('recorded_id_conflicts', 'stream_conflicts', 'orbit_conflicts')),
            f'Generation receipt does not match the exclusion chain: {run_name}')

    run = ROOT / 'runs' / run_name
    registrations = [path for path in (run / 'generation_registration.json', run / 'registration.json')
                     if path.is_file()]
    require(sum(digest(path) == receipt['registration_sha256'] for path in registrations) == 1,
            f'Receipt is not bound to exactly one registration: {run_name}')
    data_path = receipt['data_path']
    require(isinstance(data_path, str) and not Path(data_path).is_absolute()
            and '..' not in Path(data_path).parts, f'Unsafe data path in receipt: {run_name}')
    lineage_path = regular(f'{data_path}/private/lineage.json')
    require(digest(lineage_path) == lineage_sha == receipt['lineage_sha256'],
            f'Lineage hash differs from its receipt: {run_name}')
    lineage = json.loads(lineage_path.read_bytes())
    require(lineage['batch_id'] == batch_id and len(lineage['rows']) == expected_new
            and lineage['checks'] == dedup,
            f'Lineage contents differ from its receipt: {run_name}')
    rows = []
    for row in lineage['rows']:
        require(type(row.get('n')) is int and type(row.get('index')) is int
                and 0 <= row['index'] < expected_new
                and row.get('baseline_km') in (0.3, 3.0),
                f'Malformed lineage row: {run_name}/{row.get("index")}')
        rows.append((lineage['namespace'], batch_id, row['n'], row['index'], row['baseline_km']))
    require(len(set(rows)) == expected_new, f'Duplicate lineage rows: {run_name}')
    summary = {'batch_id': batch_id, 'known_before': expected_known, 'new': expected_new,
               'receipt_sha256': receipt_sha, 'lineage_sha256': lineage_sha}
    return summary, lineage


def audit():
    expected_runs = {name for name, *_ in historical.BATCHES} | {C_UA_RUN, UAC_RUN}
    observed_runs = {path.parent.name for path in (ROOT / 'runs').glob('*/generation_receipt.json')
                     if path.is_file() and 'dedup' in json.loads(path.read_bytes())}
    require(observed_runs == expected_runs,
            f'Unexpected committed generation directories: {sorted(observed_runs ^ expected_runs)}')

    total = 112
    unique_rows = 0
    keys = set()
    batches = []
    for run_name, receipt_sha, expected_known, new_count, lineage_sha in historical.BATCHES:
        batch_id = {
            'v4_ua_bridge_pair_v1_guarded_v2': 'v4_ua_bridge_pair_v1',
            '20261130_v4_c_ua_gap_validation_v1': 'v4_c_ua_gap_validation_v1',
        }.get(run_name, run_name)
        require(expected_known == total, f'Broken historical family chain before {run_name}')
        row, lineage = _check_batch(run_name, batch_id, receipt_sha, lineage_sha, expected_known, new_count)
        for item in lineage['rows']:
            key = (lineage['namespace'], batch_id, item['n'], item['index'], item['baseline_km'])
            require(key not in keys, f'Duplicate historical lineage key: {run_name}/{key}')
            keys.add(key)
        batches.append(row)
        total += new_count
        unique_rows += new_count

    orphan_rel, committed_rel, orphan_sha = historical.INTERRUPTED_DUPLICATE
    require(digest(regular(orphan_rel)) == digest(regular(committed_rel)) == orphan_sha,
            'Known interrupted lineage copy differs from the committed copy')
    hidden_lineages = [path.relative_to(ROOT / 'data/v4_fresh_dev').as_posix()
                       for path in (ROOT / 'data/v4_fresh_dev').rglob('lineage.json')
                       if any(part.startswith('.') for part in
                              path.relative_to(ROOT / 'data/v4_fresh_dev').parts)]
    require(hidden_lineages == [Path(orphan_rel).relative_to('data/v4_fresh_dev').as_posix()],
            'Unexpected hidden or interrupted lineage exists')
    require(total == 508 and unique_rows == 396 and len(keys) == unique_rows,
            'Frozen historical exclusion base differs from 508 families')

    c_ua_row, c_ua_lineage = _check_batch(C_UA_RUN, C_UA_ID, C_UA_RECEIPT_SHA,
                                          C_UA_LINEAGE_SHA, 508, 32)
    for item in c_ua_lineage['rows']:
        key = (c_ua_lineage['namespace'], C_UA_ID, item['n'], item['index'], item['baseline_km'])
        require(key not in keys, f'Duplicate lineage key: {C_UA_RUN}/{key}')
        keys.add(key)
    total += 32
    unique_rows += 32
    batches.append(c_ua_row)

    uac_row, uac_lineage = _check_batch(UAC_RUN, UAC_ID, UAC_RECEIPT_SHA,
                                        UAC_LINEAGE_SHA, 540, 32)
    registration = regular(f'runs/{UAC_RUN}/generation_registration.json')
    require(digest(registration) == UAC_REGISTRATION_SHA,
            'UA/UAC consumed registration hash changed')
    for item in uac_lineage['rows']:
        key = (uac_lineage['namespace'], UAC_ID, item['n'], item['index'], item['baseline_km'])
        require(key not in keys, f'Duplicate lineage key: {UAC_RUN}/{key}')
        keys.add(key)
    total += 32
    unique_rows += 32
    batches.append(uac_row)

    require(total == 572 and unique_rows == 460 and len(keys) == unique_rows,
            f'Expected 572 known families, found {total}')
    return {'status': 'PASS_KNOWN_CATALOG_RECONCILED', 'known_unique_families': total,
            'new_lineage_rows': unique_rows, 'committed_batches': batches,
            'full_source_catalog_coverage': False, 'unknown_history_excluded': False}


if __name__ == '__main__':
    print(json.dumps(audit(), sort_keys=True, indent=2))
