"""Read-only audit of all committed V4 fresh-dev family receipts and orphan lineage copies."""

from hashlib import sha256
import json
from pathlib import Path

from v4_candidate_artifacts import ROOT, require

# Ordered by the registered ancestry chain, not filesystem modification time.
BATCHES = (
    ('20261123_v4_fresh_dev_v1', '1bbfcdf0106fb6b0998f2bac27ab377a57677dc1df398e305aaa0df5e37ce63c', 112, 12,
     '774a8e2f66fa23e2ef35593fdc1fb407725103ab12dc6cb453ce6589d9fdc98a'),
    ('20261124_v4_fresh_dev_cl_v1', '6e5b4e73f4b30da174f21420418e5ada73d5ebfd1533982cf38995468e20557c', 124, 32,
     '9f72783d8602f452c502b6cdccb00c7139885981621e770d0614bb46b50eeb2b'),
    ('20261124_v4_fresh_dev_cu_v1', 'dc7eafe51fc9f01bed39498b2123eb32f1e1a3847b713b3e7b4d8e385d8eea73', 156, 32,
     '9b95e394abfd1e4be73c6c6428d845dfc60c3ba474cd16bc782c60222151e983'),
    ('20261126_v4_static_pose_dev_v1', '8e13a62433c88ca90ae40097f6f8ae8c77532ff1cf1ff5f83f0b7ffdec44a0d6', 188, 16,
     '9b071a023eda0c3188d35913f1c2de531bfd03adb842785660458a7034401c35'),
    ('20261126_v4_static_pose_expand_v1', '8e59660a62f1f752365d5f563bd62820bf16b60ec268a007d55b31c7622ec630', 204, 32,
     '091a316ac447ed68a337be9c82caa93e4e4bb27772f9c64573d2d9036d57eb4f'),
    ('20261126_v4_static_pose_factorial_v1', '1401738f46bd3b105764b1a2c11ca7b479817331cbcb3d3a1ff3114d3a313609', 236, 32,
     'bec377f0abc004b3117a1163967fa4d8c5d83167fb6a15eb13ba17358bee5a4b'),
    ('20261126_v4_static_pose_append_v1', '468a9776979bbd64db4bcf05a621f90405b124b40d5ec8f4288eaa419f67cf20', 268, 32,
     'a305b2aea5fc179ae4cd5cea0cd3bcf12817dcb45277e5db24dd734d90d54ab6'),
    ('20261126_v4_fullwindow_refit_v1', '01e7a37eb60d4a6124ca56f74e3be1a4e205e1307efb3b650a1186d1f1976465', 300, 32,
     '21afc9ea939f803dd49ed3ce181337593f0fba340a839ae2f0c61c58d947294a'),
    ('20261126_v4_uf_stratified_v1', '5133fa3b8683f0d3b36cd13362ad8475af540f8c0b3b26816388121eda3fb9c2', 332, 48,
     '28c82a20adce8f1c0e6a74a61d41024fa4218f1f68f65a346cb47f04b8296d6b'),
    ('v4_affine_trial_v1', '298f34a21e607b77a556fd86a4c56b01f03d8e9850d077c867e6bccd77e20f5b', 380, 16,
     'bec9e25d4619723d3205f8ad7aa4f50b85740332309c9cffa6ea37b467dc753c'),
    ('v4_ua_bridge_pair_v1_guarded_v2', '3c99a5cc3dc8435191c7827a64fa0b0fe3e4b736fece988cdc08613648d487af', 396, 16,
     'f4007f453ab5a710ef76314167d49c428a8a0fede205ddd25d1b7fd12fdc79c0'),
    ('v4_affine_replication_v1', '0c5c349e8377286bf259bc8aa33b21d0b5b868a0d12361126e00fd6b34a5711f', 412, 32,
     '7e07f726af6740ceae50796766dbbde7837f171f66f62234b8ddbf109cd8c04b'),
    ('v4_c_ua_pair_v1', '1be771b20a3bba66a246b2012ebd2cb3dc70c04fa6333ac98ff7532be1267e43', 444, 32,
     '5f2c1c8b2398f2334180f9036793c516150248f4f53c813a763c972cc26b0e81'),
    ('20261130_v4_c_ua_gap_validation_v1', 'a88a58c7d0811b60f2ec6ce23322ad1408c85f86ae46942b589cbe631d91114f', 476, 32,
     'e8fd5743f224a2367ea12d49becd9df86a1a1a044ab706930b8c6b13fbeceafa'),
)

INTERRUPTED_DUPLICATE = (
    'data/v4_fresh_dev/.20261126_v4_uf_stratified_v1.interrupted-4108188/private/lineage.json',
    'data/v4_fresh_dev/20261126_v4_uf_stratified_v1/private/lineage.json',
    '28c82a20adce8f1c0e6a74a61d41024fa4218f1f68f65a346cb47f04b8296d6b',
)
NEW_BATCH_ID = 'v4_c_ua_independent_replication_v4'


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _inside(relative):
    path = ROOT / relative
    require(path.resolve() == path and path.is_file() and not path.is_symlink(), f'Unsafe or missing file: {relative}')
    return path


def audit():
    expected_runs = {batch for batch, *_ in BATCHES}
    observed_runs = {p.parent.name for p in (ROOT / 'runs').glob('*/generation_receipt.json')
                     if p.is_file() and 'dedup' in json.loads(p.read_bytes())}
    allowed_runs = (expected_runs, expected_runs | {NEW_BATCH_ID})
    require(observed_runs in allowed_runs,
            f'Committed generation receipt set changed: missing={sorted(expected_runs-observed_runs)}, '
            f'added={sorted(observed_runs-expected_runs)}')
    # Once the current batch is generated, independently validate its committed receipt/lineage
    # but keep the historical exclusion base and returned audit summary at 508 families.
    if NEW_BATCH_ID in observed_runs:
        candidate_receipt_path = _inside(f'runs/20261201_{NEW_BATCH_ID}/generation_receipt.json')
        candidate = json.loads(candidate_receipt_path.read_bytes())
        require(candidate['batch_id'] == NEW_BATCH_ID
                and candidate['dedup']['known_families'] == 508
                and candidate['dedup']['new_families'] == 32
                and candidate['dedup']['archive_family_pairs'] == 508 * 32,
                'Current batch generation receipt differs from its frozen design')
        candidate_run = ROOT / 'runs' / f'20261201_{NEW_BATCH_ID}'
        candidate_regs = [p for p in (candidate_run / 'generation_registration.json',
                                      candidate_run / 'registration.json') if p.is_file()]
        require(any(_sha(p) == candidate['registration_sha256'] for p in candidate_regs),
                'Current batch generation receipt is not bound to a saved registration')
        candidate_data = candidate['data_path']
        require(isinstance(candidate_data, str) and not Path(candidate_data).is_absolute()
                and '..' not in Path(candidate_data).parts, 'Unsafe current batch data path')
        candidate_lineage = _inside(f'{candidate_data}/private/lineage.json')
        require(_sha(candidate_lineage) == candidate['lineage_sha256'],
                'Current batch lineage hash differs from its receipt')
        candidate_lineage_value = json.loads(candidate_lineage.read_bytes())
        require(candidate_lineage_value['batch_id'] == NEW_BATCH_ID
                and len(candidate_lineage_value['rows']) == 32
                and candidate_lineage_value['checks'] == candidate['dedup'],
                'Current batch lineage differs from its receipt')

    total = 112
    unique_rows = 0
    keys = set()
    committed_lineages = {}
    rows_report = []
    for batch, receipt_sha, expected_known, new_count, lineage_sha in BATCHES:
        run = ROOT / 'runs' / batch
        batch_id = {'v4_ua_bridge_pair_v1_guarded_v2': 'v4_ua_bridge_pair_v1',
                    '20261130_v4_c_ua_gap_validation_v1': 'v4_c_ua_gap_validation_v1'}.get(batch, batch)
        receipt_path = _inside(f'runs/{batch}/generation_receipt.json')
        require(_sha(receipt_path) == receipt_sha, f'Generation receipt pin changed: {batch}')
        receipt = json.loads(receipt_path.read_bytes())
        require(receipt['batch_id'] == batch_id and receipt['dedup']['known_families'] == expected_known
                and receipt['dedup']['new_families'] == new_count and receipt['lineage_sha256'] == lineage_sha,
                f'Unexpected family catalog receipt: {batch}')
        require(expected_known == total, f'Broken cumulative family chain before {batch}: {expected_known} != {total}')
        registrations = [p for p in (run / 'registration.json', run / 'generation_registration.json') if p.is_file()]
        matching = [p for p in registrations if _sha(p) == receipt['registration_sha256']]
        require(len(matching) == 1, f'Generation registration binding differs: {batch}')
        data_path = receipt['data_path']
        require(isinstance(data_path, str) and not Path(data_path).is_absolute()
                and '..' not in Path(data_path).parts, f'Unsafe data path in receipt: {batch}')
        lineage_path = _inside(f'{data_path}/private/lineage.json')
        require(_sha(lineage_path) == lineage_sha, f'Lineage hash differs: {batch}')
        lineage = json.loads(lineage_path.read_bytes())
        require(lineage['batch_id'] == batch_id and len(lineage['rows']) == new_count
                and lineage['checks'] == receipt['dedup']
                and receipt['dedup']['archive_family_pairs'] == expected_known * new_count,
                f'Lineage replay summary differs: {batch}')
        for row in lineage['rows']:
            key = (lineage['namespace'], batch_id, row.get('n'), row.get('index'), row.get('baseline_km'))
            require(type(key[2]) is int and type(key[3]) is int and 0 <= key[3] < new_count and key not in keys,
                    f'Duplicate or malformed lineage key: {batch}/{key}')
            keys.add(key)
        unique_rows += new_count
        total += new_count
        committed_lineages[batch] = lineage_path
        rows_report.append({'batch_id': batch, 'known_before': expected_known, 'new': new_count,
                            'receipt_sha256': receipt_sha, 'lineage_sha256': lineage_sha})

    orphan_path, committed_path, expected_sha = INTERRUPTED_DUPLICATE
    orphan, committed = _inside(orphan_path), _inside(committed_path)
    require(_sha(orphan) == _sha(committed) == expected_sha,
            'Interrupted UF lineage is not byte-identical to the committed lineage; catalog must be reconciled')
    hidden_lineages = [p for p in (ROOT / 'data/v4_fresh_dev').rglob('lineage.json')
                       if any(part.startswith('.') for part in p.relative_to(ROOT / 'data/v4_fresh_dev').parts)]
    require({p.relative_to(ROOT).as_posix() for p in hidden_lineages} == {orphan_path},
            'Additional hidden or interrupted lineage requires explicit reconciliation')
    require(total == 508 and unique_rows == 396 and len(keys) == unique_rows,
            'Known-family cumulative count differs')
    return {'status': 'PASS_KNOWN_CATALOG_RECONCILED', 'known_unique_families': total,
            'new_lineage_rows': unique_rows, 'committed_batches': rows_report,
            'interrupted_copy': {'path': orphan_path, 'duplicate_of': committed_path,
                                 'sha256': expected_sha, 'additional_unique_families': 0},
            'full_source_catalog_coverage': False, 'unknown_history_excluded': False}


if __name__ == '__main__':
    print(json.dumps(audit(), sort_keys=True, indent=2))
