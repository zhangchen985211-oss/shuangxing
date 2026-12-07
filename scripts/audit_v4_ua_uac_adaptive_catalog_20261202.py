"""Read-only audit of the 540-family exclusion catalog for the UA/UAC trial."""

from hashlib import sha256
import json
from pathlib import Path

import audit_v4_c_ua_generated_roster_current_v4_20261201 as previous
from v4_candidate_artifacts import ROOT, require


CURRENT_BATCH = 'v4_c_ua_independent_replication_v4'
CURRENT_RECEIPT_SHA = 'f2702fbbfc8cbdb989508ee6324293f200bc858afe3b77796507e0eb78ee2a88'
CURRENT_LINEAGE_SHA = '5c65a4734b6ba5e1f2c4e53b89a5abe3cd348d63c8d04b0050ef01ff7fe2bea5'
CURRENT_KNOWN = 508
CURRENT_NEW = 32


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _inside(relative):
    path = ROOT / relative
    require(path.resolve() == path and path.is_file() and not path.is_symlink(),
            f'Unsafe or missing file: {relative}')
    return path


def _current_batch():
    receipt_path = _inside(f'runs/20261201_{CURRENT_BATCH}/generation_receipt.json')
    require(_sha(receipt_path) == CURRENT_RECEIPT_SHA, 'Current v4 generation receipt pin changed')
    receipt = json.loads(receipt_path.read_bytes())
    dedup = receipt['dedup']
    require(receipt['batch_id'] == CURRENT_BATCH
            and dedup['known_families'] == CURRENT_KNOWN
            and dedup['new_families'] == CURRENT_NEW
            and dedup['archive_family_pairs'] == CURRENT_KNOWN * CURRENT_NEW,
            'Current v4 generation receipt differs from the consumed ancestry')

    run = ROOT / 'runs' / f'20261201_{CURRENT_BATCH}'
    registrations = [p for p in (run / 'generation_registration.json', run / 'registration.json') if p.is_file()]
    require(sum(_sha(path) == receipt['registration_sha256'] for path in registrations) == 1,
            'Current v4 receipt is not bound to exactly one registration')
    data_path = receipt['data_path']
    require(isinstance(data_path, str) and not Path(data_path).is_absolute()
            and '..' not in Path(data_path).parts, 'Unsafe current v4 data path')
    lineage_path = _inside(f'{data_path}/private/lineage.json')
    require(_sha(lineage_path) == CURRENT_LINEAGE_SHA == receipt['lineage_sha256'],
            'Current v4 lineage hash differs from its receipt')
    lineage = json.loads(lineage_path.read_bytes())
    require(lineage['batch_id'] == CURRENT_BATCH and len(lineage['rows']) == CURRENT_NEW
            and lineage['checks'] == dedup,
            'Current v4 lineage differs from its receipt')
    return {'batch_id': CURRENT_BATCH, 'known_before': CURRENT_KNOWN, 'new': CURRENT_NEW,
            'receipt_sha256': CURRENT_RECEIPT_SHA, 'lineage_sha256': CURRENT_LINEAGE_SHA}


def audit():
    """Return the committed ancestry including the consumed current-v4 batch."""
    base = previous.audit()
    current = _current_batch()
    rows = [*base['committed_batches'], current]
    return {
        **base,
        'known_unique_families': CURRENT_KNOWN + CURRENT_NEW,
        'new_lineage_rows': base['new_lineage_rows'] + CURRENT_NEW,
        'committed_batches': rows,
        'consumed_current_batch': current,
    }


if __name__ == '__main__':
    print(json.dumps(audit(), sort_keys=True, indent=2))
