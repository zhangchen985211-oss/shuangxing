"""Static, read-only first preflight. No renderer, worker or scorer is loaded."""

from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform

from audit_project_optimization_20261130 import ROOT, TRIAL, BRIDGE, checked_json, require


REVIEW = 'runs/20261130_project_optimization_review_v1/'
DRAFT = REVIEW + 'affine_replication_draft.json'
OLD_DRAFT = str(Path(TRIAL).with_name('presampling_registration.json'))
OLD_GENERATION = str(Path(TRIAL).with_name('generation_receipt.json'))
BRIDGE_GENERATION = BRIDGE + 'generation_receipt.json'
ALLOWED_EVIDENCE = (REVIEW + 'result.json', OLD_DRAFT, OLD_GENERATION, BRIDGE_GENERATION)


def planned_cohort(draft, generations):
    count, first = 0, draft['cohort']['uf_first_per_cell']
    cells = draft['cohort']['families_per_n_baseline_km']
    require(set(cells) == {'6', '8'} and all(set(sub) == {'0.3', '3.0'} for sub in cells.values()),
            'Expected four fixed sampling cells')
    for values in cells.values():
        for n in values.values():
            require(type(n) is int and n > 0 and type(first) is int and n == 2 * first,
                    'Unbalanced order within design cell')
            count += n
    old, bridge = generations
    first_dedup, bridge_dedup = old['dedup'], bridge['dedup']
    for receipt in generations:
        d = receipt['dedup']
        require(d['no_replacement'] is True and d['new_families'] == receipt['families']
                and all(d[k] == 0 for k in ('orbit_conflicts', 'recorded_id_conflicts', 'stream_conflicts')),
                'Invalid prior generation boundary')
    history = bridge_dedup['known_families'] + bridge['families']
    require(first_dedup['known_families'] + old['families'] == bridge_dedup['known_families']
            and history == draft['cohort']['minimum_known_exclusion_families'], 'Missing prior families')
    require(count == draft['cohort']['families'] and draft['truth_policy']['score_after_all_terminals_locked'] == 2 * count
            and draft['cohort']['allow_redraw_or_replace'] is False
            and draft['cohort']['allow_enrichment_on_screening_or_admission'] is False,
            'The declared roster must stay intact through scoring')
    return count, history


def preflight():
    path = ROOT / DRAFT
    require(path.resolve() == path, 'Expected canonical draft')
    bytes_ = path.read_bytes()
    draft = json.loads(bytes_)
    pins = draft['evidence_sha256']
    require(set(pins) == set(ALLOWED_EVIDENCE), 'Only the metadata allowlist may be read')
    require(draft['status'] == 'DRAFT_BEFORE_NEW_EXECUTOR_AND_PRESAMPLING_LOCK', 'This check cannot launch a run')
    review, old_draft, old_gen, bridge_gen = [checked_json(p, pins[p]) for p in ALLOWED_EVIDENCE]
    require(review['next'] == 'PREPARE_INDEPENDENT_AFFINE_PAIR', 'Audit has not supported another paired check')
    count, history = planned_cohort(draft, (old_gen, bridge_gen))
    prior = old_draft['execution_contract']
    jobs, limits = prior['jobs'], prior['resources']
    uf, ua = jobs['UF'], jobs['UA']
    us, vs = uf['solver'], ua['solver']
    require(draft['arms'] == ['UF', 'UA'] and {**ua, 'solver': us, 'arm': 'UF'} == uf
            and {k: v for k, v in vs.items() if k not in ('method', 'affine_selection')}
            == {k: v for k, v in us.items() if k != 'method'}
            and us['beam_width'] == 32 and us['additional_starts_per_mapping'] == 22
            and us['confirmation_policy'] == 'candidate_only'
            and vs['affine_selection'] == 'keep_original_24_then_affine_support_outside_original_32_restore_unused_tail_v1',
            'Historical frozen arm configs differ from the intended single-factor test')
    scoring = prior['scoring']
    require(scoring['protocol']['protocol'] == 'v4-candidate-eval-v1' and scoring['same_tracking_and_admission_required']
            and draft['resource'] == {'commit_wall_s_exclusive': limits['wall_s'], 'outer_s': limits['outer_s'],
                                     'affine_wall_s_exclusive': scoring['affine_wall_limit_s'],
                                     **{k: limits[k] for k in ('memory_bytes', 'file_bytes', 'threads')}},
            'Frozen evaluation or resource limit differs')
    live = {k: platform.python_version() if k == 'python' else metadata.version(k) for k in prior['runtime']}
    require(live == prior['runtime'], 'Original worker package versions differ from the environment')
    sources = prior['source_sha256']
    for rel, digest in sources.items():
        p = Path(rel)
        check = ROOT / p
        require(not p.is_absolute() and '..' not in p.parts and p.parts[0] in ('scripts', 'reports', 'docs', 'dualstar_assoc')
                and p.suffix in ('.py', '.md', '.sh', '.json') and check.resolve() == check,
                f'Unexpected path in historical code closure: {rel}')
        require(sha256(check.read_bytes()).hexdigest() == digest, f'Prior code/protocol digest changed: {rel}')
    batch = draft['proposed_batch_id']
    require(batch == 'v4_affine_replication_v1' and all(not (ROOT / f'{base}/{batch}').exists()
                                                       for base in ('runs', 'data/v4_fresh_dev')),
            'Proposed fresh run paths already exist')
    return {'status': 'PASS_STATIC_READINESS_ONLY', 'plan_sha256': sha256(bytes_).hexdigest(),
            'verified_source_files': len(sources), 'verified_runtime': live,
            'planned_families': count, 'planned_terminals': 2 * count, 'known_exclusion_floor': history,
            'ready_to_sample': False, 'opened_imgs_or_labels': False,
            'pending': ['new scoped 32-family executor and fixture regressions',
                        'isolated generator/no-score engineering smoke and full registered catalog reconciliation',
                        'final presampling record binding generator, code, order and budget']}


if __name__ == '__main__':
    print(json.dumps(preflight(), indent=2, sort_keys=True, allow_nan=False))
