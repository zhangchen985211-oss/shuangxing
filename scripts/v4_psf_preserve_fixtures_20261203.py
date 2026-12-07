"""New geometric and noise random streams for preserved-measurement study."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


EXPERIMENT_ID = 'psf_preserve_20261203'
NAMESPACES = {'validation': 2026120342, 'smoke': 2026120343}


def _private_generator():
    source = Path(__file__).with_name('v4_joint_psf_fixtures_20261203.py')
    spec = spec_from_file_location(f'{__name__}._private_frozen_generator', source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SPLIT_SEED_NAMESPACES = dict(NAMESPACES)
    return module


_GENERATOR = _private_generator()


def plan(split):
    if split not in NAMESPACES:
        raise ValueError('Expected validation or smoke')
    cases = _GENERATOR.plan(split)
    for case in cases:
        case['case_id'] = f'{EXPERIMENT_ID}/{case["case_id"]}'
        case['family_id'] = f'{EXPERIMENT_ID}/{case["family_id"]}'
    return cases


def render(case):
    return _GENERATOR.render(case)


def configuration():
    return {'experiment_id': EXPERIMENT_ID, 'split_seed_namespaces': dict(NAMESPACES),
            'case_count': {'validation': 488, 'smoke': 8},
            'random_streams': {'geometry': 0, 'noise': 1, 'generator': 'private frozen 20261203 pixel fixture'},
            'distribution_and_noise': 'unchanged from v4_joint_psf_fixtures_20261203',
            'previous_streams': {'joint_psf': [2026120311, 2026120312, 2026120313],
                                 'guarded_fallback': [2026120332, 2026120333]}}
