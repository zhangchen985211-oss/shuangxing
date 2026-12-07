"""Run the fixed guard verifier against the held-out mechanism cohort."""

import sys


def run():
    import run_v4_psf_internal_covariance_guard_shifted_mechanism_20261204 as shifted
    import run_v4_psf_internal_covariance_guard_20261204 as base
    import verify_v4_psf_internal_covariance_guard_20261204 as verifier
    import v4_psf_internal_filter_covariance_guard_shifted_mechanism_fixtures_20261204 as fixtures

    shifted.configure(); base.fixtures = fixtures; base.bind_screen()
    verifier.OUT = shifted.OUT; verifier.PARENT = shifted.PARENT
    sys.modules['run_v4_psf_internal_covariance_guard_20261204'] = base
    sys.modules['v4_psf_internal_filter_covariance_guard_fixtures_20261204'] = fixtures
    verifier.main()
    return {'verified': True}


if __name__ == '__main__':
    run()
