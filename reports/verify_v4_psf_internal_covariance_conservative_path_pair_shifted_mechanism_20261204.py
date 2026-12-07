"""Verify the conservative guard using the existing independent recount."""

import sys


def run():
    import run_v4_psf_internal_covariance_conservative_path_pair_shifted_mechanism_20261204 as runner
    import run_v4_psf_internal_covariance_guard_20261204 as base
    import v4_psf_internal_covariance_conservative_path_pair_guard_20261204 as guard
    import v4_psf_internal_covariance_conservative_path_pair_shifted_mechanism_fixtures_20261204 as fixtures

    runner.configure()
    base.fixtures = fixtures
    base.guard = guard
    base.bind_screen()
    sys.modules['run_v4_psf_internal_covariance_guard_shifted_mechanism_20261204'] = runner
    sys.modules['run_v4_psf_internal_covariance_guard_20261204'] = base
    sys.modules['v4_psf_internal_filter_covariance_guard_shifted_mechanism_fixtures_20261204'] = fixtures
    sys.modules['v4_psf_internal_covariance_ambiguity_guard_20261204'] = guard
    # The shifted verifier exposes a main routine that imports the aliased
    # runner and standard guard verifier. Reuse its independent recount after
    # redirecting every module-level dependency to this registered study.
    import verify_v4_psf_internal_covariance_guard_20261204 as base_verifier
    base_verifier.OUT = runner.OUT
    base_verifier.PARENT = runner.PARENT
    base_verifier.main()
    return {'verified': True}


if __name__ == '__main__':
    run()
