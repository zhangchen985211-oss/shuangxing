"""Run the frozen guard verifier against the second replication cohort."""

import sys


def run():
    import run_v4_psf_internal_covariance_guard_replication_20261204 as replication
    import run_v4_psf_internal_covariance_guard_20261204 as base
    import verify_v4_psf_internal_covariance_guard_20261204 as verifier
    import v4_psf_internal_filter_covariance_guard_replication_fixtures_20261204 as fixtures

    replication.configure()
    base.fixtures = fixtures
    base.bind_screen()
    verifier.OUT = replication.OUT
    verifier.PARENT = replication.PARENT
    sys.modules['run_v4_psf_internal_covariance_guard_20261204'] = base
    sys.modules['v4_psf_internal_filter_covariance_guard_fixtures_20261204'] = fixtures
    verifier.main()
    return {'verified': True}


if __name__ == '__main__':
    run()
