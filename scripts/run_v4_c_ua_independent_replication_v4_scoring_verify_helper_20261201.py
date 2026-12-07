"""Emit only the frozen runner's read-only verification JSON for scoring authorization."""

import audit_v4_c_ua_generated_roster_after_prediction_v4_20261201 as corrected_catalog
import run_v4_c_ua_independent_replication_v4_20261201 as runner

runner.catalog.audit = corrected_catalog.audit
runner.main(['verify'])
