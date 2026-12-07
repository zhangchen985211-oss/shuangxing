"""Source-only launcher and aggregate audit for G1, not a generation command."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import run_v4_1_dev_preflight as base
from audit_v4_1_g1_artificial import FIXTURE
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require, write
from v4_f0_worker import NAMESPACES, namespace_ids

WORKER = "scripts/audit_v4_1_g1_artificial.py"
APP = (*base.PROBE_APP, "scripts/v4_1_g1_sampling.py", WORKER)
PARENT = ROOT / "reports/20261120_v4_1_full_dev_v1_registration.json"
OUT = ROOT / "reports/v4_1_g1_artificial_audit_20261120.json"
LOG = ROOT / "runs/logs/20261120_v4_1_g1_artificial_worker.log"


def main():
    require(bool(os.environ.get("STY")), "Use the dedicated screen for the G1 validation chain")
    require(not os.path.lexists(OUT) and not os.path.lexists(LOG), "Do not overwrite an earlier receipt")
    relative, checksum = PARENT.relative_to(ROOT).as_posix(), digest(PARENT)
    require(PARENT.with_suffix(".json.sha256").read_text().split() == [checksum, relative], "Frozen development registration differs")
    parent = load(PARENT)
    require(parent["release_authorized"] is False and parent["role"] == "dev_only", "Incorrect development reference")
    # Reuse the pinned dev source and review the exact copies before mounting;
    # no legacy images, truth, catalog rows or actual seed lists are required.
    files = {p: parent["source_sha256"][p] for p in (f"{base.LEGACY.relative_to(ROOT)}/src/{n}" for n in base.LEGACY_FILES)}
    check_hashes(ROOT, files)
    with TemporaryDirectory(prefix="v41-g1-artificial-") as tmp:
        stage = Path(tmp)
        snapshot = base._snapshot(stage, {"artifact_sha256": files})
        job, out = stage / "job.json", stage / "output"
        out.mkdir()
        flags = dict.fromkeys(("generation_authorized", "release_authorized", "scoring_authorized"), False)
        write(job, {"kind": FIXTURE, **flags})
        host = namespace_ids()
        base._invoke(base._command(WORKER, APP, job, out, snapshot=snapshot), LOG, 20)
        require({x.name for x in out.iterdir()} == {"receipt.json"}, "Unexpected artificial artifacts")
        receipt = load(out / "receipt.json")
        iso = receipt.pop("namespace_ids")
        require(set(iso) == set(NAMESPACES) == set(host) and all(host[k] != iso[k] for k in NAMESPACES), "Artificial worker not isolated")
        require(all(receipt[k] is False for k in flags) and receipt["images_rendered"] == 0
                and receipt["old_payloads_accessed"] is False and receipt["formal_seeds_or_roster_created"] is False,
                "Artificial worker scope changed")
    artifacts = {**files, relative: checksum,
                 **{p: digest(ROOT / p) for p in (*APP, "scripts/run_v4_1_g1_artificial.py", "scripts/run_v4_1_g1_artificial_screen.sh",
                                                  "dualstar_assoc/tests/test_v4_1_g1_sampling.py")}}
    write(OUT, {**receipt, "source_only_isolation_verified": True, "environment": base._versions(), "artifact_sha256": artifacts})
    print(receipt["status"], "artificial slots=60; no images or formal data", flush=True)


if __name__ == "__main__":
    main()
