"""Narrow, local bridge to the existing Synthetic Factory reference oracles."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    # An explicit trusted checkout, never a path taken from a record.
    root = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(root))
    from pipelines.oracle_grounded import canon, oracles, record

    request = json.load(sys.stdin)
    if oracles.module_digest() != request["module_digest"]:
        raise ValueError("unreviewed Factory measurement module")
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"], text=True
    ).strip()
    # This bridge does not attest to working tree cleanliness. Omit that
    # attestation even for accepted reference results. Ignore runtime env vars.
    run = record.RecordRunContext(
        round_number=request["round"], commit=commit, dirty=None, environ={}
    )
    for family, index in request["trials"]:
        row = record.build_record(family, index, request["seed"], run)
        checks = record.classify(row)
        if checks["envelope"] or checks["status"]:
            raise ValueError(f"invalid envelope or verdict for {row['id']}")
        status, digest = record.reproduce(row, environ={})
        if status != "reproduced" or digest != row["result_hash"]:
            raise ValueError(f"measurement replay failed for {row['id']}")
        print(canon.dumps_record(row))


if __name__ == "__main__":
    main()
