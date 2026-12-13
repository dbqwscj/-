"""Run the complete Value Plus replication from raw Tushare CSVs."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from pathlib import Path
import sys

from value_plus.final_study import run
from value_plus.pipeline import run as run_legacy
from value_plus.settings import Settings

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--csi500", type=Path)
    p.add_argument("--legacy-study", action="store_true", help="Run the earlier M/R and AVP diagnostics.")
    p.add_argument("--start", type=int, default=20160101)
    p.add_argument("--end", type=int, default=20251231)
    p.add_argument("--validation-start", type=int, default=20200101)
    p.add_argument("--review-start", type=int, default=20230101)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--fee-bps", type=float, default=10)
    args = p.parse_args()
    if args.csi500 and not args.legacy_study:
        p.error("--csi500 is available only with --legacy-study.")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = Settings(start=args.start,end=args.end,n=args.n,fee=args.fee_bps/10000,
                   validation=args.validation_start,review=args.review_start)
    if args.legacy_study:
        run_legacy(args.data, args.out, args.csi500, cfg)
    else:
        run(args.data, args.out, cfg)

if __name__ == "__main__":
    main()
