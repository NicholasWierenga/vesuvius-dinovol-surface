"""Select or replay a private shortlist on the registered two-field B8 Study."""

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    sub = parser.add_subparsers(dest="mode", required=True)
    select = sub.add_parser("pick", allow_abbrev=False)
    select.add_argument("field", choices=["A", "B"])
    select.add_argument("u", type=int)
    select.add_argument("v", type=int)
    select.add_argument("--target", choices=["A", "B"], help="default is the opposite field")
    select.add_argument("--k", type=int, default=10)
    select.add_argument(
        "--spaced", action="store_true", help="also require max-axis distance >=16 voxels"
    )
    select.add_argument("--out", type=Path, required=True)
    verify = sub.add_parser("verify", allow_abbrev=False)
    verify.add_argument("receipt", type=Path)
    verify.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[var] = "1"
    from surface import Study
    import replay

    try:
        if args.mode == "pick":
            output = args.out.resolve()
            if (
                not output.parent.is_dir()
                or os.path.lexists(args.out)
                or any(output.is_relative_to(p.resolve()) for p in (args.mesh, args.cache))
            ):
                raise ValueError("use a new file in an existing private directory outside both inputs")
            target = args.target or ("A" if args.field == "B" else "B")
            study = Study(args.mesh, args.cache, native=False)
            doc = replay.create(study, args.field, args.u, args.v, target, args.k, spaced=args.spaced)
            pin = replay.write(args.out, doc)
        else:
            doc = replay.read(args.receipt, args.sha256)
            replay.verify(Study(args.mesh, args.cache, native=False), doc)
            pin = args.sha256.lower()
        print(
            json.dumps(
                dict(
                    action=args.mode,
                    target=doc["target"],
                    returned=len(doc["hits"]),
                    requested=doc["k"],
                    sha256=pin,
                ),
                sort_keys=True,
            )
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
