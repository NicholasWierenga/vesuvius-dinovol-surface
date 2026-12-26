"""Print a synthetic shortlist using the B8 linked demonstration, without a GUI."""

import os

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
import json
from distinct import shortlist, support
from viewer_pair_data import Pair
from viewer_pair_demo import pair


def demo(spaced=False):
    data = Pair(pair())
    src = data.fields["A"]
    data.select("A", *src.absolute(*src.default_uv))
    query = data.last
    target = data.fields["B"]
    scores = query.maps["B"]
    hits = shortlist(scores, target.zyx, target.valid, query.zyx, 10, spaced=spaced)
    rows = []
    used = set(support(query.zyx)) - {-1}
    for i, score, rank in hits:
        y, x = divmod(i, target.shape[1])
        point = target.zyx[y, x]
        active = set(support(point)) - {-1}
        if not active or active & used:
            raise ValueError("demo support overlap")
        used.update(active)
        rows.append(dict(uv=target.absolute(x, y), xyz=point[::-1].tolist(), score=score, raw_rank=rank))
    return dict(
        synthetic=True,
        source=query.field,
        target="B",
        click_uv=query.uv,
        disjoint=True,
        spaced=spaced,
        hits=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spaced", action="store_true")
    print(json.dumps(demo(parser.parse_args().spaced), indent=2, allow_nan=False))
