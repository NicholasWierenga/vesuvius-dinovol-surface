"""Retrospective comparison on a pinned Study, excluding query from all arms."""

import numpy as np
from shortlist_bench import audit
from shortlist_bench import baseline
import distinct
import replay
from shortlist_bench.timing import measure


def require(ok, why):
    if not ok:
        raise ValueError(why)


def separated_fields(study):
    """Prove disjoint bank *supports* across fields before the same-bank oracle."""
    bounds = []
    for field in ("A", "B"):
        view = study.views[field]
        real = view.zyx[view.mask]
        require(
            len(real)
            and np.isfinite(real).all()
            and (real >= 0).all()
            and (real < (19400, 7703, 7703)).all(),
            "expected supported in-volume geometry",
        )
        require(tuple(view.step_uv) == (1, 1), "require unit-step Study")
        hi = (2424, 962, 962)
        first = np.floor(np.clip((real.min(axis=0) + 0.5) / 8 - 0.5, 0, hi))
        last = np.ceil(np.clip((real.max(axis=0) + 0.5) / 8 - 0.5, 0, hi))
        bounds.append((first, last))
    (l0, h0), (l1, h1) = bounds
    require(((l0 > h1) | (l1 > h0)).any(), "require strictly disjoint target field token extents")


def exhaustive(bank, scores, order, query_flat, k):
    """Independent greedy on field-local Study IDs. Never compare IDs across banks."""

    def active(i):
        return set(bank._ids[i][bank._w[i] > 0].tolist())

    taken = set() if query_flat is None else active(query_flat)
    result = []
    for rank, i in enumerate(order, 1):
        keys = active(i)
        require(keys, "empty stencil on valid feature")
        if taken.isdisjoint(keys):
            result.append((int(i), float(scores.flat[i]), rank))
            taken.update(keys)
            if len(result) == k:
                break
    return result


def blind_grid(view, query):
    """A score-blind 2×5 coverage reference. Native Euclidean minimum 16."""
    valid = view.mask.copy()
    h, w = valid.shape
    yy, xx = np.ogrid[:h, :w]
    selected = []
    previous = np.asarray(query)
    for i, j in np.ndindex(2, 5):
        # Integer distance from the fixed subcell center. Row-major argmin.
        y, x = (2 * i + 1) * h // 4, (2 * j + 1) * w // 10
        dist = (yy - y) ** 2 + (xx - x) ** 2
        dist[~valid] = np.iinfo(np.int64).max
        while valid.any():
            item = int(np.argmin(dist))
            r, c = divmod(item, w)
            point = view.zyx[r, c]
            if all(
                np.dot(point - q, point - q) >= 256
                for q in [previous] + [view.zyx[divmod(p, w)] for p in selected]
            ):
                selected.append(item)
                break
            # Only invoked for a rejected probe. Remove all neighbors of that anchor.
            for q in [previous] + [view.zyx[divmod(p, w)] for p in selected]:
                if np.dot(point - q, point - q) < 256:
                    d = view.zyx - q
                    near = np.einsum("...i,...i->...", d, d) < 256
                    valid[near] = False
                    dist[near] = np.iinfo(np.int64).max
                    break
    return selected


def compare(study, query, target, result):
    field, u, v = query
    view = study.views[target]
    k = 10
    maps, meta = result
    score = maps[target]
    require(np.array_equal(np.isfinite(score), view.mask), "score/mask disagreement")
    click = np.array(meta["zyx"])
    args = (score, view.zyx, view.mask, click)
    kwargs = dict(origin_uv=view.uv, click_uv=(u, v))
    ours, cost = measure(distinct.shortlist, *args, k)
    chosen = blind_grid(view, click)
    valid = np.flatnonzero(view.mask)
    order = valid[np.argsort(-score.ravel()[valid], kind="stable")]
    rank = np.empty(score.size, np.int32)
    rank[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    qflat = None
    if target == field:
        qflat = int(np.ravel_multi_index(view.pixel(u, v), score.shape))
    ref = exhaustive(view.bank, score, order, qflat, k)
    require(ours == ref, "native greedy check failed")
    methods = baseline.controls(*args, k, **kwargs)
    methods["blind_grid"] = [(p, float(score.flat[p]), int(rank[p])) for p in chosen]
    methods["greedy"] = ours
    receipt = replay.create(study, field, u, v, target, k, result=result)
    require(
        ours == [(h["flat_index"], h["score"], h["raw_rank"]) for h in receipt["hits"]],
        "receipt selection disagreement",
    )
    rows = {}
    for name, hits in methods.items():
        require(
            all(p != qflat and score.flat[p] == a and int(rank[p]) == r for p, a, r in hits),
            "raw rank, score or click mismatch",
        )
        m = audit.metrics(*args, hits, k, **kwargs)
        if name in ("linf16", "floor2", "greedy"):
            require(not m["shared_pairs"] and not m["query_shared"], "unexpected shared address")
        m["matches_greedy"] = int(ours == hits)
        rows[name] = m
    return rows, cost, receipt
