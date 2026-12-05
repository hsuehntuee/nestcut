"""Many greedy runs with different orders and weights in parallel; the best wins."""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from .cluster import cluster_parts
from .engine import Layout, Nester, Orient, make_order
from .geometry import affine, compose


# ==================================================================================================
# 3. Search: many greedy runs with different part orders and weights, best one wins
# ==================================================================================================
def _one_run(job):
    parts, params, how, seed, seconds, rec = job
    rng = np.random.default_rng(seed) if seed else None
    base = params
    if rng is not None:
        params = replace(params,
                         w_share=params.w_share * float(rng.choice([0.4, 1.0, 1.0, 2.5])),
                         w_x=params.w_x * float(rng.choice([0.4, 1.0, 2.5])),
                         w_touch=params.w_touch * float(rng.choice([0.0, 1.0, 3.0])),
                         w_len=params.w_len * float(rng.choice([0.1, 0.3, 1.0, 1.0])),
                         w_dead=params.w_dead * float(rng.choice([0.5, 1.0, 2.0])),
                         w_big=params.w_big * float(rng.choice([0.0, 1.0, 3.0])),
                         lookahead=int(rng.choice([1, 1, 1, 1, 1, 4])))
    try:
        nester = Nester(parts, params)
        if params.rec_dir:
            nester.rec_file = os.path.join(params.rec_dir, rec + ".jsonl")
        lay = nester.run(make_order(parts, how, rng))
        lay.params = replace(nester.P, w_share=base.w_share)      # every run is judged by the same cost
        first = lay.cost()
        moves = wins = 0
        if seconds > 0 and not lay.failed:
            moves, wins = nester.refine(lay, seconds, rng or np.random.default_rng(12345))
    except Exception as e:                                        # a failed run must not sink the search
        return {"cost": math.inf, "error": f"{type(e).__name__}: {e}", "how": how, "seed": seed}
    live = [s for s in lay.sheets if s.items]
    return {
        "cost": lay.cost(), "first_cost": first, "moves": moves, "wins": wins, "how": how, "seed": seed, "rec": [rec],
        "shared": lay.shared, "failed": lay.failed, "used": lay.used_length, "sheets": len(live),
        "failed_names": [leaf.name for i in lay.failed for leaf, _ in (parts[i].members or [(parts[i], None)])],
        "placements": {tag: (si, o.rot, o.flip, float(x), float(y)) for si, s in enumerate(live) for tag, o, x, y in s.items},
    }


def _elite_run(job):
    """Rebuild a layout from its placements and keep refining it with a new seed."""
    parts, params, placements, seed, seconds, rec, origin = job
    rng = np.random.default_rng(seed)
    try:
        nester = Nester(parts, params)
        if params.rec_dir:
            nester.rec_file = os.path.join(params.rec_dir, rec + ".jsonl")
        sheets = [nester.new_sheet() for _ in range(1 + max(si for si, *_ in placements.values()))]
        for i, (si, rot, flip, x, y) in placements.items():
            o = next(o for o in nester.orients(i) if o.rot == rot and o.flip == flip)
            sheets[si].add(o, x, y, nester.P.fill_holes, i)
        nester.record({"op": "clear"})                      # the stream continues from this state
        for sh in sheets:
            for i, o, x, y in sh.items:
                nester.record_add(i, o, sh, x, y, quiet=True)
        nester.commit_events(force=True)
        lay = Layout(parts, sheets, [], replace(nester.P, w_share=params.w_share))
        first = lay.cost()
        moves, wins = nester.refine(lay, seconds, rng)
    except Exception as e:
        return {"cost": math.inf, "error": f"{type(e).__name__}: {e}", "seed": seed}
    live = [s for s in lay.sheets if s.items]
    return {
        "cost": lay.cost(), "first_cost": first, "moves": moves, "wins": wins, "how": "elite", "seed": seed, "rec": origin + [rec],
        "shared": lay.shared, "failed": [], "failed_names": [], "used": lay.used_length, "sheets": len(live),
        "placements": {tag: (si, o.rot, o.flip, float(x), float(y)) for si, s in enumerate(live) for tag, o, x, y in s.items},
    }


def _run_all(fn, todo, jobs, log):
    results = None
    if jobs > 1 and len(todo) > 1:
        try:
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                results = list(ex.map(fn, todo))
        except Exception as e:                      # e.g. not enough memory to start the workers
            log(f"  parallel search failed ({type(e).__name__}), running in one process")
    if results is None:
        results = [fn(t) for t in todo]
    return results


def expand(parts, placements):
    """Placements of (possibly clustered) parts -> list of (sheet, leaf Part, 2x3 matrix)."""
    out, cache = [], {}
    for i, (si, rot, flip, x, y) in sorted(placements.items()):
        key = (id(parts[i]), rot, flip)
        o = cache.get(key) or cache.setdefault(key, Orient(parts[i], rot, flip))
        M = affine(rot, flip, x - o.off[0], y - o.off[1])
        for leaf, L in (parts[i].members or [(parts[i], affine())]):
            out.append((si, leaf, compose(M, L)))
    return out


def search(parts, params, tries=24, jobs=None, seconds=0.0, cluster=True, elites=3, log=print):
    kinds = ["area", "bbox", "dim", "perimeter"]
    variants = [parts]
    if cluster:
        blocks = cluster_parts(parts, params, log)
        if any(p.members for p in blocks):
            variants = [blocks, parts]                 # odd runs keep single parts as a safeguard
    todo = [(variants[k % len(variants)], params, kinds[(k // len(variants)) % 4],
             0 if k < 4 * len(variants) else params.seed * 1000 + k, seconds, f"run_{k:02d}") for k in range(max(1, tries))]
    jobs = jobs or max(1, (os.cpu_count() or 2) - 1)
    results = _run_all(_one_run, todo, min(jobs, len(todo)), log)
    for k, r in enumerate(results):
        r["job"] = k
    errors = [r["error"] for r in results if "error" in r]
    if errors:
        log(f"  {len(errors)} of {len(results)} runs failed ({errors[0]})")
    results = sorted((r for r in results if "error" not in r), key=lambda r: r["cost"])
    if not results:
        raise SystemExit("every run failed: " + errors[0])
    best = results[0]
    if seconds > 0 and elites > 0:
        # second stage: the best layouts of the first stage are refined further,
        # several seeds each, so the search converges instead of restarting
        top = [r for r in results if not r["failed"]][:elites]
        per = max(1, jobs // max(1, len(top)))
        todo2 = [(todo[r["job"]][0], params, r["placements"], params.seed * 7919 + 100 * n + m, seconds, f"elite_{n}_{m}", r["rec"])
                 for n, r in enumerate(top) for m in range(per)]
        res2 = _run_all(_elite_run, todo2, min(jobs, len(todo2)), log)
        for r, t in zip(res2, todo2):
            r["job"] = next(j for j in range(len(todo)) if todo[j][0] is t[0])
        res2 = sorted((r for r in res2 if "error" not in r), key=lambda r: r["cost"])
        if res2 and res2[0]["cost"] < best["cost"] - 1e-6:
            log(f"  elite stage: {len(res2)} continuations, cost {best['cost']:.0f} -> {res2[0]['cost']:.0f}")
            best = res2[0]
        else:
            log(f"  elite stage: {len(res2)} continuations, no further gain")
    best["leaves"] = expand(todo[best["job"]][0], best["placements"])
    if len(variants) > 1:
        log(f"  winner uses {'clustered blocks' if best['job'] % 2 == 0 else 'single parts'}")
    if params.width is None:
        used = [r["used"] for r in results]
        log(f"  search: {len(results)} runs, strip length best {best['used']:.1f} / median {float(np.median(used)):.1f} / worst {max(used):.1f} mm")
    else:
        n = [r["sheets"] for r in results]
        log(f"  search: {len(results)} runs, sheets best {best['sheets']} / worst {max(n)}")
    gain = [1 - r["cost"] / r["first_cost"] for r in results if r["moves"] and r["first_cost"] > 0]
    if gain:
        log(f"  rip-up and re-place: {sum(r['moves'] for r in results)} moves, {sum(r['wins'] for r in results)} accepted, "
            f"cost lowered by {100 * float(np.mean(gain)):.1f}% on average")
    return best
