"""Time only GidPool lookups using deterministic synthetic integer requests."""
import argparse
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

from bmtk.simulator.pointnet.gids import GidPool


def compare(name, labels, queries, repeats):
    pool = GidPool()
    pool.add_nestids(name, labels, np.arange(1, len(labels) + 1))

    def original(keys):
        return pool._nestid_lu[name].loc[keys]['nest_ids'].values

    def candidate(keys):
        return pool.get_nestids(name, keys)

    # Check every result and warm the index outside the timed sections.
    for keys in queries:
        expected = original(keys)
        result = candidate(keys)
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == expected.dtype

    elapsed = {original: [], candidate: []}
    for i in range(repeats):
        order = (original, candidate) if i % 2 == 0 else (candidate, original)
        for lookup in order:
            start = perf_counter()
            for keys in queries:
                lookup(keys)
            elapsed[lookup].append(1000 * (perf_counter() - start))

    before, after = (median(elapsed[f]) for f in (original, candidate))
    print(f'{name}: .loc {before:.2f} ms, get_nestids {after:.2f} ms, {before / after:.2f}x')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--population', type=int, default=50000)
    parser.add_argument('--calls', type=int, default=1000)
    parser.add_argument('--width', type=int, default=112)
    parser.add_argument('--repeats', type=int, default=7)
    args = parser.parse_args()
    if min(vars(args).values()) < 1:
        parser.error('all counts must be positive')

    rng = np.random.default_rng(42)
    labels = np.arange(args.population, dtype=np.int64) + 100
    requests = rng.integers(len(labels), size=(args.calls, args.width))
    print(f'NumPy {np.__version__}, pandas {pd.__version__}, {args.calls} calls, '
          f'{requests.size} IDs per pass, median of {args.repeats} passes')
    for name, ids in [('dense', labels), ('sparse', 2 * labels), ('shuffled', rng.permutation(labels))]:
        compare(name, ids, ids[requests], args.repeats)


if __name__ == '__main__':
    main()
