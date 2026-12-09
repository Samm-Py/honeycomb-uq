"""Ablate CPU coordinate caching and grouped evaluation on identical queries."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np
from numpy.testing import assert_array_equal
import sparrow_srom as ss

ROOT = Path(__file__).resolve().parents[2]


def measure(function, repeats, loops):
    function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(loops): function()
        samples.append((time.perf_counter()-start)/loops)
    return {'seconds': samples, 'median_seconds': statistics.median(samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='benchmarks/prepared_evaluation/results.json')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--loops', type=int, default=5)
    args = parser.parse_args()
    cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')), platform.processor())
    result = {'platform': platform.platform(), 'cpu': cpu,
              'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
              'python': platform.python_version(),
              'numpy': np.__version__, 'seed': 912, 'repeats': args.repeats, 'loops': args.loops,
              'sources': {p: sha256((ROOT/p).read_bytes()).hexdigest() for p in (
                  'include/sparrow_srom/atlas.hpp', 'include/sparrow_srom/prepared.hpp',
                  'src/python_module.cpp', 'python/sparrow_srom/prepared.py',
                  'python/sparrow_srom/surrogate.py', 'benchmarks/prepared_evaluation/run.py')},
              'cases': []}
    for d, rank, cells, order, n in (
            (120, 3, 256, 2, 8192), (120, 3, 1200, 6, 65536),
            (120, 3, 1, 6, 8192), (120, 120, 64, 1, 8192),
            (120, 120, 64, 2, 8192), (20, 20, 64, 3, 8192),
            (120, (1, 3, 8), 256, (0, 2, 6), 16384),
            (120, 3, 256, 2, 32)):
        rng = np.random.default_rng(912)
        anchors = rng.normal(size=(cells, d))
        inp = ss.InputSROM(anchors, np.full(cells, 1/cells))
        if isinstance(rank, tuple):
            ranks, orders = np.resize(rank, cells), np.resize(order, cells)
            directions = [np.linalg.qr(rng.normal(size=(d, r)))[0] for r in ranks]
            rows = [rng.normal(size=comb(int(r+p), int(p))) for r, p in zip(ranks, orders)]
        else:
            directions = None if rank == d else np.linalg.qr(rng.normal(size=(d, rank)))[0]
            rows, orders = rng.normal(size=(cells, comb(rank+order, order))), order
        s = ss.SROM.from_jets(inp, rows, order=orders, directions=directions)
        x = rng.normal(size=(n, d))
        base = s.prepare(x, max_cache_bytes=0)
        expected = s.predict(base)
        expected_prefixes = s.predict_truncations(base)
        case = {'dimension': d, 'rank': rank, 'cells': cells, 'order': order, 'queries': n,
                'modes': {}}
        for name, cache, group in (('assignment_only', False, False), ('coordinates', True, False),
                                   ('grouped', False, True), ('both', True, True)):
            prepare = lambda: s.prepare(base, cache_coordinates=cache, group_by_cell=group)
            p = prepare()
            assert_array_equal(s.predict(p), expected)
            assert_array_equal(s.predict_truncations(p), expected_prefixes)
            mode = {'cache_info': p.cache_info,
                    'prepare_from_assigned': measure(prepare, args.repeats, 1), 'prediction': {}}
            for threads in (1, 4):
                mode['prediction'][str(threads)] = measure(
                    lambda: s.predict(p, threads=threads), args.repeats, args.loops)
            case['modes'][name] = mode
        result['cases'].append(case)
        times = {key: round(value['prediction']['1']['median_seconds']*1000, 3)
                 for key, value in case['modes'].items()}
        print((d, rank, cells, order, n), times, flush=True)
    Path(args.output).write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__': main()
