"""The NumPy and Apache Arrow (pyarrow.compute) sides of the benchmarks, each written the
way its documentation would have it, on the same data as unison/benchmarks.md and timed the
same way: untimed for 2 s, then at least 4 times and for at least 1 s.

    python3 python/benchmarks.py           # a readable report
    python3 python/benchmarks.py --json    # what scripts/regenerate.py reads
"""

import json
import os
import sys
import time

# One thread, as the Unison side has: the BLAS behind NumPy (Accelerate, OpenBLAS) and
# Arrow's thread pool otherwise use every core. (Set before the imports, which read them.)
for var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402

pa.set_cpu_count(1)


def x_of(i):
    return ((i * 7919) % 1000003).astype(np.float64) / 1000003.0


# The data

n = 10_000_000
idx = np.arange(n, dtype=np.uint64)
x = x_of(idx)
y = x_of(idx + 12345)
small = x_of(np.arange(1000, dtype=np.uint64))

# a million rows of 1 to 20 elements: where each starts, and each element's row
r = 1_000_000
lengths = (np.arange(r, dtype=np.int64) * 37) % 20 + 1
starts = np.zeros(r + 1, dtype=np.int64)
np.cumsum(lengths, out=starts[1:])
m = int(starts[-1])
vals = x_of(np.arange(m, dtype=np.uint64))
cols = (np.arange(m, dtype=np.int64) * 7919) % r
v = x_of(np.arange(r, dtype=np.uint64) + 777)
row_of = np.repeat(np.arange(r), lengths)
lengths_f = lengths.astype(np.float64)

x_a, y_a, small_a = pa.array(x), pa.array(y), pa.array(small)
vals_a, cols_a, v_a = pa.array(vals), pa.array(cols), pa.array(v)
rows_a = pa.ListArray.from_arrays(pa.array(starts.astype(np.int32)), vals_a)
row_of_a = pa.array(row_of)

# ten million shapes (a circle, a rectangle or a triangle), as columns: which kind, then
# the sizes (a circle uses only the first)
kind = ((idx * 7919) % 3).astype(np.int8)
size_a = x
size_b = x_of(idx + 1)
kind_a, size_a_a, size_b_a = pa.array(kind), pa.array(size_a), pa.array(size_b)


# the same shapes as Python objects, a class for each kind, as a program would have them
class Circle:
    __slots__ = ("r",)

    def __init__(self, r):
        self.r = r


class Rect:
    __slots__ = ("w", "h")

    def __init__(self, w, h):
        self.w, self.h = w, h


class Triangle:
    __slots__ = ("b", "h")

    def __init__(self, b, h):
        self.b, self.h = b, h


shape_objects = [
    Circle(a) if k == 0 else Rect(a, b) if k == 1 else Triangle(a, b)
    for k, a, b in zip(kind.tolist(), size_a.tolist(), size_b.tolist())
]


# The benchmarks: NumPy


def np_filter_map_sum(a):
    s = a[a > 0.5]
    t = s * 3.0 + 1.0
    return float((t * t).sum())


def np_dot(a, b):
    return float(np.dot(a, b))


def np_min_max_sum(a):
    return (float(a.min()), float(a.max()), float(a.sum()))


# Sums over each row with np.add.reduceat, which adds up contiguous segments given where each
# starts (no row is empty). It is several times faster here than np.bincount over each
# element's row number, the other usual way.


def np_row_variances():
    means = np.add.reduceat(vals, starts[:-1]) / lengths_f
    d = vals - np.repeat(means, lengths)
    return float((np.add.reduceat(d * d, starts[:-1]) / lengths_f).sum())


def np_csr_times_vector():
    return float(np.add.reduceat(vals * v[cols], starts[:-1]).sum())


def py_clipped_ema(a):
    # NumPy has no vectorized form of this recurrence: a loop over the elements
    s = 0.0
    for e in a.tolist():
        s = s + 0.01 * max(-0.1, min(0.1, e - s))
    return s


EMA_CHUNK = 65536
EMA_WEIGHTS = 0.01 * 0.99 ** np.arange(EMA_CHUNK - 1, -1, -1, dtype=np.float64)


def np_ema_chunked(a):
    # s -> 0.99 s + 0.01 e is linear, so a chunk b of k elements takes s to
    # 0.99^k s + sum_j 0.01 * 0.99^(k-1-j) b_j: a dot product with fixed weights
    s = 0.0
    for i in range(0, len(a), EMA_CHUNK):
        b = a[i : i + EMA_CHUNK]
        k = len(b)
        s = 0.99**k * s + float(np.dot(EMA_WEIGHTS[EMA_CHUNK - k :], b))
    return s


def np_total_area():
    areas = np.where(kind == 0, 3.14159 * size_a * size_a, np.where(kind == 1, size_a * size_b, 0.5 * size_a * size_b))
    return float(areas.sum())


def np_count_until(bound, a):
    return int(np.searchsorted(np.cumsum(a), bound, side="right")) + 1


# The benchmarks: Arrow


def pa_filter_map_sum(a):
    s = pc.filter(a, pc.greater(a, 0.5))
    t = pc.add(pc.multiply(s, 3.0), 1.0)
    return pc.sum(pc.multiply(t, t)).as_py()


def pa_dot(a, b):
    return pc.sum(pc.multiply(a, b)).as_py()


def pa_min_max_sum(a):
    mm = pc.min_max(a)
    return (mm["min"].as_py(), mm["max"].as_py(), pc.sum(a).as_py())


def pa_row_variances():
    t = pa.table({"r": pc.list_parent_indices(rows_a), "v": pc.list_flatten(rows_a)})
    g = t.group_by("r").aggregate([("v", "variance", pc.VarianceOptions(ddof=0))])
    return pc.sum(g["v_variance"]).as_py()


def pa_csr_times_vector():
    t = pa.table({"r": row_of_a, "p": pc.multiply(vals_a, pc.take(v_a, cols_a))})
    return pc.sum(t.group_by("r").aggregate([("p", "sum")])["p_sum"]).as_py()


def shape_columns(shapes):
    """The shapes as columns: which kind, then the sizes (0.0 where a kind has no second)."""
    kinds, first, second = [], [], []
    for s in shapes:
        t = type(s)
        if t is Circle:
            kinds.append(0)
            first.append(s.r)
            second.append(0.0)
        elif t is Rect:
            kinds.append(1)
            first.append(s.w)
            second.append(s.h)
        else:
            kinds.append(2)
            first.append(s.b)
            second.append(s.h)
    return kinds, first, second


def np_total_area_converted(shapes):
    kinds, first, second = shape_columns(shapes)
    k = np.array(kinds, dtype=np.int8)
    a = np.array(first, dtype=np.float64)
    b = np.array(second, dtype=np.float64)
    areas = np.where(k == 0, 3.14159 * a * a, np.where(k == 1, a * b, 0.5 * a * b))
    return float(areas.sum())


def pa_total_area_converted(shapes):
    kinds, first, second = shape_columns(shapes)
    k = pa.array(kinds, type=pa.int8())
    a = pa.array(first, type=pa.float64())
    b = pa.array(second, type=pa.float64())
    circle = pc.multiply(pc.multiply(a, 3.14159), a)
    rect = pc.multiply(a, b)
    triangle = pc.multiply(pc.multiply(a, 0.5), b)
    areas = pc.if_else(pc.equal(k, 0), circle, pc.if_else(pc.equal(k, 1), rect, triangle))
    return pc.sum(areas).as_py()


def pa_total_area():
    circle = pc.multiply(pc.multiply(size_a_a, 3.14159), size_a_a)
    rect = pc.multiply(size_a_a, size_b_a)
    triangle = pc.multiply(pc.multiply(size_a_a, 0.5), size_b_a)
    areas = pc.if_else(pc.equal(kind_a, 0), circle, pc.if_else(pc.equal(kind_a, 1), rect, triangle))
    return pc.sum(areas).as_py()


def pa_count_until(bound, a):
    c = pc.cumulative_sum(a)
    return pc.index(pc.greater(c, bound), True).as_py() + 1


# The harness


def bench(elements, act):
    """Nanoseconds per run, and the result."""
    reps = max(4, 20_000_000 // elements)
    value = act()
    w0 = time.perf_counter()
    while time.perf_counter() - w0 < 2.0:
        act()
    # reps times, doubled until that takes at least a second
    while True:
        t0 = time.perf_counter_ns()
        for _ in range(reps):
            act()
        t = time.perf_counter_ns() - t0
        if t >= 1_000_000_000:
            return t // reps, value
        reps *= 2


# key: (elements, NumPy, Arrow)
benchmarks = {
    "filter-map-sum-10M": (n, lambda: np_filter_map_sum(x), lambda: pa_filter_map_sum(x_a)),
    "filter-map-sum-1000": (1000, lambda: np_filter_map_sum(small), lambda: pa_filter_map_sum(small_a)),
    "dot": (n, lambda: np_dot(x, y), lambda: pa_dot(x_a, y_a)),
    "min-max-sum": (n, lambda: np_min_max_sum(x), lambda: pa_min_max_sum(x_a)),
    "row-variance": (m, np_row_variances, pa_row_variances),
    "csr": (m, np_csr_times_vector, pa_csr_times_vector),
    "clipped-ema": (n, lambda: py_clipped_ema(x), None),
    "ema-closed": (n, lambda: np_ema_chunked(x), None),
    "shapes": (n, np_total_area, pa_total_area),
    "shapes-converted": (n, lambda: np_total_area_converted(shape_objects), lambda: pa_total_area_converted(shape_objects)),
    "count-until": (n, lambda: np_count_until(50000.0, x), lambda: pa_count_until(50000.0, x_a)),
}


def main():
    as_json = "--json" in sys.argv[1:]
    out = {
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pyarrow": pa.__version__},
        "results": {},
    }
    if not as_json:
        print(f"numpy {np.__version__}, pyarrow {pa.__version__}")
    for key, (elements, f_np, f_pa) in benchmarks.items():
        row = {}
        for lib, f in (("numpy", f_np), ("arrow", f_pa)):
            if f is None:
                continue
            ns, value = bench(elements, f)
            row[lib] = {"ns": ns, "value": value}
            if not as_json:
                print(f"{key:22} {lib:6} {ns:>14,} ns  {value}", flush=True)
        out["results"][key] = row
    if as_json:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
