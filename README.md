# Unison numerics benchmarks

Functions over arrays of numbers written three ways, with Unison's `Loop`, with
[NumPy](https://numpy.org) and with [Apache Arrow](https://arrow.apache.org/docs/python/compute.html)
(`pyarrow.compute`), on the same data.

## Results

Each cell is a run's time as a multiple of the fastest of the three (1x, in bold), and
links to the code that ran; the last column is the fastest time. So 1x is the fastest time, and 2x means that column took twice as long as the fastest time for that row.

<!-- machine:start -->
Apple M6, Darwin 27.2.0; a build of `unison` with `Loop` ([6e1b83f8a](https://github.com/pchiusano/unison/commit/6e1b83f8a34d9c52f828c73964a84022c35642de)) with `UNISON_JIT=on`; Python 3.15.2, NumPy 2.5.5, pyarrow 26.0.1. One thread everywhere.
<!-- machine:end -->

<!-- table:start -->
| Benchmark | Unison `Loop` | NumPy | Arrow | Fastest time |
| --- | ---: | ---: | ---: | ---: |
| filter, map, sum (10M) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L43)** | [3.4x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L66) | [3.1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L126) | 2.19 ms |
| filter, map, sum (1,000) | [1.0x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L43) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L66)** | [33.4x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L126) | 1.50 µs |
| dot product (10M) | [1.3x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L49) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L72)** | [3.3x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L132) | 1.04 ms |
| min, max and sum (10M) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L57)** | [1.9x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L76) | [4.1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L136) | 1.40 ms |
| variance of each of 1M ragged rows, summed | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L83)** | [4.2x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L80) | [17.5x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L141) | 15.4 ms |
| sparse matrix (CSR) times a vector, summed | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L90)** | [2.8x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L87) | [8.0x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L147) | 13.1 ms |
| moving average with a clipped step, nonlinear (`foldLeft`, 10M) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L99)** | [16.8x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L91) <sup>1</sup> | none | 26.2 ms |
| exponential moving average, linear (`fold` of affine maps, 10M) | [4.6x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L108) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L103) <sup>2</sup>** | none | 683 µs |
| total area of 10M shapes, a sum type (`readBoxed`) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L126)** | [5.8x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L114) <sup>3</sup> | [9.6x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L152) <sup>3</sup> | 2.57 ms |
| elements until the running sum passes 50,000 (10M) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L130)** | [102x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L119) | [272x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L160) | 55.5 µs |

<sup>1</sup> a Python loop: NumPy has no vectorized form of this recurrence  
<sup>2</sup> chunks of 65,536 elements, each a dot product with fixed weights: the closed form of a linear recurrence  
<sup>3</sup> given the shapes as columns (a kind and two sizes); Unison is given an array of `Shape` values
<!-- table:end -->

Every input is 64-bit floats in memory, `x_i = (i * 7919 mod 1000003) / 1000003`: arrays of
10 million, or a million rows of 1 to 20 elements (10.5 million in all). Each benchmark runs
untimed for 2 s (so that the JIT has compiled it), then at least 4 times and for
at least 1 s. The three sides compute the same results (a sum in another order
differs in its last digits), which `scripts/regenerate.py` checks. Everything runs on one thread: `python/benchmarks.py` sets NumPy's BLAS and Arrow's thread pool
to one, as Unison's loops are.

## Notes on performance

- **filter, map, sum**: NumPy and Arrow make intermediate arrays for each step (the mask, the kept
  elements, each arithmetic result), resulting in more memory traffic, often the bottleneck for simple arithmetic loops. The `Loop` type doesn't materialize any intermediate arrays and reads the input once.
- **On 1,000 elements** the loop's cost of a run (finding the compiled program for the
  pipeline's shape, binding its values) is about NumPy's for its four calls; Arrow's calls
  cost more.
- **The dot product**: NumPy is a bit faster here since it uses BLAS (`np.dot`), one pass at the memory's speed. Arrow
  multiplies into a new array, then sums it. For later work, Unison's optimizer might recognize common shapes like this and run with BLAS where available.
- **Min, max and sum**: NumPy reads the array three times (`min`, `max`, `sum`); the `Loop` version is
  one `reduce` of a triple, fused and fully unboxed.
- **Ragged rows**: each row's mean, subtracted from its elements, the squares summed. NumPy
  does it with `bincount` over the rows' numbers (a pass for the sums, an array of the means
  for each element, another for the deviations, another `bincount`), Arrow with a group-by.
  The `Loop` is two loops over each row, nested in the loop over the rows, with nothing in
  between.
- **Sparse matrix times a vector**: NumPy gathers `v[cols]`, multiplies into a new array and
  sums by row (`bincount`); Arrow takes, multiplies and groups. The `Loop` reads each nonzero
  and its column's element where it adds them up.
- **A nonlinear moving average**: `s = s + 0.01 clamp(x - s, -0.1, 0.1)`, a moving average
  whose step is clipped so that an outlier can only move it so far. It isn't linear, so it has
  no closed form and no vectorized form in NumPy or Arrow: NumPy's side is a Python loop. The
  `Loop` is a `foldLeft`, which compiles the step and runs at the speed of its chain of
  dependent operations, one element after another.
- **A linear moving average**: `s = 0.99 s + 0.01 x`. Linear, so the steps' maps
  `s -> 0.99 s + 0.01 x` compose associatively: the `Loop` is a `fold` of affine maps, which
  combines each block of 8 with SIMD instead of strictly left to right. NumPy has a closed form
  of a linear recurrence: over a chunk of `k` elements, the average becomes `0.99^k s` plus a
  dot product of the chunk with fixed weights, so it is one `np.dot` per 65,536 elements (BLAS),
  and wins this one. It works only for a linear recurrence, which is why the row above is
  nonlinear.
- **A sum type**: ten million shapes, each a circle, a rectangle or a triangle
  (`type Shape = Circle Float | Rect Float Float | Triangle Float Float`), and their total area,
  with a `match` on the shape. The `Loop` reads an `ImmutableArray Shape` with `readBoxed`: the
  first run that reads the array lays it out as columns of numbers (which constructor, then its
  fields), about 85 ns an element, and keeps them with the array, so the runs after it read
  the columns and the `match` is a branch on the constructor. NumPy and Arrow are given the
  columns to begin with (a kind and two sizes), the layout a careful user would choose, and
  compute every kind's area for every element, then select (`np.where`, `pc.if_else`).
- **A loop that stops**: NumPy and Arrow compute the whole running sum and then search it;
  the loop stops at the element where the sum passes (1% of the way in). A manual loop over chunks in Python can stop early and is within 1.4x of `Loop`.

## Running them

- **Unison:** [unison/benchmarks.md](unison/benchmarks.md) is a transcript. It needs a build
  of `unison` from the `numerics` branch of
  [pchiusano/unison](https://github.com/pchiusano/unison/tree/numerics), optimized:
  `stack build unison-cli-main:exe:unison`.
- **NumPy and Arrow:** [python/benchmarks.py](python/benchmarks.py) needs NumPy and pyarrow:
  `python3 -m venv .venv && .venv/bin/pip install -r python/requirements.txt`.

Then, to run both and regenerate the table above (and
[results/results.json](results/results.json)):

```
scripts/regenerate.py --unison path/to/unison --unison-source path/to/unison/checkout --python .venv/bin/python
```

`--only unison` or `--only python` reruns one side, and `--render` only rewrites the README
from the results. Run on a quiet machine: nothing else building or running.

## License

[MIT](LICENSE)
