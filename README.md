# Unison numerics benchmarks

Functions over arrays of numbers written three ways, with Unison's `Loop`, with
[NumPy](https://numpy.org) and with [Apache Arrow](https://arrow.apache.org/docs/python/compute.html)
(using `pyarrow.compute`), on the same data.

## Results

Each cell is a run's time as a multiple of the fastest of the three (1x, in bold), and
links to the code that ran; the last column is the fastest time. So 1x is the fastest time, and 2x means that column took twice as long as the fastest time for that row.

<!-- machine:start -->
Apple M6, Darwin 27.2.0; a build of `unison` with `Loop` ([6d5c7623f](https://github.com/pchiusano/unison/commit/6d5c7623f72f14eb4ea3a03ade20a682e35fae5a)) with `UNISON_JIT=on`; Python 3.15.2, NumPy 2.5.5, pyarrow 26.0.1. One thread everywhere.
<!-- machine:end -->

<!-- table:start -->
| Benchmark | Unison `Loop` | NumPy | Arrow | Fastest time |
| --- | ---: | ---: | ---: | ---: |
| filter, map, sum (10M) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L59)** | [3.4x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L94) | [3.1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L158) | 2.20 ms |
| filter, map, sum (1,000) | [1.2x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L59) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L94)** | [33.6x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L158) | 1.53 µs |
| dot product (10M) | [1.3x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L65) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L100)** | [3.3x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L164) | 1.05 ms |
| min, max and sum (10M) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L73)** | [2.0x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L104) | [4.1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L168) | 1.41 ms |
| variance of each of 1M ragged rows, summed | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L99)** | [1.5x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L113) | [23.2x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L173) | 11.9 ms |
| sparse matrix (CSR) times a vector, summed | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L106)** | [1.1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L119) | [8.6x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L179) | 12.3 ms |
| moving average with a clipped step, nonlinear (`foldLeft`, 10M) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L115)** | [16.6x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L123)[^note1] | none | 26.0 ms |
| exponential moving average, linear, as a `fold` of affine maps (10M) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L124)** | none | none | 1.82 ms |
| the same by its closed form: a dot product with fixed weights per chunk (10M) | [1.8x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L135) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L135)[^note2]** | none | 691 µs |
| total area of 10M shapes, a sum type (`readBoxed`) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L162)** | [5.1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L146)[^note3] | [8.5x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L225)[^note3] | 2.93 ms |
| The same, but include the original conversion to columnar form | [1.0x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L167)[^note4] | [1.3x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L204)[^note5] | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L213)[^note5]** | 439 ms |
| elements until the running sum passes 50,000 (10M) | **[1x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L175)** | [78.4x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L151) | [220x](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L233) | 69.9 µs |

[^note1]: a Python loop: NumPy has no vectorized form of this recurrence
[^note2]: the closed form of a linear recurrence, in chunks of 65,536 elements
[^note3]: given the shapes as columns (a kind and two sizes); Unison is given an array of `Shape` values
[^note4]: each run reads a new copy of the array of `Shape` values, which it lays out as columns again
[^note5]: each run starts from a list of Python objects (a class for each kind) and builds the columns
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
- **Ragged rows**: each row's variance, summed. NumPy has to make a few passes and
  materialize intermediate arrays. The Arrow version uses a `group_by` + `aggregate`, which has to
  hash every element's row number and materialize an intermediate hash table.[^segments] The `Loop` version is
  one nested loop: for each row, a loop over its elements for the mean, then a second over the
  same elements (still in cache) for the squares. It reads the data from memory once and
  materializes nothing.
- **Sparse matrix times a vector**: NumPy and Arrow make a few passes and materialize
  intermediate arrays (the vector's element for each nonzero, then the products), then sum by
  row, NumPy with a pass that adds each product into its row, Arrow with a group-by. The `Loop`
  version is one nested loop: for each row, each nonzero times the vector's element at its
  column, added up as it goes.
- **A nonlinear moving average**: `s = s + 0.01 * clamp(x - s, -0.1, 0.1)`, a moving average
  whose step is clipped so that an outlier can only move it so far. It isn't linear, so it has
  no closed form and no vectorized form in NumPy or Arrow: NumPy's side is a Python loop. The
  `Loop` is a `foldLeft`, which compiles the step and runs at the speed of its chain of
  dependent operations, one element after another.
- **A linear moving average**: `s = 0.99 s + 0.01 x`, two ways.
  - **As a `fold` of affine maps.** The steps' maps `s -> 0.99 s + 0.01 x` compose
    associatively, so the `Loop` is a `fold`, which combines each block of 8 with SIMD instead
    of strictly left to right. It is general (any associative combination works), but it does
    several operations per element on pairs: each composition is three multiplies and an add,
    and it computes the decay `0.99^k` along with the rest. NumPy has no form of it.
  - **By its closed form.** Over a chunk of `k` elements the average goes from `s` to
    `0.99^k s` plus a dot product of the chunk with fixed weights, so each chunk is a dot product
    (the weights are computed once, outside the timing). Both sides do that: NumPy with `np.dot`
    (BLAS) per chunk of 65,536, the `Loop` with a `zipWith` and a `reduce` per chunk and a
    `foldLeft` over the chunks. It reads one array where the dot product reads two, so NumPy's
    BLAS, which runs at the memory's speed, is ahead by more than in the dot product; the
    `Loop`'s `reduce` runs at about the same speed per element as in its dot product. Only a
    linear recurrence has such a form, which is why the row above it is nonlinear.
- **A sum type**: ten million shapes, each a circle, a rectangle or a triangle
  (`type Shape = Circle Float | Rect Float Float | Triangle Float Float`), and their total area,
  with a `match` on the shape. The `Loop` reads an `ImmutableArray Shape` with `readBoxed`: the
  first run that reads the array lays it out as columns of numbers (which constructor, then its
  fields) and keeps them with the array, so the runs after it read the columns and the `match`
  is a branch on the constructor. NumPy and Arrow are given the columns to begin with (a kind
  and two sizes), the layout a careful user would choose, and compute every kind's area for
  every element, then select (`np.where`, `pc.if_else`). So in this row every side reads
  columns built before the timing.
- **The same, with the conversion to columns**: each run starts from the shapes as a program
  holds them. For Unison that is the array of `Shape` values, copied for each run so that the
  run lays it out again; for NumPy and Arrow, a list of Python objects (a class for each kind)
  that a Python loop turns into the columns. The conversion is nearly all of the time on every
  side, and they come out about even: the `Loop`'s layout is about 44 ns an element, the copy
  included. The difference is that Unison does it itself, once for each array it is given,
  where NumPy and Arrow need the program to keep its data as columns or convert it.
- **A loop that stops**: NumPy and Arrow compute the whole running sum and then search it;
  the loop stops at the element where the sum passes (1% of the way in). A manual loop over chunks in Python can stop early and is within 1.2x of `Loop`.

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

[^segments]: Arrow's C++ engine (Acero) supports aggregating over segments already assumed to be
    contiguous (an aggregate node's `segment_keys`), which would avoid the hash table, but pyarrow
    doesn't expose it: its aggregate node takes only hash `keys`.
