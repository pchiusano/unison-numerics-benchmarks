# Unison numerics benchmarks

Pipelines over arrays of numbers written three ways, with Unison's `Loop`, with
[NumPy](https://numpy.org) and with [Apache Arrow](https://arrow.apache.org/docs/python/compute.html)
(`pyarrow.compute`), on the same data, each the way its documentation would have it.

A `Loop` is a description of a pipeline (maps, filters, zips, reductions, nested rows, folds,
early exits) that the runtime compiles into one loop with no arrays between its steps. The
benchmarks were picked to show where that does well, with one (the dot product) where NumPy
calls a library written for that one operation, for comparison.

## Results

Each cell is the time of one run and, in parentheses, its ratio to the fastest (1x); each
links to the code that ran.

<!-- machine:start -->
Apple M6, Darwin 27.2.0; a build of `unison` with `Loop` ([e9f911394](https://github.com/pchiusano/unison/commit/e9f911394f4055febb1b4add442ceb99c29048bb)) with `UNISON_JIT=on`; Python 3.15.2, NumPy 2.5.5, pyarrow 26.0.1. One thread everywhere.
<!-- machine:end -->

<!-- table:start -->
| Benchmark | Unison `Loop` | NumPy | Arrow |
| --- | ---: | ---: | ---: |
| filter, map, sum (10M) | **[2.20 ms (1x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L41)** | [7.46 ms (3.4x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L52) | [6.72 ms (3.1x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L92) |
| filter, map, sum (1,000) | **[1.49 µs (1x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L41)** | [1.54 µs (1.0x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L52) | [51.8 µs (34.8x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L92) |
| dot product (10M) | [1.37 ms (1.3x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L46) | **[1.04 ms (1x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L58)** | [3.50 ms (3.4x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L98) |
| min, max and sum (10M) | **[1.40 ms (1x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L52)** | [2.75 ms (2.0x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L62) | [5.81 ms (4.2x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L102) |
| variance of each of 1M ragged rows, summed | **[15.5 ms (1x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L75)** | [64.3 ms (4.1x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L66) | [42.7 ms (2.8x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L107) |
| sparse matrix (CSR) times a vector, summed | **[13.6 ms (1x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L80)** | [36.8 ms (2.7x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L73) | [43.5 ms (3.2x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L113) |
| exponential moving average (`fold`, 10M) | **[11.3 ms (1x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L86)** | [214 ms (18.9x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L77) <sup>1</sup> | none |
| elements until the running sum passes 50,000 (10M) | **[57.5 µs (1x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/unison/benchmarks.md?plain=1#L90)** | [5.61 ms (97.6x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L85) | [15.7 ms (273x)](https://github.com/pchiusano/unison-numerics-benchmarks/blob/main/python/benchmarks.py#L118) |

<sup>1</sup> a Python loop: NumPy has no vectorized form of this recurrence
<!-- table:end -->

Every input is 64-bit floats in memory, `x_i = (i * 7919 mod 1000003) / 1000003`: arrays of
10 million, or a million rows of 1 to 20 elements (10.5 million in all). Each benchmark runs
untimed for 2 s (so that the JIT has compiled it), then until about 20 million elements have
gone by, at least 4 times. The three sides compute the same results (a sum in another order
differs in its last digits), which `scripts/regenerate.py` checks.

## What each shows

- **filter, map, sum**: NumPy and Arrow make an array for each step (the mask, the kept
  elements, each arithmetic result); the loop makes none, and reads the input once.
- **On 1,000 elements** the loop's cost of a run (finding the compiled program for the
  pipeline's shape, binding its values) is about NumPy's for its four calls; Arrow's calls
  cost more.
- **The dot product**: NumPy's is BLAS (`np.dot`), one pass at the memory's speed. Arrow
  multiplies into a new array, then sums it.
- **Min, max and sum**: NumPy reads the array three times (`min`, `max`, `sum`); the loop is
  one `reduce` of a triple.
- **Ragged rows**: each row's mean, subtracted from its elements, the squares summed. NumPy
  does it with `bincount` over the rows' numbers (a pass for the sums, an array of the means
  for each element, another for the deviations, another `bincount`), Arrow with a group-by.
  The loop is two loops over each row, nested in the loop over the rows, with nothing in
  between.
- **Sparse matrix times a vector**: NumPy gathers `v[cols]`, multiplies into a new array and
  sums by row (`bincount`); Arrow takes, multiplies and groups. The loop reads each nonzero
  and its column's element where it adds them up.
- **A `fold` of any function**: `s = 0.99 s + 0.01 x` has no vectorized form in NumPy
  (SciPy's `lfilter` would be one, for this recurrence only) or in Arrow; the loop compiles
  the function and runs it at the speed of its chain of multiplies and adds.
- **A loop that stops**: NumPy and Arrow compute the whole running sum and then search it;
  the loop stops at the element where the sum passes (1% of the way in).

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
