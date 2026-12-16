#!/usr/bin/env python3
"""Runs the benchmarks and regenerates the README's table.

    scripts/regenerate.py                      # run both sides, then write the README
    scripts/regenerate.py --only python        # rerun one side, keep the other's results
    scripts/regenerate.py --render             # rewrite the README from results/results.json

Options:
    --unison PATH         the unison executable (default: $UNISON, or `unison` on the PATH)
    --unison-source DIR   a checkout of the unison it was built from, to record its commit
    --python PATH         a Python with numpy and pyarrow (default: the one running this)

Results go to results/results.json; the README's table lies between the markers
<!-- table:start --> and <!-- table:end -->, and the machine's description between
<!-- machine:start --> and <!-- machine:end -->.
"""

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/pchiusano/unison-numerics-benchmarks/blob/main"
UNISON_FILE = "unison/benchmarks.md"
PYTHON_FILE = "python/benchmarks.py"
RESULTS = ROOT / "results" / "results.json"
README = ROOT / "README.md"

# key, the benchmark's description, and the definition of it on each side (None: there's none)
ROWS = [
    ("filter-map-sum-10M", "filter, map, sum (10M)", "filterMapSum", "np_filter_map_sum", "pa_filter_map_sum"),
    ("filter-map-sum-1000", "filter, map, sum (1,000)", "filterMapSum", "np_filter_map_sum", "pa_filter_map_sum"),
    ("dot", "dot product (10M)", "dot", "np_dot", "pa_dot"),
    ("min-max-sum", "min, max and sum (10M)", "minMaxSum", "np_min_max_sum", "pa_min_max_sum"),
    ("row-variance", "variance of each of 1M ragged rows, summed", "rowVariances", "np_row_variances", "pa_row_variances"),
    ("csr", "sparse matrix (CSR) times a vector, summed", "csrTimesVector", "np_csr_times_vector", "pa_csr_times_vector"),
    ("clipped-ema", "moving average with a clipped step, nonlinear (`foldLeft`, 10M)", "clippedEma", "py_clipped_ema", None),
    ("ema-fold", "exponential moving average, linear, as a `fold` of affine maps (10M)", "emaFold", None, None),
    ("ema-closed", "the same by its closed form: a dot product with fixed weights per chunk (10M)", "emaChunked", "np_ema_chunked", None),
    ("shapes", "total area of 10M shapes, a sum type (`readBoxed`)", "totalArea", "np_total_area", "pa_total_area"),
    ("shapes-converted", "The same, but include the original conversion to columnar form", "freshCopy", "np_total_area_converted", "pa_total_area_converted"),
    ("count-until", "elements until the running sum passes 50,000 (10M)", "countUntil", "np_count_until", "pa_count_until"),
]
# cells with a note after them
NOTES = {
    ("clipped-ema", "numpy"): "a Python loop: NumPy has no vectorized form of this recurrence",
    ("ema-closed", "numpy"): "the closed form of a linear recurrence, in chunks of 65,536 elements",
    ("shapes", "numpy"): "given the shapes as columns (a kind and two sizes); Unison is given an array of `Shape` values",
    ("shapes", "arrow"): "given the shapes as columns (a kind and two sizes); Unison is given an array of `Shape` values",
    ("shapes-converted", "unison"): "each run reads a new copy of the array of `Shape` values, which it lays out as columns again",
    ("shapes-converted", "numpy"): "each run starts from a list of Python objects (a class for each kind) and builds the columns",
    ("shapes-converted", "arrow"): "each run starts from a list of Python objects (a class for each kind) and builds the columns",
}
COLUMNS = [("unison", "Unison `Loop`"), ("numpy", "NumPy"), ("arrow", "Arrow")]


def run_unison(exe):
    env = dict(os.environ, UNISON_JIT="on")
    subprocess.run([exe, "transcript", UNISON_FILE], cwd=ROOT, env=env, check=True, timeout=3600)
    output = (ROOT / UNISON_FILE).with_suffix(".output.md").read_text()
    results = {}
    for key, ns, value in re.findall(r'"([A-Za-z0-9-]+)\|(\d+)\|([^"]*)"', output):
        results[key] = {"ns": int(ns), "value": value}
    if len(results) != len(ROWS):
        sys.exit(f"expected {len(ROWS)} results in {UNISON_FILE}'s output, found {len(results)}")
    return results


def run_python(python):
    out = subprocess.run([python, PYTHON_FILE, "--json"], cwd=ROOT, check=True, capture_output=True, text=True, timeout=3600)
    return json.loads(out.stdout)


def machine():
    cpu = platform.processor()
    try:
        if sys.platform == "darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        elif Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"cpu": cpu, "os": f"{platform.system()} {platform.release()}"}


def numbers(value):
    """The numbers in a result, as Unison or Python wrote it."""
    if isinstance(value, (list, tuple)):
        return [float(e) for e in value]
    return [float(e) for e in re.findall(r"-?[0-9.]+(?:e-?[0-9]+)?", str(value))]


def agree(a, b):
    a, b = numbers(a), numbers(b)
    return len(a) == len(b) and all(math.isclose(p, q, rel_tol=1e-8) for p, q in zip(a, b))


def show_time(ns):
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if ns >= scale:
            v = ns / scale
            return f"{v:.{max(0, 2 - int(math.floor(math.log10(v))))}f} {unit}"
    return f"{ns} ns"


def show_ratio(r):
    if r == 1:
        return "1x"
    return f"{r:.1f}x" if r < 100 else f"{r:.0f}x"


def line_of(path, pattern):
    for i, line in enumerate((ROOT / path).read_text().splitlines(), 1):
        if re.match(pattern, line):
            return i
    sys.exit(f"no definition matching {pattern!r} in {path}")


def link(path, name):
    if path == UNISON_FILE:
        return f"{REPO_URL}/{path}?plain=1#L{line_of(path, rf'{re.escape(name)} :')}"
    return f"{REPO_URL}/{path}#L{line_of(path, rf'def {re.escape(name)}\(')}"


def table(results):
    lines = [
        "| Benchmark | " + " | ".join(title for _, title in COLUMNS) + " | Fastest time |",
        "| --- |" + " ---: |" * (len(COLUMNS) + 1),
    ]
    notes = []
    for key, label, *names in ROWS:
        times = {lib: results[lib][key]["ns"] for lib, _ in COLUMNS if key in results[lib]}
        fastest = min(times.values())
        cells = []
        for (lib, _), name in zip(COLUMNS, names):
            if lib not in times or name is None:
                cells.append("none")
                continue
            path = UNISON_FILE if lib == "unison" else PYTHON_FILE
            cell = f"[{show_ratio(times[lib] / fastest)}]({link(path, name)})"
            if (key, lib) in NOTES:
                if NOTES[(key, lib)] not in notes:
                    notes.append(NOTES[(key, lib)])
                cell += f"[^note{notes.index(NOTES[(key, lib)]) + 1}]"
            if not agree(results[lib][key]["value"], results["unison"][key]["value"]):
                cell += " (a different result!)"
            if times[lib] == fastest:
                cell = f"**{cell}**"
            cells.append(cell)
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {show_time(fastest)} |")
    lines.append("")
    # GitHub Markdown footnotes: shown at the end of the page, each linked from its cells
    lines += [f"[^note{i}]: {note}" for i, note in enumerate(notes, 1)]
    return "\n".join(lines).rstrip()


def machine_text(r):
    m, v = r["machine"], r["versions"]
    unison = "a build of `unison` with `Loop`"
    if v.get("unison_commit"):
        c = v["unison_commit"]
        unison += f" ([{c[:9]}](https://github.com/pchiusano/unison/commit/{c}))"
    return (
        f"{m['cpu']}, {m['os']}; {unison} with `UNISON_JIT=on`; Python {v['python']}, "
        f"NumPy {v['numpy']}, pyarrow {v['pyarrow']}. One thread everywhere."
    )


def replace_between(text, name, body):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    pattern = re.compile(re.escape(start) + ".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        sys.exit(f"README.md has no {start} ... {end}")
    return pattern.sub(lambda _: f"{start}\n{body}\n{end}", text)


def render(r):
    text = README.read_text()
    text = replace_between(text, "table", table(r))
    text = replace_between(text, "machine", machine_text(r))
    README.write_text(text)


def save(r):
    r["machine"] = machine()
    RESULTS.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--unison", default=os.environ.get("UNISON", "unison"))
    p.add_argument("--unison-source", default=os.environ.get("UNISON_SOURCE"))
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--only", choices=["unison", "python"])
    p.add_argument("--render", action="store_true")
    a = p.parse_args()

    r = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"versions": {}}
    if not a.render:
        if a.only in (None, "python"):
            py = run_python(a.python)
            r["versions"].update(py["versions"])
            r["numpy"] = {k: row["numpy"] for k, row in py["results"].items() if "numpy" in row}
            r["arrow"] = {k: row["arrow"] for k, row in py["results"].items() if "arrow" in row}
            save(r)
        if a.only in (None, "unison"):
            r["unison"] = run_unison(a.unison)
            if a.unison_source:
                r["versions"]["unison_commit"] = subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=a.unison_source, capture_output=True, text=True, check=True
                ).stdout.strip()
        save(r)
    render(r)
    print(table(r))


if __name__ == "__main__":
    main()
