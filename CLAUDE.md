# solidsweep: notes for Claude Code

What the library does: [README.md](README.md). The method and the code: [docs/how_it_works.md](docs/how_it_works.md).

## Python

- Always the repo's venv: `.venv/Scripts/python.exe` (`.venv/bin/python` on Linux and macOS). A bare `python` can be another interpreter; on the Windows dev machine it hangs.
- Every new process spends about 7 s on `import build123d`. Put several checks into one script instead of many `python -c` calls. Scratch scripts don't go into the repo.

## Tests: the fast loop

`pytest` runs the 369 quick tests. `pytest --slow` runs all 762, with 20 times as many test points (see `tests/conftest.py`). A test that takes long, or repeats what a quick test shows on one more body, gets `@pytest.mark.slow`.

1. **While changing code:** only the tests for what changed, in one process, stopping at the first failure:
   ```
   .venv/Scripts/python.exe -m pytest tests/test_curved.py -k folds -x -q
   ```
   `--lf` runs only what failed last time, `--ff` runs it first and then the rest. No `-n` for a few tests: starting 8 processes that each import build123d takes about 20 s.
2. **Before handing back:** the whole quick suite, in parallel (pytest-xdist):
   ```
   .venv/Scripts/python.exe -m pytest -n auto -q
   ```
   About 1.5 minutes instead of 7 in one process (8 cores, Dec 2026). `-n auto` starts one process per physical core. More (`-n logical`, 16) is slower: each test then takes about twice as long.
3. **`--slow`** only when it's asked for or a change needs it: `-n auto --slow`, in the background. In 8 processes it took about 25 minutes.

Where to start (most tests go through `swept_volume()`, so a change can break any file):

| Changed | Start with |
| --- | --- |
| `motion/` | `test_motion.py` |
| `oracle/` | `test_oracle.py` |
| `geom/` sampling, tracer, split, fit, prepare | `test_geometry.py` |
| `geom/snap.py`, `engine/route.py` | `test_snapping.py` |
| `engine/straight.py`, `walls.py`, `assemble.py`, `boolean*.py` | `test_straight.py`, `test_cells.py` |
| `engine/trimmer.py` (the cell method), `geom/repair.py` | `test_cells.py` |
| `engine/curved.py`, `envelope.py`, `covers.py`, `facing.py`, `pieces.py`, `geom/weld.py`, `arrange.py` | `test_curved.py` (curved paths also use the straight engine) |
| `tests/fixtures.py` | `test_fixtures.py` |

## Long runs

- Anything that can take more than a minute runs in the background. Watch its output while it runs (Monitor), and say what is running and about how long it takes: don't wait silently.
- Don't pipe a long run through `| tail` or `| grep`: then nothing shows until it ends. Use `-x` or `--maxfail=3` to stop early, `python -u` for unbuffered output, `--durations=15` to see the slow tests.
- Don't run two test suites or scans at the same time.
- The engine has wall-clock limits: 60 s for each Boolean (`engine/boolean.py`), 120 s for all tries of the cell method (`engine/trimmer.py`). Under load, or on a laptop on battery, a hard move can run into them and fail where it works alone. A test that fails only in a parallel run: run it alone before looking for a bug. Compare timings only between runs under the same conditions.

## Checking a result

- `swept_volume(solid, motion, debug="debug")` saves the intermediate shapes in `debug/` (gitignored), to open with `import_brep()`. `result.report` lists the stages, their timings and warnings.
- Rules that stay: every result passes `BRepCheck_Analyzer` and `BRepAlgoAPI_Check` (self-intersection). A sewn shell that crosses itself goes to the cell method. A mesh may only decide points that are farther from it than its deflection plus a margin; closer points get the exact test.
