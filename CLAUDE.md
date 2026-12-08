# solidsweep: notes for Claude Code

What the library does: [README.md](README.md). The method and the code: [docs/how_it_works.md](docs/how_it_works.md).

## Python

- Always the repo's venv: `.venv/Scripts/python.exe` (`.venv/bin/python` on Linux and macOS). A bare `python` can be another interpreter; on the Windows dev machine it hangs.
- Every new process spends about 7 s on `import build123d`. Put several checks into one script instead of many `python -c` calls. Scratch scripts don't go into the repo.

## Tests: the fast loop

`pytest` runs the 431 quick tests. `pytest --slow` runs all 885, with 20 times as many test points (see `tests/conftest.py`). A test that takes long, or repeats what a quick test shows on one more body, gets `@pytest.mark.slow`.

1. **While changing code:** only the tests for what changed, in one process, stopping at the first failure:
   ```
   .venv/Scripts/python.exe -m pytest tests/test_curved.py -k folds -x -q
   ```
   `--lf` runs only what failed last time, `--ff` runs it first and then the rest. No `-n` for a few tests: starting 8 processes that each import build123d takes about 20 s.
2. **Before handing back:** the whole quick suite, in parallel (pytest-xdist):
   ```
   .venv/Scripts/python.exe -m pytest -n auto -q
   ```
   About 3 minutes (8 cores, Dec 8, 2026); in one process several times as long. `-n auto` starts one process per physical core. More (`-n logical`, 16) is slower: each test then takes about twice as long.
3. **`--slow`** only when it's asked for or a change needs it: `-n auto --slow`, in the background. In 8 processes it took 54 minutes (Dec 8, 2026).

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
| `engine/moves.py`, `axis.py`, `full_turn.py`, `motion/revolve.py` | `test_revolve.py` (partial turns use the straight engine, so run `test_straight.py` too) |
| `tests/fixtures.py` | `test_fixtures.py` |

## Long runs

- Anything that can take more than a minute runs in the background. Watch its output while it runs (Monitor), and say what is running and about how long it takes: don't wait silently.
- Don't pipe a long run through `| tail` or `| grep`: then nothing shows until it ends. Use `-x` or `--maxfail=3` to stop early, `python -u` for unbuffered output, `--durations=15` to see the slow tests.
- Don't run two test suites or scans at the same time.
- The engine has wall-clock limits: 60 s for each Boolean (`engine/boolean.py`), 120 s for all tries of the cell method (`engine/trimmer.py`). With `pytest -n`, `tests/conftest.py` makes them 3 times as long. Compare timings only between runs under the same conditions (other jobs, laptop on battery).
- **Keep the laptop awake during runs, without changing power settings.** Idle timeouts put it into Modern Standby, which freezes runs. `tests/awake.py` asks Windows to stay awake (`SetThreadExecutionState`) for as long as a run lasts: pytest does it in `conftest.py`, a long script calls `awake.start()` at its start. Closing the lid still puts the laptop to sleep. Before calling a run hung or slow, look for Kernel-Power events 506/507 in the System log.
- **A run that prints nothing for 10 minutes is stopped, and its stack dumped.** Calls into OCCT keep the GIL, so only a watchdog outside Python works: a script starts with `faulthandler.dump_traceback_later(600, exit=True)`, and tests have pytest-timeout (600 s, thread method) plus the same faulthandler limit in `conftest.py`. `timeout` in Git Bash doesn't stop a Windows python.exe.

## Checking a result

- `swept_volume(solid, motion, debug="debug")` saves the intermediate shapes in `debug/` (gitignored), to open with `import_brep()`. `result.report` lists the stages, their timings and warnings.
- Rules that stay: every result passes `BRepCheck_Analyzer` and `BRepAlgoAPI_Check` (self-intersection). A sewn shell that crosses itself goes to the cell method. A mesh may only decide points that are farther from it than its deflection plus a margin; closer points get the exact test.
