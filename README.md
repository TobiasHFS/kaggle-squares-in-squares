# Kaggle Squares in Squares

How small can a square be and still fit a given number of unit squares? These Kaggle experiments generate layouts, check the geometry and keep the best valid packing for each size.

I tried this competition in my spare time. Codex and Google Antigravity helped write and revise much of the code.

Implemented: collision checks, high-precision boundary checks, grid and tilted-block constructions, strip generators, persistence and CSV import/export. The experimental contact solver in `optimization/` refines candidate layouts. The submission client is still planned. Some generators use grid fallbacks, including parts of the historically named `literature_optima` module.

Use Python 3.12 or newer:

```sh
python -m pip install -r requirements.txt
python -m pytest tests/unit
```

The broader test suite is under `tests/`. MIT licensed.

Set `RUN_TIMING_BENCHMARKS=1` to enforce the machine-speed threshold in the broader suite.
