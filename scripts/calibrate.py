"""Grid-search the detection thresholds on the calibration split (#15).

Usage (from the repository root):

    python scripts/calibrate.py
    python scripts/calibrate.py --grid configs/calibration_grid.yaml --fp-cap 0.5

Reads the recordings, labels.csv and splits.csv in recordings/ (calibration
sessions only; the test split is never read) and writes, to reports/calibration/
(git-ignored): calibration.md, trials.csv and selected.yaml. Then run the final
test once:

    smoking-counter evaluate --split test --local reports/calibration/selected.yaml

See docs/METHODOLOGY.md section 8.
"""

from smoking_counter.calibration import main

if __name__ == "__main__":
    raise SystemExit(main())
