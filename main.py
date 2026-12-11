#!/usr/bin/env python
"""Command line entry point.

  python main.py                                  use config.yaml as is
  python main.py --test-size 0.3                  30% of the rows for testing
  python main.py --tune                           also hunt for better model settings
  python main.py --data my.csv --target failed --config none
                                                  brand new dataset, no config, columns auto-detected
  python main.py --set models.random_forest.params.n_estimators=500
                                                  tweak any single setting for this run only
"""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")  # no window, charts go straight to files

from predmaint.config import ConfigError, load_config, parse_override_strings  # noqa: E402
from predmaint.data import DataError  # noqa: E402
from predmaint.pipeline import run  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Train and compare predictive-maintenance models.")
    p.add_argument("--config", default="config.yaml", help="path to the YAML config, or 'none' to use defaults only")
    p.add_argument("--data", help="path to your CSV file (overrides data.path)")
    p.add_argument("--target", help="name of the column to predict (overrides data.target)")
    p.add_argument("--positive-label", help="value of the target that means 'failure' (default 1)")
    p.add_argument("--output", help="folder for charts and reports (overrides output.dir)")
    p.add_argument("--test-size", type=float, help="share of rows used for testing, e.g. 0.2")
    p.add_argument("--tune", action="store_true", help="turn hyper-parameter tuning on")
    p.add_argument("--no-pdf", action="store_true", help="skip the PDF report")
    p.add_argument("--debug", action="store_true", help="show the full technical error if something fails")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any setting, e.g. --set split.random_seed=7 (can be repeated)")
    return p.parse_args()


def _number_or_text(raw):
    # '1' -> 1, '1.5' -> 1.5, anything else stays a string. we skip yaml here on purpose,
    # otherwise 'yes' turns into True
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


def main():
    args = parse_args()
    try:
        overrides = parse_override_strings(args.set)
        shortcuts = {
            "data.path": args.data,
            "data.target": args.target,
            "output.dir": args.output,
            "split.test_size": args.test_size,
        }
        if args.positive_label is not None:
            overrides["data.positive_label"] = _number_or_text(args.positive_label)
        for key, value in shortcuts.items():
            if value is not None:
                overrides[key] = value
        if args.tune:
            overrides["tuning.enabled"] = True
        if args.no_pdf:
            overrides["output.generate_pdf"] = False

        cfg = load_config(args.config, overrides)
        run(cfg)
    except (ConfigError, DataError, ValueError, TypeError) as err:
        # errors we expect (bad config, bad data): print the message, skip the traceback
        if args.debug:
            raise
        print(f"\n[ERROR] {err}\n(Add --debug to see the technical details.)", file=sys.stderr)
        sys.exit(1)
    except Exception as err:  # everything else
        if args.debug:
            raise
        print(f"\n[ERROR] Unexpected problem: {type(err).__name__}: {err}\n"
              "(Add --debug to see the technical details.)", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
