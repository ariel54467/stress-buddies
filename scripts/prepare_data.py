"""M1 / M5b: raw datasets -> processed parquet files with leak-free splits.

    uv run python scripts/prepare_data.py                 # all datasets
    uv run python scripts/prepare_data.py assistments     # just one

Duolingo    -> data/processed/duolingo/{train,val,test}.parquet   (split by TIME)
ASSISTments -> data/processed/assistments/{strict,expanded}/events.parquet (split by STUDENT)
GoEmotions  -> data/processed/goemotions/{train,dev,test}.parquet (official splits, 5 mood states)
"""

import argparse
import json
import time

from stressbuddies.data import assistments, duolingo, goemotions


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("datasets", nargs="*", help="duolingo, assistments and/or goemotions (default: all)")
    args = p.parse_args()
    for name in args.datasets or ["assistments", "duolingo", "goemotions"]:
        start = time.time()
        if name == "duolingo":
            meta = duolingo.build()
        elif name == "assistments":
            meta = {mode: assistments.build(mode=mode) for mode in ("strict", "expanded")}
        elif name == "goemotions":
            meta = goemotions.build()
        else:
            p.error(f"unknown dataset {name!r}")
        print(f"== {name} ({time.time() - start:.0f}s)\n{json.dumps(meta, indent=2)}")


if __name__ == "__main__":
    main()
