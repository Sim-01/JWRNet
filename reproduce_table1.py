"""Reproduce Table 1 and Fig. 2 on the disjoint 32/16/16 trace split."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments/revision"))
from controlled_holdout import main

if __name__ == "__main__":
    main()
