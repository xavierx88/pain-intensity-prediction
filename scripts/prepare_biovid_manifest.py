from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pain_intensity_prediction.data import write_manifest_template


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a BioVid-style manifest template.")
    parser.add_argument("path", help="Output CSV path.")
    args = parser.parse_args()

    path = write_manifest_template(args.path)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
