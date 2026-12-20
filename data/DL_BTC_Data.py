"""Download the initial BTC OHLCV dataset into this module's directory."""

from pathlib import Path
import shutil
import tempfile

import kagglehub


def main():
    destination = Path(__file__).resolve().parent / "btcusd_1-min_data.csv"
    if destination.exists():
        print(f"Dataset already exists: {destination}")
        print("Existing dataset retained. Use the framework to update it.")
        return

    cache = Path(kagglehub.dataset_download("mczielinski/bitcoin-historical-data"))
    matches = list(cache.rglob(destination.name))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {destination.name} in {cache}; found {len(matches)}")

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        shutil.copyfile(matches[0], temporary)
        if destination.exists():
            print(f"Dataset already exists: {destination}")
            return
        temporary.replace(destination)
        print(f"Dataset ready: {destination}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
