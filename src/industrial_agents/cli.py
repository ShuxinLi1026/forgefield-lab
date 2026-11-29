"""Command-line entry point for the daily time-series report."""

import argparse
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from .timeseries import daily_means, load_csv, summarize, write_daily_plot


def generate_report(
    csv: Path, time_column: str, columns: Sequence[str] | None, output_dir: Path | None
) -> Path:
    frame = load_csv(csv, time_column)
    means = daily_means(frame, columns)
    summary = {"source_file": csv.name, **summarize(frame)}
    names = ("summary.json", "daily_means.csv", "daily_means.html")
    if output_dir is not None:
        for name in names:
            if (output_dir / name).exists():
                raise FileExistsError(f"{output_dir / name} already exists. Choose a new --output-dir.")

    with TemporaryDirectory() as temporary:
        staged = Path(temporary)
        (staged / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        means.to_csv(staged / "daily_means.csv")
        write_daily_plot(means, staged / "daily_means.html")

        automatic = output_dir is None
        if output_dir is None:
            parent = Path("outputs")
            parent.mkdir(exist_ok=True)
            output_dir = Path(mkdtemp(prefix="run-", dir=parent))
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

        # Create each destination exclusively so simultaneous runs cannot replace each other's files.
        published: list[Path] = []
        try:
            for name in names:
                destination = output_dir / name
                with (staged / name).open("rb") as source, destination.open("xb") as target:
                    published.append(destination)
                    shutil.copyfileobj(source, target)
        except BaseException:
            for destination in published:
                destination.unlink(missing_ok=True)
            if automatic:
                output_dir.rmdir()
            raise
    return output_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize a time-series CSV and plot daily means.")
    parser.add_argument("csv", type=Path, help="Input CSV file")
    parser.add_argument("--time-column", default="timestamp", help="Time column (default: timestamp)")
    parser.add_argument("--columns", nargs="+", help="Measurements to average (default: all numeric columns)")
    parser.add_argument("--output-dir", type=Path, help="Report directory (default: a new run under outputs/)")
    args = parser.parse_args(argv)
    try:
        output_dir = generate_report(args.csv, args.time_column, args.columns, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Reports saved in {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
