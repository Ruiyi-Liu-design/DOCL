"""Compile the bundled IJAR manuscript with Tectonic."""

import argparse
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tectonic", default="tectonic")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    compiler = shutil.which(args.tectonic)
    if compiler is None:
        parser.error("Install Tectonic or pass the executable path with --tectonic.")

    paper_dir = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(Path(compiler).resolve()), "--outdir", str(output), "main.tex"],
        cwd=paper_dir,
        check=True,
    )


if __name__ == "__main__":
    main()
