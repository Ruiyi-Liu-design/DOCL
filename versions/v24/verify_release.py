"""Verify this release's SHA-256 manifest without external dependencies."""
from pathlib import Path
import hashlib


def main():
    root = Path(__file__).resolve().parent
    failures = []
    count = 0
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = root / relative
        if not path.is_file():
            failures.append(f"Missing: {relative}")
            continue
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            failures.append(f"Hash mismatch: {relative}")
        count += 1
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"PASS: {count} release files match SHA256SUMS.txt")


if __name__ == "__main__":
    main()
