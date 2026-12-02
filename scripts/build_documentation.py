"""Atomic, checked writes for release documentation helpers."""
import os
from pathlib import Path
import re
import stat
import tempfile


def validate_report(data, path, minimum_lines=20):
    text = data.decode("utf-8")
    lines = text.splitlines()
    if len(data) < 512 or len(lines) < minimum_lines:
        raise ValueError(f"Truncated build report: {path} ({len(data)} bytes, {len(lines)} lines)")
    if not text.startswith("# ") or not text.endswith("\n"):
        raise ValueError(f"Invalid build report structure: {path}")
    if sum(line.startswith("## ") for line in lines) < 2:
        raise ValueError(f"Missing build report sections: {path}")


def atomic_write_text(path, text, *, expected_original):
    """Reject incomplete output and stale input before replacing the destination.

    expected_original is the bytes read before rendering, or None for a new file.
    This protects against interrupted writes, not an unrelated writer after replace.
    """
    path = Path(path)
    data = text.encode("utf-8")
    if not data.strip() or not data.endswith(b"\n"):
        raise ValueError(f"Empty or incomplete documentation: {path}")
    if re.fullmatch(r"BUILD\d+_.+\.md", path.name):
        validate_report(data, path)

    def check_original():
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            if expected_original is not None:
                raise ValueError(f"Documentation disappeared: {path}")
            return 0o644
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"Documentation is not a regular file: {path}")
        if expected_original is None or path.read_bytes() != expected_original:
            raise ValueError(f"Documentation changed since it was read: {path}")
        return stat.S_IMODE(metadata.st_mode)

    mode = check_original()
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            os.fchmod(handle.fileno(), mode)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        check_original()
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
