"""The client's wheel ships a copy of the repository's LICENSE; keep the two equal."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_sdk_license_is_the_repository_license():
    assert (ROOT / "sdk" / "python" / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()
