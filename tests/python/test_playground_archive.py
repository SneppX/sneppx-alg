from pathlib import Path
from pathlib import PurePosixPath
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "docs" / "assets" / "sneppx_py.zip"


def test_playground_archive_is_intact_and_includes_software_license_choices() -> None:
    with ZipFile(ARCHIVE) as package:
        names = package.namelist()
        assert package.testzip() is None
        assert len(names) == len(set(names))
        assert "LICENSE" in names
        assert "COPYING" in names
        assert "LICENSE-APACHE" in names
        assert package.read("LICENSE").startswith(b"MIT License")
        assert package.read("COPYING").startswith(b"MIT License")
        assert package.read("LICENSE-APACHE").startswith(b"Apache License")
        assert any(name.startswith("SneppX_ALG/") for name in names)

        for name in names:
            member = PurePosixPath(name)
            assert not member.is_absolute()
            assert ".." not in member.parts
