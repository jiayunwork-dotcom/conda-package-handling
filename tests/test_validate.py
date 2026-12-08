from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from conda_package_handling import api
from conda_package_handling.exceptions import InvalidArchiveError
from conda_package_handling.validate import (
    check_payload,
    validate_converted_files_match_streaming,
)

from .test_api import (
    _build_payload_tar_bz2,
    _corrupt,
    _manifest_entry,
    data_dir,
    test_package_name,
    test_package_name_2,
)


def test_validate_streaming():
    assert validate_converted_files_match_streaming(
        Path(data_dir, test_package_name + ".conda"),
        Path(data_dir, test_package_name + ".tar.bz2"),
        strict=False,
    ) == (Path(data_dir, test_package_name + ".conda"), [], [])

    # old converted files don't match uname, gname, mtime
    assert validate_converted_files_match_streaming(
        Path(data_dir, test_package_name + ".conda"),
        Path(data_dir, test_package_name + ".tar.bz2"),
        strict=True,
    ) != (Path(data_dir, test_package_name + ".conda"), [], [])

    src, missing, mismatched = validate_converted_files_match_streaming(
        Path(data_dir, test_package_name_2 + ".tar.bz2"),
        Path(data_dir, test_package_name + ".conda"),
        strict=False,
    )

    assert src == Path(data_dir, test_package_name_2 + ".tar.bz2")
    # not that critical exactly what mismatches; we are comparing separate packages
    assert len(missing) == 47
    assert mismatched == [
        "info/hash_input.json",
        "info/files",
        "info/index.json",
        "info/paths.json",
        "info/about.json",
        "info/git",
        "info/recipe/meta.yaml",
        "info/recipe/conda_build_config.yaml",
        "info/recipe/meta.yaml.template",
        "info/hash_input.json",
        "info/index.json",
        "info/files",
        "info/about.json",
        "info/paths.json",
        "info/git",
        "info/recipe/meta.yaml.template",
        "info/recipe/conda_build_config.yaml",
        "info/recipe/meta.yaml",
    ]


def test_check_payload_mock_packages():
    digests_tar = check_payload(os.path.join(data_dir, test_package_name + ".tar.bz2"))
    digests_conda = check_payload(os.path.join(data_dir, test_package_name + ".conda"))

    # both archive formats carry the same payload
    assert len(digests_tar) == 32
    assert digests_tar == digests_conda

    # every path maps to a lowercase sha256 hexdigest
    for path, digest in digests_tar.items():
        assert not path.startswith("info/")
        assert digest == digest.lower()
        assert len(digest) == 64
        int(digest, 16)

    # spot-check a digest against the actual bytes
    with tarfile.open(os.path.join(data_dir, test_package_name + ".tar.bz2")) as tf:
        member = tf.extractfile("lib/python3.7/site-packages/mock/__init__.py")
        assert member is not None
        expected = hashlib.sha256(member.read()).hexdigest()
    assert digests_tar["lib/python3.7/site-packages/mock/__init__.py"] == expected


def test_check_payload_case_sensitive(tmp_path):
    package = tmp_path / "case-1.0-0.tar.bz2"
    entry = _manifest_entry("lib/c.txt", b"hello")
    entry["_path"] = "Lib/c.txt"  # does not match the member's original name
    _build_payload_tar_bz2(str(package), {"lib/c.txt": b"hello"}, manifest_entries=[entry])
    with pytest.raises(InvalidArchiveError):
        check_payload(str(package))


@pytest.mark.parametrize("ext", [".tar.bz2", ".conda"])
def test_check_payload_unreadable(tmp_path, ext):
    junk = tmp_path / f"junk{ext}"
    junk.write_bytes(b"this is not an archive")
    with pytest.raises(InvalidArchiveError):
        check_payload(str(junk))

    missing = tmp_path / f"missing{ext}"
    with pytest.raises(InvalidArchiveError):
        check_payload(str(missing))


def test_check_payload_truncated(tmp_path):
    package = tmp_path / "truncated-1.0-0.tar.bz2"
    _build_payload_tar_bz2(str(package), {"lib/c.txt": b"hello" * 400})
    data = package.read_bytes()
    package.write_bytes(data[: len(data) // 2])
    with pytest.raises(InvalidArchiveError):
        check_payload(str(package))


def test_check_payload_bad_extension(tmp_path):
    with pytest.raises(ValueError):
        check_payload(str(tmp_path / "pinkie.rar"))


class TestManifestStructure:
    """info/paths.json must be well formed to be trusted."""

    def check(self, tmp_path, manifest_obj=None, manifest_entries=None, **kw):
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(
            str(package),
            {"lib/c.txt": b"hello"},
            manifest_obj=manifest_obj,
            manifest_entries=manifest_entries,
            **kw,
        )
        return package

    def test_valid(self, tmp_path):
        package = self.check(tmp_path)
        assert check_payload(str(package)) == {"lib/c.txt": hashlib.sha256(b"hello").hexdigest()}

    def test_uppercase_sha256_normalized(self, tmp_path):
        entry = _manifest_entry("lib/c.txt", b"hello")
        entry["sha256"] = entry["sha256"].upper()
        package = self.check(tmp_path, manifest_entries=[entry])
        # returned digests are lowercase
        assert check_payload(str(package)) == {"lib/c.txt": hashlib.sha256(b"hello").hexdigest()}

    @pytest.mark.parametrize("paths_version", [2, 0, 1.0, True, "1", None])
    def test_paths_version_must_be_integer_1(self, tmp_path, paths_version):
        manifest = {"paths": [_manifest_entry("lib/c.txt", b"hello")]}
        if paths_version is not None:
            manifest["paths_version"] = paths_version
        package = self.check(tmp_path, manifest_obj=manifest)
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_paths_must_be_a_list(self, tmp_path):
        package = self.check(
            tmp_path, manifest_obj={"paths_version": 1, "paths": {"lib/c.txt": {}}}
        )
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_entries_must_be_objects(self, tmp_path):
        package = self.check(tmp_path, manifest_obj={"paths_version": 1, "paths": ["lib/c.txt"]})
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_manifest_must_be_an_object(self, tmp_path):
        package = self.check(tmp_path, manifest_obj=[1, 2, 3])
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_manifest_must_be_json(self, tmp_path):
        package = tmp_path / "badjson-1.0-0.tar.bz2"
        with tarfile.open(package, "w:bz2") as tf:
            data = b"{not json"
            member = tarfile.TarInfo("info/paths.json")
            member.size = len(data)
            tf.addfile(member, io.BytesIO(data))
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_path_type_must_be_hardlink(self, tmp_path):
        entry = _manifest_entry("lib/c.txt", b"hello")
        entry["path_type"] = "softlink"
        package = self.check(tmp_path, manifest_entries=[entry])
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_entry_must_have_sha256(self, tmp_path):
        entry = _manifest_entry("lib/c.txt", b"hello")
        del entry["sha256"]
        package = self.check(tmp_path, manifest_entries=[entry])
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    @pytest.mark.parametrize("size", ["5", 5.0, None])
    def test_size_must_be_an_integer(self, tmp_path, size):
        entry = _manifest_entry("lib/c.txt", b"hello")
        if size is None:
            del entry["size_in_bytes"]
        else:
            entry["size_in_bytes"] = size
        package = self.check(tmp_path, manifest_entries=[entry])
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_duplicate_paths_rejected(self, tmp_path):
        entry = _manifest_entry("lib/c.txt", b"hello")
        package = self.check(tmp_path, manifest_entries=[entry, entry])
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    @pytest.mark.parametrize(
        "bad_path",
        ["lib//c.txt", "lib/./c.txt", "lib/../c.txt", "/lib/c.txt", "lib\\c.txt", ""],
    )
    def test_invalid_paths_rejected(self, tmp_path, bad_path):
        entry = _manifest_entry("lib/c.txt", b"hello")
        entry["_path"] = bad_path
        package = self.check(tmp_path, manifest_entries=[entry])
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_missing_manifest(self, tmp_path):
        package = self.check(tmp_path, write_manifest=False)
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_duplicate_manifest(self, tmp_path):
        package = tmp_path / "dup-1.0-0.tar.bz2"
        manifest = json.dumps(
            {"paths_version": 1, "paths": [_manifest_entry("lib/c.txt", b"hello")]}
        ).encode()
        with tarfile.open(package, "w:bz2") as tf:
            for _ in range(2):
                member = tarfile.TarInfo("info/paths.json")
                member.size = len(manifest)
                tf.addfile(member, io.BytesIO(manifest))
            member = tarfile.TarInfo("lib/c.txt")
            member.size = 5
            tf.addfile(member, io.BytesIO(b"hello"))
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_manifest_must_be_regular_file(self, tmp_path):
        package = tmp_path / "linked-1.0-0.tar.bz2"
        manifest = json.dumps(
            {"paths_version": 1, "paths": [_manifest_entry("lib/c.txt", b"hello")]}
        ).encode()
        with tarfile.open(package, "w:bz2") as tf:
            member = tarfile.TarInfo("info/other.json")
            member.size = len(manifest)
            tf.addfile(member, io.BytesIO(manifest))
            member = tarfile.TarInfo("info/paths.json")
            member.type = tarfile.LNKTYPE
            member.linkname = "info/other.json"
            tf.addfile(member)
            member = tarfile.TarInfo("lib/c.txt")
            member.size = 5
            tf.addfile(member, io.BytesIO(b"hello"))
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))


class TestPayloadCorrespondence:
    """Payload members and manifest entries must correspond one to one."""

    def test_wrong_sha256(self, tmp_path):
        entry = _manifest_entry("lib/c.txt", b"hello")
        entry["sha256"] = "0" * 64
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(package), {"lib/c.txt": b"hello"}, manifest_entries=[entry])
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_wrong_size(self, tmp_path):
        entry = _manifest_entry("lib/c.txt", b"hello")
        entry["size_in_bytes"] += 1
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(package), {"lib/c.txt": b"hello"}, manifest_entries=[entry])
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_member_missing_from_manifest(self, tmp_path):
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(package), {"lib/c.txt": b"hello"}, manifest_entries=[])
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_manifest_entry_missing_from_payload(self, tmp_path):
        entries = [
            _manifest_entry("lib/c.txt", b"hello"),
            _manifest_entry("lib/ghost.txt", b"hello"),
        ]
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(package), {"lib/c.txt": b"hello"}, manifest_entries=entries)
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_duplicate_member(self, tmp_path):
        package = tmp_path / "test-1.0-0.tar.bz2"
        manifest = json.dumps(
            {"paths_version": 1, "paths": [_manifest_entry("lib/c.txt", b"hello")]}
        ).encode()
        with tarfile.open(package, "w:bz2") as tf:
            member = tarfile.TarInfo("info/paths.json")
            member.size = len(manifest)
            tf.addfile(member, io.BytesIO(manifest))
            for _ in range(2):
                member = tarfile.TarInfo("lib/c.txt")
                member.size = 5
                tf.addfile(member, io.BytesIO(b"hello"))
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    @pytest.mark.parametrize("bad_name", ["lib//c.txt", "lib/./c.txt", "lib/../c.txt"])
    def test_member_with_invalid_path(self, tmp_path, bad_name):
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(package), {bad_name: b"hello"})
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_symlink_member_rejected(self, tmp_path):
        symlink = tarfile.TarInfo("lib/s.txt")
        symlink.type = tarfile.SYMTYPE
        symlink.linkname = "c.txt"
        entries = [
            _manifest_entry("lib/c.txt", b"hello"),
            {"_path": "lib/s.txt", "path_type": "softlink"},
        ]
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(
            str(package),
            {"lib/c.txt": b"hello"},
            manifest_entries=entries,
            extra_members=[symlink],
        )
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_directory_members_not_in_manifest(self, tmp_path):
        directory = tarfile.TarInfo("lib")
        directory.type = tarfile.DIRTYPE
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(package), {"lib/c.txt": b"hello"}, extra_members=[directory])
        assert check_payload(str(package)) == {"lib/c.txt": hashlib.sha256(b"hello").hexdigest()}


class TestHardlinks:
    files = {"lib/c.txt": b"hello", "lib/d.txt": b"other"}

    def test_forward_reference_and_chain(self, tmp_path):
        # a -> b -> c, all added after the regular files
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(
            str(package),
            self.files,
            {"lib/a.txt": "lib/b.txt", "lib/b.txt": "lib/c.txt"},
        )
        digests = check_payload(str(package))
        expected = hashlib.sha256(b"hello").hexdigest()
        assert digests["lib/a.txt"] == digests["lib/b.txt"] == digests["lib/c.txt"] == expected
        assert digests["lib/d.txt"] == hashlib.sha256(b"other").hexdigest()

    def test_conda_component_hardlinks(self, tmp_path):
        tar_path = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(tar_path), self.files, {"lib/a.txt": "lib/c.txt"})
        assert api.transmute(str(tar_path), ".conda", str(tmp_path), zstd_compress_level=3) == {}
        digests = check_payload(str(tmp_path / "test-1.0-0.conda"))
        assert digests == check_payload(str(tar_path))

    def test_broken_link(self, tmp_path):
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(package), self.files, {"lib/a.txt": "lib/missing.txt"})
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_link_cycle(self, tmp_path):
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(
            str(package), self.files, {"lib/a.txt": "lib/b.txt", "lib/b.txt": "lib/a.txt"}
        )
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_link_to_itself(self, tmp_path):
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(package), self.files, {"lib/a.txt": "lib/a.txt"})
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_link_target_outside_payload(self, tmp_path):
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(package), self.files, {"lib/a.txt": "info/paths.json"})
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))

    def test_link_target_with_dotdot(self, tmp_path):
        package = tmp_path / "test-1.0-0.tar.bz2"
        _build_payload_tar_bz2(str(package), self.files, {"lib/a.txt": "../escape.txt"})
        with pytest.raises(InvalidArchiveError):
            check_payload(str(package))
