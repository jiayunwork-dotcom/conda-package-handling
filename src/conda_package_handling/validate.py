from __future__ import annotations

import hashlib
import json
import os
import zipfile
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from conda_package_streaming import package_streaming

from .exceptions import InvalidArchiveError


def validate_converted_files_match(
    src_file_or_folder, subject, reference_ext=""
):  # pragma: nocover
    # No longer used by conda-package-handling
    from .api import extract

    with TemporaryDirectory() as tmpdir:
        assert tmpdir is not None
        if os.path.isdir(src_file_or_folder):
            src_folder = src_file_or_folder
        else:
            extract(src_file_or_folder + reference_ext, dest_dir=os.path.join(tmpdir, "src"))
            src_folder = os.path.join(tmpdir, "src")

        converted_folder = os.path.join(tmpdir, "converted")
        extract(subject, dest_dir=converted_folder)

        missing_files = set()
        mismatch_size = set()
        for root, dirs, files in os.walk(src_folder):
            for f in files:
                absfile = os.path.join(root, f)
                rp = os.path.relpath(absfile, src_folder)
                destpath = os.path.join(converted_folder, rp)
                if not os.path.islink(destpath):
                    if not os.path.isfile(destpath):
                        missing_files.add(rp)
                    elif os.stat(absfile).st_size != os.stat(destpath).st_size:
                        mismatch_size.add(rp)
    return src_file_or_folder, missing_files, mismatch_size


def hash_fn():
    return hashlib.blake2b()


IGNORE_FIELDS = {
    "uid",
    "gid",
    "mtime",
    "uname",
    "gname",
    "chksum",
}  #: ignore if not strict


def validate_converted_files_match_streaming(
    src: str | Path, reference: str | Path, *, strict=True
):
    """
    Check that two .tar.bz2 or .conda files (either of src_file and
    reference_file can be either format) match exactly, down to the timestamps
    etc.

    Does not check outside of the info- and pkg- components of a .conda.
    (conda's metadata.json, which gives the version "2" of the format)

    If strict = True, also check for matching uid, gid, mtime, uname, gname.
    """
    source_set = {}
    reference_set = {}
    ignore_fields = {"chksum"} if strict else IGNORE_FIELDS

    def get_fileset(filename: str | Path):
        fileset = {}
        components = ["info", "pkg"] if os.fspath(filename).endswith(".conda") else ["pkg"]
        with open(filename, "rb") as conda_file:
            for component in components:
                for tar, member in package_streaming.stream_conda_component(
                    filename, conda_file, component
                ):
                    info = {k: v for k, v in member.get_info().items() if k not in ignore_fields}

                    if member.isfile():
                        hasher = hash_fn()
                        fd = tar.extractfile(member)
                        assert fd is not None
                        for block in iter(lambda: fd.read(1 << 18), b""):  # type: ignore
                            hasher.update(block)

                        info["digest"] = hasher.hexdigest()

                    fileset[info["name"]] = info

        return fileset

    source_set = get_fileset(src)
    reference_set = get_fileset(reference)

    missing = []
    mismatched = []

    if source_set != reference_set:
        for file in chain(source_set, reference_set):
            if not (file in source_set and file in reference_set):
                missing.append(file)
            elif source_set[file] != reference_set[file]:
                mismatched.append(file)

    return src, missing, mismatched


MANIFEST_PATH = "info/paths.json"  #: location of the payload manifest in a package


class _VerifiedPayload(NamedTuple):
    digests: dict[str, str]  #: payload path -> lowercase sha256 hexdigest
    #: payload path -> path of the regular file that ultimately holds its bytes
    representatives: dict[str, str]


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_payload_path(path: str) -> bool:
    """
    Check that an archive-relative path is well formed: no backslashes and no
    empty, ``.`` or ``..`` segments (which also rules out absolute paths).
    """
    if not path or "\\" in path:
        return False
    return all(segment not in ("", ".", "..") for segment in path.split("/"))


def _read_manifest(tar, member, fn):
    fd = tar.extractfile(member)
    if fd is None:  # pragma: no cover
        raise InvalidArchiveError(fn, f"could not read {MANIFEST_PATH}")
    try:
        manifest = json.loads(fd.read())
    except ValueError as e:
        raise InvalidArchiveError(fn, f"{MANIFEST_PATH} is not valid JSON: {e}") from e
    if not isinstance(manifest, dict):
        raise InvalidArchiveError(fn, f"{MANIFEST_PATH} must contain a JSON object")
    return manifest


def _read_package(fn):
    """
    Read the manifest and the payload of a local package in a single pass per
    component.

    Returns ``(manifest, files, hardlinks)`` where ``files`` maps regular file
    paths to ``(size, lowercase sha256)`` and ``hardlinks`` maps hardlink paths
    to their raw tar link target.
    """
    is_conda = fn.endswith(".conda")
    components = ["info", "pkg"] if is_conda else ["pkg"]
    manifest = None
    manifest_members = 0
    files: dict[str, tuple[int, str]] = {}
    hardlinks: dict[str, str] = {}

    with open(fn, "rb") as fileobj:
        # open the .conda's ZipFile once for both components
        zf = zipfile.ZipFile(fileobj) if is_conda else None
        try:
            for component in components:
                stream = package_streaming.stream_conda_component(fn, fileobj, component, zf=zf)
                try:
                    for tar, member in stream:
                        name = member.name
                        if is_conda:
                            in_info = component == "info"
                        else:
                            in_info = name == "info" or name.startswith("info/")
                        if in_info:
                            if name == MANIFEST_PATH:
                                manifest_members += 1
                                if not member.isfile():
                                    raise InvalidArchiveError(
                                        fn, f"{MANIFEST_PATH} is not a regular file"
                                    )
                                if manifest_members > 1:
                                    raise InvalidArchiveError(
                                        fn, f"duplicate {MANIFEST_PATH} members"
                                    )
                                manifest = _read_manifest(tar, member, fn)
                            continue
                        # payload member
                        if member.isdir():
                            # directories are not listed in the manifest
                            continue
                        if not _is_valid_payload_path(name):
                            raise InvalidArchiveError(fn, f"invalid path in archive: {name!r}")
                        if name in files or name in hardlinks:
                            raise InvalidArchiveError(fn, f"duplicate path in archive: {name!r}")
                        if member.isfile():
                            hasher = hashlib.sha256()
                            size = 0
                            fd = tar.extractfile(member)
                            if fd is None:  # pragma: no cover
                                raise InvalidArchiveError(fn, f"could not read {name!r}")
                            for block in iter(lambda: fd.read(1 << 18), b""):
                                hasher.update(block)
                                size += len(block)
                            files[name] = (size, hasher.hexdigest())
                        elif member.islnk():
                            hardlinks[name] = member.linkname
                        else:
                            raise InvalidArchiveError(
                                fn,
                                f"unsupported member type for {name!r}; payload may "
                                "only contain regular files, hardlinks and directories",
                            )
                finally:
                    stream.close()
        finally:
            if zf is not None:
                zf.close()

    if manifest_members == 0:
        raise InvalidArchiveError(fn, f"missing {MANIFEST_PATH}")
    return manifest, files, hardlinks


def _manifest_entries(fn, manifest) -> dict[str, tuple[str, int]]:
    """
    Validate the structure of ``info/paths.json``; return a dict of payload
    path to ``(lowercase sha256, size_in_bytes)``.
    """
    paths_version = manifest.get("paths_version")
    if not _is_int(paths_version) or paths_version != 1:
        raise InvalidArchiveError(fn, f"{MANIFEST_PATH}: paths_version must be integer 1")
    paths = manifest.get("paths")
    if not isinstance(paths, list):
        raise InvalidArchiveError(fn, f"{MANIFEST_PATH}: paths must be a list")
    entries = {}
    for entry in paths:
        if not isinstance(entry, dict):
            raise InvalidArchiveError(fn, f"{MANIFEST_PATH}: entries must be objects")
        path = entry.get("_path")
        if not isinstance(path, str) or not _is_valid_payload_path(path):
            raise InvalidArchiveError(fn, f"{MANIFEST_PATH}: invalid _path {path!r}")
        if path in entries:
            raise InvalidArchiveError(fn, f"{MANIFEST_PATH}: duplicate path {path!r}")
        if entry.get("path_type") != "hardlink":
            raise InvalidArchiveError(
                fn, f"{MANIFEST_PATH}: {path!r} path_type must be 'hardlink'"
            )
        sha256 = entry.get("sha256")
        if not isinstance(sha256, str):
            raise InvalidArchiveError(fn, f"{MANIFEST_PATH}: {path!r} missing sha256")
        size = entry.get("size_in_bytes")
        if not _is_int(size):
            raise InvalidArchiveError(
                fn, f"{MANIFEST_PATH}: {path!r} size_in_bytes must be an integer"
            )
        entries[path] = (sha256.lower(), size)
    return entries


def _resolve_hardlinks(fn, files, hardlinks) -> dict[str, str]:
    """
    Map every payload path to the regular file that holds its bytes, following
    hardlink chains (which may point forwards in the archive) to their final
    regular file.
    """
    representatives = {name: name for name in files}
    for name in hardlinks:
        seen = {name}
        target = hardlinks[name]
        while target in hardlinks:
            if target in seen:
                raise InvalidArchiveError(fn, f"hardlink cycle detected at {target!r}")
            seen.add(target)
            target = hardlinks[target]
        if target not in files:
            raise InvalidArchiveError(
                fn,
                f"hardlink {name!r} points to {hardlinks[name]!r} which does not "
                "resolve to a regular file in the payload",
            )
        representatives[name] = target
    return representatives


def _verify_payload(fn) -> _VerifiedPayload:
    """
    Verify a local package against its manifest, returning payload digests and
    hardlink resolution. See :func:`check_payload`.
    """
    fn = os.fspath(fn)
    if not fn.endswith((".conda", ".tar.bz2")):
        raise ValueError(
            f"Don't know how to verify payload of {fn!r}; "
            "supported extensions are .conda and .tar.bz2"
        )
    try:
        manifest, files, hardlinks = _read_package(fn)
        entries = _manifest_entries(fn, manifest)
        representatives = _resolve_hardlinks(fn, files, hardlinks)

        payload_paths = set(files) | set(hardlinks)
        manifest_paths = set(entries)
        if payload_paths != manifest_paths:
            not_in_manifest = sorted(payload_paths - manifest_paths)
            not_in_payload = sorted(manifest_paths - payload_paths)
            raise InvalidArchiveError(
                fn,
                f"payload and {MANIFEST_PATH} do not match; "
                f"not in manifest: {not_in_manifest}; not in payload: {not_in_payload}",
            )

        digests = {}
        for path in sorted(payload_paths):
            size, hexdigest = files[representatives[path]]
            expected_sha256, expected_size = entries[path]
            if expected_sha256 != hexdigest or expected_size != size:
                raise InvalidArchiveError(
                    fn,
                    f"payload file {path!r} does not match {MANIFEST_PATH} "
                    f"(expected sha256 {expected_sha256}, size {expected_size}; "
                    f"got sha256 {hexdigest}, size {size})",
                )
            digests[path] = hexdigest
    except InvalidArchiveError:
        raise
    except Exception as e:
        raise InvalidArchiveError(fn, f"failed with error: {e}") from e
    return _VerifiedPayload(digests, representatives)


def check_payload(fn) -> dict[str, str]:
    """
    Verify the payload of a local ``.conda`` or ``.tar.bz2`` package against
    its ``info/paths.json`` manifest.

    Every payload member must be listed in the manifest with
    ``path_type: "hardlink"`` and a ``sha256``/``size_in_bytes`` matching the
    actual bytes; tar hardlinks are checked against the regular file they
    ultimately resolve to.

    :param fn: path to a local ``.conda`` or ``.tar.bz2`` package
    :return: dict mapping each payload path to its lowercase sha256 hexdigest
    :raises InvalidArchiveError: if the package cannot be read or the payload
        does not match the manifest
    """
    return _verify_payload(fn).digests
