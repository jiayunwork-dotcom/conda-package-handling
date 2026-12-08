"""
Exception-compatible adapter from conda_package_streaming.
"""

from __future__ import annotations

import io
import os
import tarfile
import zipfile
from collections.abc import Generator
from contextlib import redirect_stdout
from pathlib import Path
from tarfile import TarError
from zipfile import BadZipFile

from conda_package_streaming.extract import exceptions as cps_exceptions
from conda_package_streaming.extract import extract_stream, package_streaming

from . import exceptions

_HAS_TAR_FILTER = hasattr(tarfile, "tar_filter")


def _stream_components(
    filename: str | Path,
    components: list[str],
    dest_dir: str | Path = "",
) -> Generator[Generator[tuple[tarfile.TarFile, tarfile.TarInfo]]]:
    if str(filename).endswith(".tar.bz2"):
        assert components == ["pkg"]

    try:
        with open(filename, "rb") as fileobj:
            # Open the .conda's ZipFile once and reuse it for every
            # component instead of letting ``stream_conda_component``
            # rebuild it per component. Saves the central-directory
            # parse on the second component; ~50 us per archive.
            # .tar.bz2 ignores ``zf=``. See #318 (depends on
            # conda/conda-package-streaming#173).
            zf: zipfile.ZipFile | None = None
            if str(filename).endswith(".conda"):
                zf = zipfile.ZipFile(fileobj)
            try:
                for component in components:
                    yield package_streaming.stream_conda_component(
                        filename,
                        fileobj,
                        component=component,
                        zf=zf,
                    )
            finally:
                if zf is not None:
                    zf.close()
    except cps_exceptions.CaseInsensitiveFileSystemError as e:
        raise exceptions.CaseInsensitiveFileSystemError(filename, dest_dir) from e
    except (OSError, TarError, BadZipFile) as e:
        raise exceptions.InvalidArchiveError(filename, f"failed with error: {str(e)}") from e


def _extract(filename: str | Path, dest_dir: str | Path, components: list[str]):
    """
    Extract .conda or .tar.bz2 package to dest_dir.

    If it's a conda package, components may be ["pkg", "info"]

    If it's a .tar.bz2 package, components must equal ["pkg"]

    Internal. Skip directly to conda-package-streaming if you don't need
    exception compatibility.
    """
    for stream in _stream_components(filename, components, dest_dir=dest_dir):
        try:
            extract_stream(stream, dest_dir)
        except cps_exceptions.CaseInsensitiveFileSystemError as e:
            raise exceptions.CaseInsensitiveFileSystemError(filename, dest_dir) from e
        except (OSError, TarError, BadZipFile) as e:
            raise exceptions.InvalidArchiveError(filename, f"failed with error: {str(e)}") from e


def _extract_verified(
    filename: str | Path,
    dest_dir: str | Path,
    components: list[str],
    hardlinks: dict[str, str],
):
    """
    Extract a package whose payload passed ``validate.check_payload``.

    ``hardlinks`` maps payload hardlink member paths to the path of the
    regular file that ultimately holds their bytes (as resolved by
    ``validate``). Those members are created as real hardlinks (shared inode)
    after everything else was extracted, so links pointing to later members
    or to other hardlinks work.

    Internal. Same exception compatibility as ``_extract``.
    """
    dest_dir = os.path.realpath(dest_dir)
    deferred: list[tuple[str, str]] = []

    def is_within_dest_dir(name):
        abs_target = os.path.realpath(os.path.join(dest_dir, name))
        prefix = os.path.commonpath((dest_dir, abs_target))
        return prefix == dest_dir

    for component, stream in zip(
        components, _stream_components(filename, components, dest_dir=dest_dir)
    ):
        try:
            for tar_file, _ in stream:
                # careful not to seek backwards
                def checked_members():
                    # from conda_package_streaming.extract:extract_stream
                    for member in tar_file:
                        # payload hardlinks only occur in the pkg component
                        target = hardlinks.get(member.name) if component == "pkg" else None
                        if target is not None:
                            # create below, once every regular file exists
                            deferred.append((member.name, target))
                            continue
                        if not is_within_dest_dir(member.name):
                            raise cps_exceptions.SafetyError(
                                f"contains unsafe path: {member.name}"
                            )
                        yield member

                tar_args = {"path": dest_dir, "members": checked_members()}
                if _HAS_TAR_FILTER:
                    tar_args["filter"] = "fully_trusted"
                tar_file.extractall(**tar_args)

                # next iteraton of for loop raises GeneratorExit in stream
                # see comments in conda_package_streaming.extract:extract_stream
                stream.close()
        except cps_exceptions.CaseInsensitiveFileSystemError as e:
            raise exceptions.CaseInsensitiveFileSystemError(filename, dest_dir) from e
        except (OSError, TarError, BadZipFile) as e:
            raise exceptions.InvalidArchiveError(filename, f"failed with error: {str(e)}") from e

    for name, target in deferred:
        link_path = os.path.join(dest_dir, name)
        parent = os.path.dirname(link_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        try:
            os.link(os.path.join(dest_dir, target), link_path)
        except OSError as e:
            raise exceptions.InvalidArchiveError(
                filename, f"failed to create hardlink {name}: {str(e)}"
            ) from e


def _list(filename: str, components: list[str], verbose=True):
    memfile = io.StringIO()
    for component in _stream_components(filename, components):
        for tar, _ in component:
            with redirect_stdout(memfile):
                tar.list(verbose=verbose)
            # next iteraton of for loop raises GeneratorExit in stream
            # see comments in conda_package_streaming.extract:extract_stream
            # and docstring in conda_package_streaming.package_streaming:stream_conda_info
            component.close()
    memfile.seek(0)
    if verbose:
        lines = sorted(
            memfile.readlines(),
            # verbose Tarfile.list() produces lines like:
            # ?rw-r--r-- 502/20 2342 2018-10-04 14:02:00 info/about.json
            # We only want the last part but we need to be mindful of paths containing spaces
            key=lambda line: line.split(None, 5)[-1],
        )
    else:
        lines = sorted(memfile.readlines())
    print("".join(lines), end="")
