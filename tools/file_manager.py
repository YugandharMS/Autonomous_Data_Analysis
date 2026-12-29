"""Safe local filesystem operations for Agent 1 run artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
import tempfile
from typing import Any, Callable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _table_from_pandas(dataframe: pd.DataFrame) -> pa.Table:
    """Convert a pandas DataFrame once for the current Parquet write."""
    return pa.Table.from_pandas(dataframe, preserve_index=False)


class FileManagerError(RuntimeError):
    """Raised when a requested filesystem operation cannot be completed safely."""


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class FileManager:
    """Manage run directories and atomically publish files beneath one root.

    Path checks assume ordinary local-filesystem use. They do not defend against
    a separate malicious process racing to replace directories between checks.
    """

    def __init__(self, output_root: str | Path | None = None) -> None:
        if output_root is None:
            root = Path(__file__).resolve().parent.parent / "data" / "output"
        else:
            if not isinstance(output_root, (str, Path)):
                raise TypeError("output_root must be a string, Path, or None")
            if isinstance(output_root, str) and not output_root.strip():
                raise ValueError("output_root must not be empty or whitespace")
            root = Path(output_root).expanduser()
            if root.is_symlink():
                raise ValueError(f"configured output root must not be a symlink: '{root}'")
        self.output_root = root.absolute().resolve(strict=False)

    @staticmethod
    def _validate_run_id(run_id: str) -> str:
        if not isinstance(run_id, str):
            raise TypeError("run_id must be a string")
        if not run_id or not run_id.strip():
            raise ValueError("run_id must not be empty or whitespace")
        if "\x00" in run_id or "/" in run_id or "\\" in run_id:
            raise ValueError("run_id must be a single safe portable directory name")
        if run_id in {".", ".."} or ".." in run_id:
            raise ValueError("run_id must not contain a path traversal component")
        if not _RUN_ID_RE.fullmatch(run_id):
            raise ValueError("run_id may contain only letters, digits, dot, underscore, and hyphen")
        if run_id.endswith((".", " ")):
            raise ValueError("run_id must not end with a dot or space")
        device = run_id.split(".", 1)[0].upper()
        if device in _WINDOWS_RESERVED:
            raise ValueError(f"run_id '{run_id}' is a platform-reserved name")
        return run_id

    def _ensure_output_root(self) -> Path:
        try:
            self.output_root.mkdir(parents=True, exist_ok=True)
            if self.output_root.is_symlink():
                raise ValueError("configured output root must not be a symlink")
            if not self.output_root.is_dir():
                raise NotADirectoryError(str(self.output_root))
            return self.output_root.resolve(strict=True)
        except ValueError:
            raise
        except OSError as exc:
            raise FileManagerError(f"Unable to create or validate output root '{self.output_root}'") from exc

    def create_run_directory(self, run_id: str) -> Path:
        """Create a new direct-child run directory; never reuse an existing one."""
        safe_id = self._validate_run_id(run_id)
        root = self._ensure_output_root()
        target = root / safe_id
        try:
            target.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise FileManagerError(f"Run directory already exists: '{target}'") from exc
        except OSError as exc:
            raise FileManagerError(f"Unable to create run directory '{target}'") from exc
        return target.resolve(strict=True)

    def _validated_run_directory(self, run_directory: str | Path) -> Path:
        if not isinstance(run_directory, (str, Path)):
            raise TypeError("run_directory must be a string or Path")
        candidate = Path(run_directory).expanduser().absolute()
        if candidate.is_symlink():
            raise ValueError(f"run directory must not be a symlink: '{candidate}'")
        try:
            root = self.output_root.resolve(strict=True)
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"run directory must already exist beneath output root: '{candidate}'") from exc
        if not resolved.is_dir():
            raise ValueError(f"run directory is not a directory: '{candidate}'")
        if resolved.parent != root:
            raise ValueError(f"run directory must be a direct child of output root '{root}'")
        return resolved

    @staticmethod
    def _relative_parts(relative_path: str | Path) -> tuple[str, ...]:
        if not isinstance(relative_path, (str, Path)):
            raise TypeError("relative_path must be a string or Path")
        raw = os.fspath(relative_path)
        if not isinstance(raw, str):
            raise TypeError("relative_path must be a text path")
        if not raw or not raw.strip():
            raise ValueError("relative_path must not be empty or whitespace")
        if "\x00" in raw:
            raise ValueError("relative_path must not contain null bytes")
        win = PureWindowsPath(raw)
        posix = PurePosixPath(raw)
        if posix.is_absolute() or win.is_absolute() or win.drive or win.root:
            raise ValueError("relative_path must not be absolute, drive-qualified, or rooted")
        normalized = raw.replace("\\", "/")
        parts = tuple(normalized.split("/"))
        if any(
            part in {"", ".", ".."}
            or part.rstrip(" .") in {"", ".", ".."}
            or part.endswith((".", " "))
            for part in parts
        ):
            raise ValueError("relative_path must not contain empty, dot, or traversal components")
        return parts

    def resolve_run_path(self, run_directory: str | Path, relative_path: str | Path) -> Path:
        """Resolve a safe artifact target without creating files or directories."""
        run_dir = self._validated_run_directory(run_directory)
        parts = self._relative_parts(relative_path)
        target = run_dir.joinpath(*parts)
        current = run_dir
        for part in parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"artifact path contains a symlink component: '{current}'")
        resolved_target = target.resolve(strict=False)
        try:
            resolved_target.relative_to(run_dir)
        except ValueError as exc:
            raise ValueError(f"artifact path escapes run directory: '{relative_path}'") from exc
        if target.exists() and target.is_dir():
            raise ValueError(f"artifact destination is a directory: '{target}'")
        return resolved_target

    def _revalidate_target(self, run_directory: str | Path, relative_path: str | Path) -> Path:
        run_dir = self._validated_run_directory(run_directory)
        target = self.resolve_run_path(run_dir, relative_path)
        if target.exists() and not target.is_file():
            raise ValueError(f"artifact destination is not a regular file: '{target}'")
        if target.is_symlink():
            raise ValueError(f"artifact destination must not be a symlink: '{target}'")
        return target

    @staticmethod
    def _write_bytes(fd: int, payload: bytes) -> None:
        try:
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())

    def _atomic_publish(
        self,
        run_directory: str | Path,
        relative_path: str | Path,
        writer: Callable[[int], None],
        *,
        overwrite: bool,
    ) -> Path:
        target = self.resolve_run_path(run_directory, relative_path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise FileManagerError(f"Unable to create artifact directory '{target.parent}'") from exc
        target = self._revalidate_target(run_directory, relative_path)
        if target.exists() and not overwrite:
            raise FileManagerError(f"Artifact already exists and overwrite is disabled: '{target}'")
        if target.exists() and not target.is_file():
            raise ValueError(f"artifact destination is not a regular file: '{target}'")

        fd: int | None = None
        temporary: str | None = None
        try:
            fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
            writer_fd, fd = fd, None  # the writer owns and closes the descriptor
            writer(writer_fd)
            # Recheck after the temporary file has been prepared.
            target = self._revalidate_target(run_directory, relative_path)
            if overwrite:
                os.replace(temporary, target)
                temporary = None
            else:
                # A same-directory hard link publishes without replacing a file
                # created after the earlier existence check.
                os.link(temporary, target)
                os.unlink(temporary)
                temporary = None
            return target
        except FileExistsError as exc:
            raise FileManagerError(f"Artifact already exists and overwrite is disabled: '{target}'") from exc
        except UnicodeError as exc:
            raise ValueError(f"Unable to encode artifact '{target}' using the requested encoding") from exc
        except OSError as exc:
            raise FileManagerError(f"Unable to publish artifact '{target}'") from exc
        finally:
            if fd is not None:
                os.close(fd)
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
                except OSError as cleanup_exc:
                    # Do not mask an active exception; surface cleanup failure
                    # when publication otherwise completed only through outer code.
                    if not sys.exc_info()[0]:
                        raise FileManagerError(f"Unable to remove temporary artifact '{temporary}'") from cleanup_exc

    def write_json(
        self, run_directory: str | Path, relative_path: str | Path, data: Any,
        *, indent: int | None = 2, overwrite: bool = False,
    ) -> Path:
        """Serialize JSON-compatible data and atomically publish UTF-8 JSON."""
        if indent is not None and (type(indent) is not int or indent < 0):
            raise ValueError("indent must be a non-negative integer or None")
        self.resolve_run_path(run_directory, relative_path)
        try:
            text = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=indent) + "\n"
            payload = text.encode("utf-8")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Data for JSON artifact '{relative_path}' is not JSON-serializable: {exc}") from exc
        return self._atomic_publish(run_directory, relative_path, lambda fd: self._write_bytes(fd, payload), overwrite=overwrite)

    def write_text(
        self, run_directory: str | Path, relative_path: str | Path, text: str,
        *, encoding: str = "utf-8", overwrite: bool = False,
    ) -> Path:
        """Atomically publish text using the requested character encoding."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not isinstance(encoding, str):
            raise TypeError("encoding must be a string")
        if not encoding:
            raise ValueError("encoding must be a non-empty encoding name")
        self.resolve_run_path(run_directory, relative_path)
        try:
            payload = text.encode(encoding)
        except (LookupError, UnicodeError) as exc:
            raise ValueError(f"Unable to encode text artifact '{relative_path}' using encoding '{encoding}'") from exc
        return self._atomic_publish(run_directory, relative_path, lambda fd: self._write_bytes(fd, payload), overwrite=overwrite)

    def write_dataframe_csv(
        self, run_directory: str | Path, relative_path: str | Path, dataframe: pd.DataFrame,
        *, encoding: str = "utf-8", overwrite: bool = False,
    ) -> Path:
        """Stream a DataFrame to an atomically published CSV without its index."""
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame")
        if not isinstance(encoding, str):
            raise TypeError("encoding must be a string")
        if not encoding:
            raise ValueError("encoding must be a non-empty encoding name")
        try:
            "".encode(encoding)
        except LookupError as exc:
            raise ValueError(f"Unknown text encoding '{encoding}'") from exc
        self.resolve_run_path(run_directory, relative_path)

        def write_csv(fd: int) -> None:
            try:
                stream = os.fdopen(fd, "w", encoding=encoding, newline="")
            except BaseException:
                os.close(fd)
                raise
            with stream:
                dataframe.to_csv(stream, index=False, lineterminator="\n")
                stream.flush()
                os.fsync(stream.fileno())

        return self._atomic_publish(run_directory, relative_path, write_csv, overwrite=overwrite)

    def write_dataframe_parquet(
        self,
        run_directory: str | Path,
        relative_path: str | Path,
        dataframe: pd.DataFrame,
        *,
        compression: str = "snappy",
        overwrite: bool = False,
    ) -> Path:
        """Atomically write a validated DataFrame as Parquet using PyArrow."""
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame")
        if not isinstance(compression, str) or compression not in {"snappy", "gzip", "brotli", "lz4", "zstd", "none"}:
            raise ValueError("compression must be one of: snappy, gzip, brotli, lz4, zstd, none")
        if dataframe.columns.has_duplicates:
            raise ValueError("DataFrame column names must be unique before Parquet persistence")
        for position, name in enumerate(dataframe.columns):
            series = dataframe.iloc[:, position]
            if pd.api.types.is_object_dtype(series.dtype):
                values = []
                for value in series.tolist():
                    if value is None or value is pd.NA:
                        continue
                    try:
                        is_missing = bool(pd.isna(value)) if not hasattr(pd.isna(value), "__len__") else False
                    except (TypeError, ValueError):
                        is_missing = False
                    if not is_missing:
                        values.append(value)
                scalar_types = {type(value).__name__ for value in values}
                if len(scalar_types) > 1:
                    raise ValueError(
                        f"Column '{name}' at position {position} is a mixed object column "
                        f"with scalar types {sorted(scalar_types)}; it cannot be persisted safely"
                    )
        try:
            table = _table_from_pandas(dataframe)
        except (TypeError, ValueError, pa.ArrowException) as exc:
            raise ValueError(
                f"DataFrame cannot be represented safely by PyArrow: {exc}"
            ) from exc
        arrow_compression = None if compression == "none" else compression
        self.resolve_run_path(run_directory, relative_path)

        def write_parquet(fd: int) -> None:
            try:
                stream = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            with stream:
                pq.write_table(
                    table,
                    stream,
                    compression=arrow_compression,
                )
                stream.flush()
                os.fsync(stream.fileno())

        return self._atomic_publish(
            run_directory,
            relative_path,
            write_parquet,
            overwrite=overwrite,
        )
