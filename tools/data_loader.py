"""Deterministic discovery and loading utilities for CSV and Excel sources."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xls", ".xlsx", ".xlsm"}


def _file_size_bytes(path: Path) -> int | None:
	"""Return a source's physical size without making ingestion fail."""
	try:
		return path.stat().st_size
	except OSError:
		return None


def _source_metadata(path: Path) -> dict[str, Any]:
	extension = path.suffix.lower()
	return {
		"source": str(path),
		"path": str(path),
		"filename": path.name,
		"extension": extension,
		"format": "csv" if extension == ".csv" else "excel",
		"file_size_bytes": _file_size_bytes(path),
	}


def discover_sources(input_path: str | Path) -> list[dict[str, Any]]:
	"""Discover supported files directly inside a file or directory.

	Directory traversal is intentionally non-recursive. Returned paths are
	sorted by case-insensitive filename and then by their full path.
	"""
	path = Path(input_path)
	if not path.exists():
		raise FileNotFoundError(f"Input path does not exist: {path}")
	if path.is_file():
		if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
			raise ValueError(f"Unsupported file extension: {path.suffix or '<none>'}")
		return [_source_metadata(path)]
	if not path.is_dir():
		raise ValueError(f"Input path is neither a file nor a directory: {path}")

	files = [item for item in path.iterdir() if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS]
	files.sort(key=lambda item: (item.name.casefold(), str(item).casefold()))
	return [_source_metadata(item) for item in files]


def load_csv(
	path: str | Path,
	*,
	encoding: str | None = None,
	delimiter: str = ",",
	**read_options: Any,
) -> pd.DataFrame:
	"""Load one CSV without cleaning or otherwise changing its values."""
	file_path = Path(path)
	if not file_path.exists():
		raise FileNotFoundError(f"CSV file does not exist: {file_path}")
	try:
		options: dict[str, Any] = {"sep": delimiter, **read_options}
		if encoding is not None:
			options["encoding"] = encoding
		return pd.read_csv(file_path, **options)
	except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as exc:
		raise ValueError(f"Unable to parse CSV file '{file_path}': {exc}") from exc


def load_excel(
	path: str | Path,
	*,
	sheet_name: str | int | list[str | int] | None = None,
	**read_options: Any,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
	"""Load one Excel sheet or all sheets, preserving sheet names.

	``sheet_name=None`` loads all sheets and returns a mapping of sheet name
	to DataFrame. A requested single sheet returns a DataFrame.
	"""
	file_path = Path(path)
	if not file_path.exists():
		raise FileNotFoundError(f"Excel file does not exist: {file_path}")
	try:
		requested_sheet = sheet_name if sheet_name is not None else None
		result = pd.read_excel(file_path, sheet_name=requested_sheet, **read_options)
	except (OSError, ImportError, ValueError, pd.errors.ParserError, KeyError) as exc:
		raise ValueError(f"Unable to parse Excel file '{file_path}': {exc}") from exc
	if isinstance(result, dict):
		return dict(sorted(result.items(), key=lambda item: item[0].casefold()))
	return result


def load_source(source: Mapping[str, Any] | str | Path) -> dict[str, Any]:
	"""Load a discovered source into a uniform ``source`` plus ``tables`` record."""
	metadata = dict(source) if isinstance(source, Mapping) else _source_metadata(Path(source))
	path = Path(metadata.get("path", metadata.get("source", "")))
	if "file_size_bytes" not in metadata:
		metadata["file_size_bytes"] = _file_size_bytes(path)
	extension = metadata.get("extension", path.suffix.lower()).lower()
	if extension not in SUPPORTED_EXTENSIONS:
		raise ValueError(f"Unsupported file extension: {extension or '<none>'}")

	if extension == ".csv":
		table = load_csv(path)
		tables = {path.stem: table}
	else:
		loaded = load_excel(path)
		tables = loaded if isinstance(loaded, dict) else {path.stem: loaded}
	return {"source": metadata, "tables": tables}
