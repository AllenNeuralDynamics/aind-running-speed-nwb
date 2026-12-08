"""Session and subject fields read from an asset's core metadata files.

The only module that reads aind-data-schema files or distinguishes their
versions. An asset is v2 when it has ``acquisition.json`` and v1 otherwise.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pytz

PACIFIC = pytz.timezone("US/Pacific")
ACQUISITION_FILE = "acquisition.json"
DATA_DESCRIPTION_FILE = "data_description.json"
SUBJECT_FILE = "subject.json"
SESSION_FILE = "session.json"


@dataclass(frozen=True)
class SessionMetadata:
    """Fields the base NWB file needs, independent of schema version."""

    session_id: str
    session_start_time: datetime
    institution: Optional[str]
    subject_id: str
    species: str
    sex: str
    date_of_birth: datetime
    genotype: str
    strain: Optional[str]


def load_session_metadata(data_path: Path) -> SessionMetadata:
    """Read session and subject fields from the core files in data_path.

    Parameters
    ----------
    data_path : Path
        Asset root holding the core metadata files.

    Returns
    -------
    SessionMetadata
        Fields for the base NWB file.
    """
    data_path = Path(data_path)
    is_v2 = _is_v2(data_path)
    data_description = _load_json(data_path / DATA_DESCRIPTION_FILE)
    subject = _load_json(data_path / SUBJECT_FILE)
    if is_v2:
        acquisition = _load_json(data_path / ACQUISITION_FILE)
        session_start = acquisition["acquisition_start_time"]
        details = subject["subject_details"]
        strain = _name(details.get("strain"))
    else:
        session_start = data_description["creation_time"]
        details = subject
        strain = details.get("background_strain") or details.get(
            "breeding_group"
        )

    return SessionMetadata(
        session_id=data_description["name"],
        session_start_time=_parse_time(session_start),
        institution=_name(data_description["institution"]),
        subject_id=subject["subject_id"],
        species=_name(details["species"]),
        sex=details["sex"],
        date_of_birth=datetime.strptime(
            details["date_of_birth"], "%Y-%m-%d"
        ).replace(tzinfo=PACIFIC),
        genotype=details["genotype"],
        strain=strain,
    )


def _is_v2(data_path: Path) -> bool:
    """Return True for a v2 asset; raise if both v1 and v2 files exist."""
    has_v2 = (data_path / ACQUISITION_FILE).exists()
    if has_v2 and (data_path / SESSION_FILE).exists():
        raise ValueError(
            f"Both {ACQUISITION_FILE} and {SESSION_FILE} in {data_path}"
        )
    return has_v2


def _load_json(path: Path) -> dict[str, Any]:
    """Load a required metadata file."""
    if not path.exists():
        raise FileNotFoundError(f"No {path.name} found at {path}")
    with open(path, "r") as f:
        return json.load(f)


def _parse_time(value: str) -> datetime:
    """Parse an ISO 8601 timestamp; naive values are US/Pacific."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = PACIFIC.localize(parsed)
    return parsed


def _name(value: Any) -> Optional[str]:
    """Return the name of a schema object, or the value itself."""
    if isinstance(value, dict):
        return value.get("name")
    return value
