"""Base NWB file for an asset, built from its session metadata."""

import uuid

import pynwb
from pynwb.file import Subject

from core_metadata import SessionMetadata


def create_base_nwb_file(session: SessionMetadata) -> pynwb.NWBFile:
    """Create the base NWB file for a session.

    Parameters
    ----------
    session : SessionMetadata
        Session and subject fields read from the asset.

    Returns
    -------
    pynwb.NWBFile
        NWB file holding the session and subject, with no data.
    """
    age_days = (session.session_start_time - session.date_of_birth).days
    return pynwb.NWBFile(
        session_description="Base NWB file generated with subject metadata",
        identifier=str(uuid.uuid4()),
        session_start_time=session.session_start_time,
        institution=session.institution,
        subject=Subject(
            subject_id=session.subject_id,
            species=session.species,
            sex=session.sex[0].upper(),
            date_of_birth=session.date_of_birth,
            age=f"P{age_days}D",
            genotype=session.genotype,
            description=None,
            strain=session.strain,
        ),
        session_id=session.session_id,
    )
