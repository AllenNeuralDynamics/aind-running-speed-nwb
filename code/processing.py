"""Processing record for the running speed step (aind-data-schema v2)."""

import json
from datetime import datetime
from pathlib import Path
from typing import Union

from aind_data_schema.components.identifiers import Code
from aind_data_schema.core.processing import (
    DataProcess,
    Processing,
    ProcessStage,
)
from aind_data_schema_models.process_names import ProcessName

CODE_URL = "https://github.com/AllenNeuralDynamics/aind-running-speed-nwb"
CODE_VERSION = "v17.0"
PROCESS_NAME = "Running speed NWB packaging"
PROCESSING_FILE_PREFIX = "running-speed-nwb"


def write_data_process(
    metadata: Union[dict, str],
    nwb_path: Union[str, Path],
    output_dir: Union[str, Path],
    start_time: datetime,
    end_time: datetime,
) -> None:
    """Write the step's Processing record to output_dir.

    Parameters
    ----------
    metadata : dict or str
        Step parameters, as a dict or JSON string.
    nwb_path : str or Path
        NWB file the step wrote; recorded by name.
    output_dir : str or Path
        Directory for the Processing file.
    start_time : datetime
        Step start.
    end_time : datetime
        Step end.
    """
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    data_process = DataProcess(
        process_type=ProcessName.OTHER,
        name=PROCESS_NAME,
        stage=ProcessStage.PROCESSING,
        experimenters=[],
        start_date_time=start_time.astimezone(),
        end_date_time=end_time.astimezone(),
        output_path=Path(nwb_path).name,
        code=Code(
            url=CODE_URL,
            version=CODE_VERSION,
            parameters=metadata,
        ),
    )
    processing = Processing(
        data_processes=[data_process],
        dependency_graph={PROCESS_NAME: []},
    )
    processing.write_standard_file(
        output_directory=Path(output_dir), prefix=PROCESSING_FILE_PREFIX
    )
