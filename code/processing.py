"""Processing record for the running speed step (aind-data-schema v2)."""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Union

from aind_data_schema.components.identifiers import Code
from aind_data_schema.core.processing import DataProcess, ProcessStage
from aind_data_schema_models.process_names import ProcessName

CODE_URL = "https://github.com/AllenNeuralDynamics/aind-running-speed-nwb"
EXPERIMENTER = "AIND Scientific Computing"
DATA_PROCESS_FILE = "running-nwb-packaging_data_process.json"


def write_data_process(
    metadata: Union[dict, str],
    nwb_path: Union[str, Path],
    output_dir: Union[str, Path],
    start_time: datetime,
    end_time: datetime,
) -> None:
    """Write the step's DataProcess to output_dir.

    Parameters
    ----------
    metadata : dict or str
        Step parameters, as a dict or JSON string.
    nwb_path : str or Path
        NWB file the step wrote; recorded by name.
    output_dir : str or Path
        Directory for the DataProcess file.
    start_time : datetime
        Step start.
    end_time : datetime
        Step end.
    """
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    data_process = DataProcess(
        process_type=ProcessName.OTHER,
        stage=ProcessStage.PROCESSING,
        experimenters=[EXPERIMENTER],
        start_date_time=start_time.astimezone(),
        end_date_time=end_time.astimezone(),
        output_path=Path(nwb_path).name,
        code=Code(
            url=CODE_URL,
            version=os.getenv("VERSION") or None,
            parameters=metadata,
        ),
        notes="Bci behavior stimulus table",
    )
    with open(Path(output_dir) / DATA_PROCESS_FILE, "w") as f:
        f.write(data_process.model_dump_json(indent=4))
