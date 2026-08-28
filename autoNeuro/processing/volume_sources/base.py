"""VolumeSource protocol ."""
from typing import Iterator, Protocol, Dict
import numpy as np


class VolumeSource(Protocol):
    def __iter__(self) -> Iterator[tuple[np.ndarray, Dict]]: ...
