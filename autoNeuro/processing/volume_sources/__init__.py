"""Volume sources (keyed registry).

Every volume source implements the `VolumeSource` protocol (yield `(volume,
meta)` per TR) and is registered here under the name used by the
`volume_source` config key. Adding a source: implement the protocol, add it to
`VOLUME_SOURCE_REGISTRY` (and `__all__`), select via
`Config(volume_source="<name>", volume_source_kwargs={...})`.
"""
from .base import VolumeSource
from .offline import OfflineVolumeSource
from .directory_watcher import DirectoryWatcherSource
from .bids_replay import BIDSReplaySource
from .nitorch_source import NitorchVolumeSource
from .gadgetron_source import GadgetronVolumeSource

VOLUME_SOURCE_REGISTRY = {
    "offline": OfflineVolumeSource,
    "directory_watcher": DirectoryWatcherSource,
    "bids_replay": BIDSReplaySource,
    "nitorch": NitorchVolumeSource,
    "gadgetron": GadgetronVolumeSource,
}


def get_volume_source(name, **kwargs):
    if name not in VOLUME_SOURCE_REGISTRY:
        raise ValueError(f"Unknown volume source: {name}. Available: {list(VOLUME_SOURCE_REGISTRY)}")
    return VOLUME_SOURCE_REGISTRY[name](**kwargs)


__all__ = ["VolumeSource", "OfflineVolumeSource", "DirectoryWatcherSource", "BIDSReplaySource",
           "NitorchVolumeSource", "GadgetronVolumeSource", "VOLUME_SOURCE_REGISTRY", "get_volume_source"]
