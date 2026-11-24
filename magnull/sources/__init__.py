"""Signal sources behind one interface: simulator, recorded file, RTL-SDR."""

from magnull.sources.base import SignalSource, SourceError, SourceUnavailable, TuningLimits

__all__ = ["SignalSource", "SourceError", "SourceUnavailable", "TuningLimits"]
