"""GIAnT-Python: registration, band extraction and a chainable Pipeline.

register_multiroi registers SLAP2 raster recordings
(MultiRoiRegistrationParams). Use BandSiloParams for science,
ExecutionOptions for run policy and AnnotationOptions for ROI/GUI
policy. extract_sources defaults to the
implemented SLAP2 band workflow; explicitly requested unsupported modes raise.
Public exports are lazy: importing GIAnT does not load acquisition or GUI
toolkits. Summary arrays are currently eager, not disk-backed.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _installed_version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import (
        AnnotationOptions,
        BandSiloParams,
        ExecutionOptions,
        ExperimentSummary,
        FrameInfo,
        MultiRoiRegistrationParams,
        PathSummary,
        TrialTable,
        resolve_band_options,
        resolve_registration_options,
    )
    from .pipeline import (
        Pipeline,
        annotate_rois,
        extract_band_sources,
        extract_sources,
        register_multiroi,
    )

try:
    # The version is set once, in pyproject.toml; saved results record this same value.
    __version__ = _installed_version("giant-python")
except PackageNotFoundError:  # a source tree that was never installed
    __version__ = "0+unknown"

_MODEL_EXPORTS = {
    "AnnotationOptions",
    "BandSiloParams",
    "ExecutionOptions",
    "ExperimentSummary",
    "FrameInfo",
    "MultiRoiRegistrationParams",
    "PathSummary",
    "TrialTable",
    "resolve_band_options",
    "resolve_registration_options",
}
_PIPELINE_EXPORTS = {
    "Pipeline",
    "annotate_rois",
    "extract_band_sources",
    "extract_sources",
    "register_multiroi",
}


def __getattr__(name: str) -> object:
    """Load a public model or workflow export on first access.

    Parameters
    ----------
    name : str
        Name of the public export to load.

    Returns
    -------
    object
        The requested model or workflow export, cached in the module globals.

    Raises
    ------
    AttributeError
        If name is not a public model or workflow export.
    """
    if name in _MODEL_EXPORTS:
        module = import_module(".models", __name__)
    elif name in _PIPELINE_EXPORTS:
        module = import_module(".pipeline", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy public exports in interactive completion.

    Returns
    -------
    list[str]
        Sorted module attribute names, including the lazy public exports.
    """
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AnnotationOptions",
    "BandSiloParams",
    "ExecutionOptions",
    "ExperimentSummary",
    "FrameInfo",
    "MultiRoiRegistrationParams",
    "PathSummary",
    "Pipeline",
    "TrialTable",
    "annotate_rois",
    "extract_band_sources",
    "extract_sources",
    "register_multiroi",
    "resolve_band_options",
    "resolve_registration_options",
]
