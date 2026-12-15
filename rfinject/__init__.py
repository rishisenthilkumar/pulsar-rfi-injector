"""rfinject: realistic RFI and instrument effects for folded pulsar archives, with exact ground truth."""
from .inject import channel_sigma, inject_into, load_any, write_archive_copy  # noqa: F401
from .rfi import GROUPS, PRESETS  # noqa: F401

__version__ = "0.1.0"
