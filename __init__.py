"""ECG simulator module for the ultrasound–ECG experimental platform.

Pure computation and data export:
    from ecg_simulator import ECGParams, generate_ecg, export_data

Embeddable Tkinter panel (no top-level window is opened on import):
    from ecg_simulator.ecg_gui import ECGGeneratorFrame
    panel = ECGGeneratorFrame(parent, output_dir=..., on_generated=callback)
"""

from .ecgsyn import (
    ECGParams, GENERATOR_VERSION, export_data, generate_ecg, generate_ecg_with_rr, validate_parameters,
)

# Keep optional paired functionality lazy: importing the ECG core should not pull in
# SciPy or preload ``echo_sync`` (the latter also keeps ``python -m ...echo_sync`` clean).
_PAIRED_EXPORTS = {
    "PAIRED_VERSION", "PairedRecording", "PairingParams", "export_paired_recording",
    "load_echo_clip", "load_and_pair", "pair_echo_ecg",
}
_MOTION_EXPORTS = {
    "MOTION_PAIRING_VERSION", "MotionPairParams", "MotionPhaseData", "MotionDrivenRecording",
    "extract_motion_phase", "pair_motion_to_ecg", "export_motion_recording", "load_and_pair_motion",
}
_DATABASE_EXPORTS = {
    "DATABASE_SCHEMA", "DATABASE_VERSION", "discover_sequences", "build_database", "verify_database",
}

__all__ = [
    "ECGParams", "GENERATOR_VERSION", "generate_ecg", "generate_ecg_with_rr", "export_data", "validate_parameters",
    "PAIRED_VERSION", "PairingParams", "PairedRecording", "load_echo_clip", "pair_echo_ecg",
    "load_and_pair", "export_paired_recording",
    "MOTION_PAIRING_VERSION", "MotionPairParams", "MotionPhaseData", "MotionDrivenRecording",
    "extract_motion_phase", "pair_motion_to_ecg", "export_motion_recording", "load_and_pair_motion",
    "DATABASE_SCHEMA", "DATABASE_VERSION", "discover_sequences", "build_database", "verify_database",
]
__version__ = "1.6.0"


def __getattr__(name):
    if name in _PAIRED_EXPORTS:
        from importlib import import_module
        module = import_module(".echo_sync", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _MOTION_EXPORTS:
        from importlib import import_module
        module = import_module(".motion_pairing", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _DATABASE_EXPORTS:
        from importlib import import_module
        module = import_module(".motion_database", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
