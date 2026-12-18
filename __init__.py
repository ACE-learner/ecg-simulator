"""ECG simulator module for the ultrasound–ECG experimental platform.

Pure computation and data export:
    from ecg_simulator import ECGParams, generate_ecg, export_data

Embeddable Tkinter panel (no top-level window is opened on import):
    from ecg_simulator.ecg_gui import ECGGeneratorFrame
    panel = ECGGeneratorFrame(parent, output_dir=..., on_generated=callback)
"""

from .ecgsyn import ECGParams, GENERATOR_VERSION, export_data, generate_ecg, validate_parameters

__all__ = ["ECGParams", "GENERATOR_VERSION", "generate_ecg", "export_data", "validate_parameters"]
__version__ = "1.2.0"
