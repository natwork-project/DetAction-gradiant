"""Detector de jamming por PRB — paquete autónomo de inferencia."""
from .config import DetectorConfig, FragmentStats, ModelParams
from .detector import DetectionResult, JammingDetector

__all__ = ["DetectorConfig", "FragmentStats", "ModelParams",
           "JammingDetector", "DetectionResult"]
__version__ = "0.1.0"
