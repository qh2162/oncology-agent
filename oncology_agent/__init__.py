"""Oncology imaging prognostic-covariate Agent (research demo).

Gemini function-calling brain + deterministic tools: DICOM radiomics
extraction, ridge-Cox risk scoring, cohort percentiles, structured report.
Public TCIA NSCLC-Radiomics data; not a clinical tool.
"""
from .agent import OncologyAgent
from .config import Paths

__all__ = ["OncologyAgent", "Paths"]
