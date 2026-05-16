"""Model definitions for RGB and RGBD experiments."""

from action_recognition.models.factory import build_model
from action_recognition.variants import SUPPORTED_VARIANTS

__all__ = ["SUPPORTED_VARIANTS", "build_model"]
