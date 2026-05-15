"""Calibration board generation and RGB camera extrinsic calibration."""

from calibridge.pose import BoardSpec, PoseEstimate, estimate_pose_for_frame

__all__ = ["BoardSpec", "PoseEstimate", "estimate_pose_for_frame"]

__version__ = "0.1.0"
