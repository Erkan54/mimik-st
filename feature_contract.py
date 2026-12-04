"""Named float32 blendshape contract; no MediaPipe import is needed to test it."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

FEATURE_NAMES = (
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
    "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft",
    "noseSneerRight",
)
assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 52


@dataclass(frozen=True)
class QualityPolicy:
    border_margin: float = 0.01
    minimum_face_width_ratio: float = 0.18
    minimum_face_short_side_pixels: int = 40
    maximum_abs_yaw_degrees: float = 30.0
    maximum_abs_roll_degrees: float = 30.0
    maximum_secondary_to_primary_area: float = 0.25
    minimum_primary_center_coordinate: float = 0.1
    maximum_primary_center_coordinate: float = 0.9


def policy_dict(policy=QualityPolicy()):
    return asdict(policy)


def coefficients_to_vector(categories):
    """Match names, not list offsets; fail on incomplete or invalid model output."""
    values = {}
    for category in categories:
        name = category.category_name
        if name in values:
            raise ValueError(f"Duplicate blendshape name: {name}")
        score = float(category.score)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Invalid blendshape score for {name}: {score}")
        values[name] = score
    if set(values) != set(FEATURE_NAMES):
        missing = sorted(set(FEATURE_NAMES)-set(values))
        extra = sorted(set(values)-set(FEATURE_NAMES))
        raise ValueError(f"Blendshape schema mismatch: missing={missing}, extra={extra}")
    return np.array([values[name] for name in FEATURE_NAMES], dtype=np.float32)


def face_bounds(landmarks):
    if len(landmarks) != 478:
        raise ValueError(f"Expected 478 landmarks, got {len(landmarks)}")
    points = np.array([(p.x, p.y, p.z) for p in landmarks], dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite face landmark coordinates")
    return (float(points[:, 0].min()), float(points[:, 1].min()),
            float(points[:, 0].max()), float(points[:, 1].max()))


def rotation_angles(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 4x4 facial transformation matrix")
    r = matrix[:3, :3]
    if abs(float(np.linalg.det(r))) < 1e-8:
        raise ValueError("Singular face transformation")
    yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    return {"yaw_degrees": yaw, "roll_degrees": roll, "pitch_degrees": pitch}


def assess_result(result, image_width, image_height, policy=QualityPolicy()):
    """Select an unambiguous foreground face, then apply explicit geometry gates.

    Additional faces occupying at most 1/4 of the main face's landmark rectangle
    are treated as background. This selects by geometry, not person identity.
    Occlusion, expression labels and pitch suitability still require review.
    """
    landmarks = result.face_landmarks
    info = {"status": "rejected", "reasons": [], "warnings": [],
            "detected_face_count": len(landmarks), "selected_face_index": None}
    if not landmarks:
        info["reasons"].append("no_face")
        return info, None
    try:
        boxes = [face_bounds(face) for face in landmarks]
    except ValueError:
        info["reasons"].append("invalid_landmarks")
        return info, None
    area = lambda box: max(0.0, box[2]-box[0])*max(0.0, box[3]-box[1])
    indexes = sorted(range(len(boxes)), key=lambda i: (-area(boxes[i]), i))
    selected = indexes[0]
    left, top, right, bottom = boxes[selected]
    width_ratio, height_ratio = right-left, bottom-top
    info.update(selected_face_index=selected, face_left=left, face_top=top,
                face_right=right, face_bottom=bottom, face_width_ratio=width_ratio,
                face_width_pixels=width_ratio*image_width, face_height_pixels=height_ratio*image_height)
    if len(indexes) > 1:
        relative_area = area(boxes[indexes[1]])/max(area(boxes[selected]), 1e-10)
        info["secondary_to_primary_area"] = relative_area
        if relative_area > policy.maximum_secondary_to_primary_area:
            info["reasons"].append("multiple_ambiguous_faces")
        else:
            info["warnings"].append("small_background_face_ignored")
    center_x, center_y = (left+right)/2, (top+bottom)/2
    if not (policy.minimum_primary_center_coordinate <= center_x <= policy.maximum_primary_center_coordinate and
            policy.minimum_primary_center_coordinate <= center_y <= policy.maximum_primary_center_coordinate):
        info["reasons"].append("primary_face_off_center")
    if (left < policy.border_margin or top < policy.border_margin or
            right > 1-policy.border_margin or bottom > 1-policy.border_margin):
        info["reasons"].append("face_crosses_frame_margin")
    if width_ratio < policy.minimum_face_width_ratio or min(info["face_width_pixels"], info["face_height_pixels"]) < policy.minimum_face_short_side_pixels:
        info["reasons"].append("face_too_small")
    elif min(info["face_width_pixels"], info["face_height_pixels"]) < 64:
        info["warnings"].append("low_resolution_face")
    transforms = result.facial_transformation_matrixes
    if selected >= len(transforms):
        info["reasons"].append("missing_pose_matrix")
    else:
        try:
            angles = rotation_angles(transforms[selected])
            info.update(angles)
            if abs(angles["yaw_degrees"]) > policy.maximum_abs_yaw_degrees:
                info["reasons"].append("excessive_yaw")
            if abs(angles["roll_degrees"]) > policy.maximum_abs_roll_degrees:
                info["reasons"].append("excessive_roll")
        except ValueError:
            info["reasons"].append("invalid_pose_matrix")
    if selected >= len(result.face_blendshapes):
        info["reasons"].append("missing_blendshapes")
        return info, None
    # A changed output schema must stop the run, not silently reject a whole source.
    vector = coefficients_to_vector(result.face_blendshapes[selected])
    if not info["reasons"]:
        info["status"] = "accepted"
    return info, vector
