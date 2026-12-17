"""Face detection, likeness scoring and the content check.

Runs inside FaceFusion's own virtualenv and uses FaceFusion's own models, so
every engine in FaceApp is gated by the same check FaceFusion applies to itself.
Usage: python vision_worker.py <facefusion-root>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _protocol import serve  # noqa: E402

FF_ROOT = os.path.abspath(sys.argv[1])
os.chdir(FF_ROOT)
sys.path.insert(0, FF_ROOT)
sys.argv = ["facefusion.py"]

import numpy  # noqa: E402
from facefusion import content_analyser, state_manager  # noqa: E402
from facefusion import face_classifier, face_detector, face_landmarker, face_recognizer  # noqa: E402
from facefusion.face_creator import get_many_faces  # noqa: E402
from facefusion.vision import read_image  # noqa: E402

for key, value in {
    "execution_device_ids": [0],
    "execution_providers": ["cuda"],
    "execution_thread_count": 4,
    "download_providers": ["github", "huggingface"],
    "video_memory_strategy": "strict",
    "face_detector_model": "yolo_face",
    "face_detector_size": "640x640",
    "face_detector_margin": [0, 0, 0, 0],
    "face_detector_angles": [0],
    "face_detector_score": 0.5,
    "face_landmarker_model": "2dfan4",
    "face_landmarker_score": 0.5,
    "log_level": "error",
}.items():
    state_manager.init_item(key, value)

for module in (content_analyser, face_detector, face_landmarker, face_recognizer, face_classifier):
    if not module.pre_check():
        raise SystemExit(f"{module.__name__} models are missing")


def describe(face):
    x1, y1, x2, y2 = (float(v) for v in face.bounding_box)
    left, right, nose = face.landmark_set["5/68"][:3]
    eyes = float(numpy.linalg.norm(right - left)) or 1.0
    # Signed horizontal offset of the nose from the eye midpoint: a cheap yaw.
    yaw = float((nose[0] - (left[0] + right[0]) / 2) / eyes)
    return {
        "box": [x1, y1, x2, y2],
        "score": float(face.score_set["detector"]),
        "yaw": yaw,
        "embedding": [float(v) for v in face.embedding_norm],
    }


def analyse(request, _emit):
    out = []
    for path in request["paths"]:
        frame = read_image(path)
        if frame is None:
            raise ValueError("could not read an image")
        faces = [describe(f) for f in get_many_faces([frame])] if request.get("faces", True) else []
        faces.sort(key=lambda f: f["box"][0])
        blocked = bool(content_analyser.analyse_frame(frame)) if request.get("check", True) else False
        out.append({"blocked": blocked, "faces": faces, "width": frame.shape[1], "height": frame.shape[0]})
    return out


serve({"analyse": analyse})
