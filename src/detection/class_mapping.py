"""Class mapping between VisDrone, COCO and AerialVision's unified vehicle categories.

Why this module exists
----------------------
Three different label spaces are in play and their integer IDs do NOT line up:

* VisDrone raw annotations (``*.txt`` in VisDrone2019-DET / -MOT) use IDs 0-11,
  where 0 = "ignored region" and 11 = "others".
* The YOLO-format VisDrone dataset (Ultralytics' ``VisDrone.yaml``) drops 0 and 11
  and shifts the rest down by one, giving IDs 0-9.
* COCO-pretrained YOLOv8 weights use the 80 COCO classes (car = 2, bus = 5 ...).
  COCO has no "van" or "tricycle" class.

So we never map by integer. We map by *class name*, read from whichever model is
loaded (``model.names``), into a small set of application categories.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

# --- Application categories -------------------------------------------------
# Motorised road vehicles only. Pedestrians, people and bicycles are excluded.
VEHICLE_CATEGORIES = ("car", "van", "truck", "bus", "motorcycle", "tricycle")

# --- VisDrone raw annotation IDs (DET and MOT txt files) ---------------------
VISDRONE_RAW_CLASSES: Dict[int, str] = {
    0: "ignored-region",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}

# --- Name -> application category ------------------------------------------
# Every name any supported model might emit. ``None`` means "not a vehicle".
NAME_TO_CATEGORY: Dict[str, Optional[str]] = {
    # shared / COCO names
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
    # VisDrone-specific names
    "van": "van",
    "motor": "motorcycle",
    "tricycle": "tricycle",
    "awning-tricycle": "tricycle",
    # explicitly NOT vehicles
    "pedestrian": None,
    "people": None,
    "person": None,
    "bicycle": None,
    "ignored-region": None,
    "others": None,
}

# VisDrone raw ID -> compact YOLO training ID for our vehicle-only dataset.
# Order follows VEHICLE_CATEGORIES so trained model.names == VEHICLE_CATEGORIES.
VISDRONE_RAW_TO_TRAIN_ID: Dict[int, int] = {
    4: VEHICLE_CATEGORIES.index("car"),
    5: VEHICLE_CATEGORIES.index("van"),
    6: VEHICLE_CATEGORIES.index("truck"),
    7: VEHICLE_CATEGORIES.index("tricycle"),
    8: VEHICLE_CATEGORIES.index("tricycle"),
    9: VEHICLE_CATEGORIES.index("bus"),
    10: VEHICLE_CATEGORIES.index("motorcycle"),
}


def name_to_category(name: str) -> Optional[str]:
    """Map a model class name to an application category (or None)."""
    return NAME_TO_CATEGORY.get(name.strip().lower())


def visdrone_raw_to_category(class_id: int) -> Optional[str]:
    """Map a VisDrone raw annotation class ID to an application category."""
    name = VISDRONE_RAW_CLASSES.get(int(class_id))
    return None if name is None else name_to_category(name)


def build_model_class_map(
    model_names: Dict[int, str] | Iterable[str],
    include: Optional[Iterable[str]] = None,
) -> Dict[int, str]:
    """Build ``{model_class_id: category}`` for a loaded detector.

    Only classes whose category is in ``include`` (default: all vehicle
    categories) are kept, so everything else is filtered out downstream.
    """
    if not isinstance(model_names, dict):
        model_names = dict(enumerate(model_names))
    allowed = set(include) if include is not None else set(VEHICLE_CATEGORIES)
    unknown = allowed - set(VEHICLE_CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown vehicle categories in config: {sorted(unknown)}")
    out: Dict[int, str] = {}
    for cid, name in model_names.items():
        cat = name_to_category(name)
        if cat is not None and cat in allowed:
            out[int(cid)] = cat
    return out
