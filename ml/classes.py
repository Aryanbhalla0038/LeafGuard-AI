"""
LeafGuard AI — Disease Classes & Label Mapping
Maps 38 PlantVillage classes to human-readable names with metadata.
"""

# fmt: off
DISEASE_CLASSES = {
    0:  {"name": "Apple — Apple Scab",              "crop": "Apple",      "disease": "Apple Scab",              "is_healthy": False},
    1:  {"name": "Apple — Black Rot",               "crop": "Apple",      "disease": "Black Rot",               "is_healthy": False},
    2:  {"name": "Apple — Cedar Apple Rust",         "crop": "Apple",      "disease": "Cedar Apple Rust",        "is_healthy": False},
    3:  {"name": "Apple — Healthy",                  "crop": "Apple",      "disease": None,                      "is_healthy": True},
    4:  {"name": "Blueberry — Healthy",              "crop": "Blueberry",  "disease": None,                      "is_healthy": True},
    5:  {"name": "Cherry — Powdery Mildew",          "crop": "Cherry",     "disease": "Powdery Mildew",          "is_healthy": False},
    6:  {"name": "Cherry — Healthy",                 "crop": "Cherry",     "disease": None,                      "is_healthy": True},
    7:  {"name": "Corn — Cercospora Leaf Spot",      "crop": "Corn",       "disease": "Cercospora Leaf Spot",    "is_healthy": False},
    8:  {"name": "Corn — Common Rust",               "crop": "Corn",       "disease": "Common Rust",             "is_healthy": False},
    9:  {"name": "Corn — Northern Leaf Blight",      "crop": "Corn",       "disease": "Northern Leaf Blight",    "is_healthy": False},
    10: {"name": "Corn — Healthy",                   "crop": "Corn",       "disease": None,                      "is_healthy": True},
    11: {"name": "Grape — Black Rot",                "crop": "Grape",      "disease": "Black Rot",               "is_healthy": False},
    12: {"name": "Grape — Esca (Black Measles)",     "crop": "Grape",      "disease": "Esca (Black Measles)",    "is_healthy": False},
    13: {"name": "Grape — Leaf Blight",              "crop": "Grape",      "disease": "Leaf Blight",             "is_healthy": False},
    14: {"name": "Grape — Healthy",                  "crop": "Grape",      "disease": None,                      "is_healthy": True},
    15: {"name": "Orange — Huanglongbing (Citrus Greening)", "crop": "Orange", "disease": "Huanglongbing",       "is_healthy": False},
    16: {"name": "Peach — Bacterial Spot",           "crop": "Peach",      "disease": "Bacterial Spot",          "is_healthy": False},
    17: {"name": "Peach — Healthy",                  "crop": "Peach",      "disease": None,                      "is_healthy": True},
    18: {"name": "Pepper — Bacterial Spot",          "crop": "Pepper",     "disease": "Bacterial Spot",          "is_healthy": False},
    19: {"name": "Pepper — Healthy",                 "crop": "Pepper",     "disease": None,                      "is_healthy": True},
    20: {"name": "Potato — Early Blight",            "crop": "Potato",     "disease": "Early Blight",            "is_healthy": False},
    21: {"name": "Potato — Late Blight",             "crop": "Potato",     "disease": "Late Blight",             "is_healthy": False},
    22: {"name": "Potato — Healthy",                 "crop": "Potato",     "disease": None,                      "is_healthy": True},
    23: {"name": "Raspberry — Healthy",              "crop": "Raspberry",  "disease": None,                      "is_healthy": True},
    24: {"name": "Soybean — Healthy",                "crop": "Soybean",    "disease": None,                      "is_healthy": True},
    25: {"name": "Squash — Powdery Mildew",          "crop": "Squash",     "disease": "Powdery Mildew",          "is_healthy": False},
    26: {"name": "Strawberry — Leaf Scorch",         "crop": "Strawberry", "disease": "Leaf Scorch",             "is_healthy": False},
    27: {"name": "Strawberry — Healthy",             "crop": "Strawberry", "disease": None,                      "is_healthy": True},
    28: {"name": "Tomato — Bacterial Spot",          "crop": "Tomato",     "disease": "Bacterial Spot",          "is_healthy": False},
    29: {"name": "Tomato — Early Blight",            "crop": "Tomato",     "disease": "Early Blight",            "is_healthy": False},
    30: {"name": "Tomato — Late Blight",             "crop": "Tomato",     "disease": "Late Blight",             "is_healthy": False},
    31: {"name": "Tomato — Leaf Mold",               "crop": "Tomato",     "disease": "Leaf Mold",               "is_healthy": False},
    32: {"name": "Tomato — Septoria Leaf Spot",      "crop": "Tomato",     "disease": "Septoria Leaf Spot",      "is_healthy": False},
    33: {"name": "Tomato — Spider Mites",            "crop": "Tomato",     "disease": "Spider Mites",            "is_healthy": False},
    34: {"name": "Tomato — Target Spot",             "crop": "Tomato",     "disease": "Target Spot",             "is_healthy": False},
    35: {"name": "Tomato — Yellow Leaf Curl Virus",  "crop": "Tomato",     "disease": "Yellow Leaf Curl Virus",  "is_healthy": False},
    36: {"name": "Tomato — Mosaic Virus",            "crop": "Tomato",     "disease": "Mosaic Virus",            "is_healthy": False},
    37: {"name": "Tomato — Healthy",                 "crop": "Tomato",     "disease": None,                      "is_healthy": True},
}
# fmt: on

NUM_CLASSES = len(DISEASE_CLASSES)
CROP_NAMES = sorted(set(d["crop"] for d in DISEASE_CLASSES.values()))
DISEASE_NAMES = sorted(set(d["disease"] for d in DISEASE_CLASSES.values() if d["disease"]))

def get_class_name(idx: int) -> str:
    """Get the human-readable name for a class index."""
    return DISEASE_CLASSES.get(idx, {}).get("name", f"Unknown ({idx})")

def get_crop(idx: int) -> str:
    """Get the crop name for a class index."""
    return DISEASE_CLASSES.get(idx, {}).get("crop", "Unknown")

def is_healthy(idx: int) -> bool:
    """Check if the class index represents a healthy plant."""
    return DISEASE_CLASSES.get(idx, {}).get("is_healthy", False)
