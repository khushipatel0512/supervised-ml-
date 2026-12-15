"""Load the saved fest_model.json and predict attendance for 3 sample students."""

import json
from pathlib import Path


def load_saved_model(model_path="fest_model.json"):
    """Load model parameters from JSON."""
    path = Path(model_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_student(model_cfg, student):
    """Predict 1 (attended) or 0 (not attended) using the saved threshold model."""
    value = float(student[model_cfg["feature"]])
    threshold = float(model_cfg["threshold"])
    direction = model_cfg["direction"]

    if direction == "<=":
        return 1 if value <= threshold else 0
    return 1 if value >= threshold else 0


def main():
    model_cfg = load_saved_model()
    students = [
        {"hostel_distance_km": 2, "reg_days_before": 3},
        {"hostel_distance_km": 7, "reg_days_before": 10},
        {"hostel_distance_km": 12, "reg_days_before": 25},
    ]

    print(
        f"Loaded model: {model_cfg['feature']} {model_cfg['direction']} {model_cfg['threshold']:.2f} "
        f"(test accuracy: {model_cfg['test_accuracy']:.2%})\n"
    )
    for i, student in enumerate(students, start=1):
        pred = predict_student(model_cfg, student)
        label = "Attended (1)" if pred == 1 else "Did Not Attend (0)"
        print(
            f"Student {i}: ({student['hostel_distance_km']} km, {student['reg_days_before']} days) "
            f"-> {label}"
        )


if __name__ == "__main__":
    main()
