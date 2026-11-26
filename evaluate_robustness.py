
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sensor import load_samples, simulate_sensor_reading


def evaluate_condition(
    model,
    samples,
    condition_name,
    humidity_range,
    noise_scale,
    readings_per_sample=100,
    seed=42
):

    rng = np.random.default_rng(seed)

    X_test = []
    y_test = []

    for sample in samples:

        for _ in range(readings_per_sample):

            reading = simulate_sensor_reading(
                sample,
                rng=rng,
                humidity_range=humidity_range,
                noise_scale=noise_scale
            )

            X_test.append(reading)
            y_test.append(sample["display_name"])

    X_test = pd.DataFrame(
        X_test,
        columns=[f"S{i}" for i in range(1, 9)]
    )

    y_test = np.array(y_test)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\n--- {condition_name} ---")
    print(f"Humidity range: {humidity_range}")
    print(f"Noise scale: {noise_scale}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification report:")
    print(classification_report(y_test, predictions))

    print("Confusion matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    ))

    return accuracy


if __name__ == "__main__":

    model = joblib.load("data/smell_classifier.pkl")
    samples = load_samples()

    print("Loaded trained Random Forest model.")
    print("Categories:", model.classes_)

    conditions = [
        {
            "name": "Normal Conditions",
            "humidity": (30, 80),
            "noise": 0.015
        },
        {
            "name": "High Humidity",
            "humidity": (80, 95),
            "noise": 0.015
        },
        {
            "name": "High Noise",
            "humidity": (30, 80),
            "noise": 0.040
        },
        {
            "name": "Combined Stress",
            "humidity": (80, 95),
            "noise": 0.040
        }
    ]

    results = []

    for condition in conditions:

        accuracy = evaluate_condition(
            model=model,
            samples=samples,
            condition_name=condition["name"],
            humidity_range=condition["humidity"],
            noise_scale=condition["noise"]
        )

        results.append({
            "Condition": condition["name"],
            "Accuracy": accuracy
        })

    print("\n--- ROBUSTNESS SUMMARY ---")

    for result in results:
        print(
            f"{result['Condition']}: "
            f"{result['Accuracy']:.4f}"
        )
