
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sensor import load_samples, simulate_sensor_reading


def create_varied_mixture(sample, rng, concentration=50):

    # Get the original molecule proportions
    original_weights = np.array([
        molecule["simulation_weight"]
        for molecule in sample["molecules"]
    ], dtype=float)

    # Generate new proportions around the original weights
    alpha = original_weights * concentration
    new_weights = rng.dirichlet(alpha)

    # Create a new sample without modifying the original
    varied_sample = {
        **sample,
        "molecules": [
            {
                **molecule,
                "simulation_weight": float(new_weight)
            }
            for molecule, new_weight in zip(
                sample["molecules"],
                new_weights
            )
        ]
    }

    return varied_sample


def evaluate_unseen_mixtures(
    model,
    samples,
    mixtures_per_sample=100,
    seed=42
):

    rng = np.random.default_rng(seed)

    X_test = []
    y_test = []

    for sample in samples:

        smell_label = sample["display_name"]

        print(f"Generating new mixtures for: {smell_label}")

        for _ in range(mixtures_per_sample):

            # Create a new molecular composition
            varied_sample = create_varied_mixture(
                sample,
                rng
            )

            # Simulate its sensor reading
            reading = simulate_sensor_reading(
                varied_sample,
                rng=rng,
                humidity_range=(30, 80),
                noise_scale=0.015
            )

            X_test.append(reading)
            y_test.append(smell_label)

    # Preserve feature names used during model training
    X_test = pd.DataFrame(
        X_test,
        columns=[f"S{i}" for i in range(1, 9)]
    )

    y_test = np.array(y_test)

    # Predict using the existing trained model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n--- UNSEEN MIXTURE RESULTS ---")
    print(f"Total test mixtures: {len(y_test)}")
    print(f"Correct predictions: {(predictions == y_test).sum()}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, predictions))

    print("\n--- CONFUSION MATRIX ---")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    ))

    return accuracy


if __name__ == "__main__":

    print("Loading existing Random Forest model...")

    model = joblib.load("data/smell_classifier.pkl")

    samples = load_samples()

    print("Model loaded successfully.")
    print("Categories:", model.classes_)

    accuracy = evaluate_unseen_mixtures(
        model,
        samples,
        mixtures_per_sample=100,
        seed=42
    )

    print("\nUnseen mixture experiment completed.")
