
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import joblib
from sensor import load_samples, simulate_sensor_reading


def generate_training_data(readings_per_sample=200, seed=42):
    """
    Generate simulated electronic nose training data.

    Each reading contains:
    - Eight sensor channel values
    - The corresponding smell category
    """

    samples = load_samples()

    records = []

    # Reproducible random number generator
    rng = __import__("numpy").random.default_rng(seed)

    for sample in samples:

        smell_label = sample["display_name"]

        print(f"Generating readings for: {smell_label}")

        for reading_number in range(readings_per_sample):

            sensor_values = simulate_sensor_reading(
                sample,
                rng=rng
            )

            record = {
                f"S{i+1}": sensor_values[i]
                for i in range(8)
            }

            record["smell"] = smell_label

            records.append(record)

    return pd.DataFrame(records)
def inspect_training_data(df):

    print("\n--- DATASET INFORMATION ---")
    print(df.info())

    print("\n--- MISSING VALUES ---")
    print(df.isnull().sum())

    print("\n--- SENSOR VALUE RANGES ---")
    print(df.iloc[:, :8].describe())

    print("\n--- CATEGORY DISTRIBUTION ---")
    print(df["smell"].value_counts())

    print("\n--- SENSOR VALUES WITHIN RANGE ---")
    print(
        df.iloc[:, :8].apply(
            lambda column: column.between(0, 1).all()
        )
    )


def train_random_forest(df):

    # Separate sensor features and target labels
    X = df[[f"S{i}" for i in range(1, 9)]]
    y = df["smell"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # Create Random Forest classifier
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    # Train model
    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    # Analyse feature importance
    print("\n--- SENSOR FEATURE IMPORTANCE ---")

    importance = model.feature_importances_

    for sensor, score in sorted(
        zip(X.columns, importance),
        key=lambda x: x[1],
        reverse=True
    ):
        print(f"{sensor}: {score:.4f}")

    # Generate predictions
    y_pred = model.predict(X_test)

    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)

    print("\n--- MODEL ACCURACY ---")
    print(f"Accuracy: {accuracy:.4f}")

    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred))

    print("\n--- CONFUSION MATRIX ---")
    print(confusion_matrix(y_test, y_pred))

    # Save model
    joblib.dump(model, "data/smell_classifier.pkl")

    print("\nModel saved to data/smell_classifier.pkl")

    return model

if __name__ == "__main__":

    df = generate_training_data(
        readings_per_sample=200,
        seed=42
    )
    inspect_training_data(df)
    model = train_random_forest(df)

    output_path = "data/sensor_training_data.csv"

    df.to_csv(output_path, index=False)

    print("\nDataset generated successfully!")
    print("Dataset shape:", df.shape)
    print("\nSamples per category:")
    print(df["smell"].value_counts())
    print("\nFirst five records:")
    print(df.head())
    print("\nSaved to:", output_path)
