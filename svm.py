#!/usr/bin/env python3


import argparse
from joblib import dump, load

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score



def main():
    parser = argparse.ArgumentParser(description="SVM for malicious traffic detection.")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--train",
        action="store_true",
        help="Train a new SVM model from scratch.",
    )

    group.add_argument(
        "--load",
        type=str,
        help="Path to an existing .joblib SVM to load..",
    )

    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to CSV dataset.",
    )

    parser.add_argument(
        "--n-train",
        type=int,
        default=5000,
        help="Number of training samples to use when --train is set. Default: 5000",
    )

    parser.add_argument(
        "--model-path",
        type=str,
        default="svm.joblib",
        help="Where to save the trained model (when --train) or default path to load from. Default: svm.joblib",
    )

    parser.add_argument(
        "--kernel",
        type=str,
        default="rbf",
        choices=["rbf", "poly"],
        help="SVM kernel to use (default: rbf).",
    )

    parser.add_argument(
        "--degree",
        type=int,
        default=3,
        help="Degree for poly kernel (default: 3; ignored for rbf).",
    )

    args = parser.parse_args()

    df = pd.read_csv(args.data)
    X = df.drop(columns=["label"])
    X = X.select_dtypes(include="number")

    y = df["label"].astype(int)


    if args.train:
        print("\n[MODE] Training new SVM model")


        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            train_size=args.n_train,
            stratify=y,
            random_state=1337
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        svm = SVC(
            kernel=args.kernel,
            C=1.0,
            degree=args.degree,
            gamma="scale",
            probability=False,
        )

        svm.fit(X_train_scaled, y_train)

        y_pred = svm.predict(X_test_scaled)

        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("\nClassification report:")
        print(classification_report(y_test, y_pred, digits=4))

        artifact = {
            "scaler": scaler,
            "model": svm,
        }

        dump(artifact, args.model_path)

        print(f"\nSaved model to: {args.model_path}")
    else:
        model_path = args.load or args.model_path
        print(f"\n[MODE] Loading existing SVM model from: {model_path}")

        artifact = load(model_path)
        scaler = artifact["scaler"]
        svm = artifact["model"]

        X_scaled = scaler.transform(X)
        y_pred = svm.predict(X_scaled)

        acc = accuracy_score(y, y_pred)
        print(f"\nAccuracy on provided dataset: {acc:.4f}")
        print("\nClassification report:")
        print(classification_report(y, y_pred, digits=4))

if __name__ == "__main__":
    main()