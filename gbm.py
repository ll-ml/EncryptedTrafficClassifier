#!/usr/bin/env python3

import argparse
from joblib import dump, load

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from lightgbm import LGBMClassifier


def main():
    parser = argparse.ArgumentParser(
        description="LightGBM for malicious traffic detection."
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--train",
        action="store_true",
        help="Train a new LightGBM model from scratch.",
    )
    group.add_argument(
        "--load",
        type=str,
        help="Path to an existing .joblib LightGBM model to load.",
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
        default="lgbm.joblib",
        help="Where to save the trained model (when --train)",
    )

    parser.add_argument(
        "--num-leaves",
        type=int,
        default=31,
        help="LightGBM num_leaves (default: 31).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=200,
        help="Number of boosting iterations / trees (default: 200).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.1,
        help="Learning rate (default: 0.1).",
    )

    args = parser.parse_args()

    df = pd.read_csv(args.data)


    X = df.drop(columns=["label"])
    X = X.select_dtypes(include="number")

    y = df["label"].astype(int)

    if args.train:
        print("\n[MODE] Training new LightGBM model")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            train_size=args.n_train,
            stratify=y,
            random_state=1337,
        )

        print(f"Training on {X_train.shape[0]} samples, testing on {X_test.shape[0]} samples")


        lgbm = LGBMClassifier(
            objective="binary",
            num_leaves=args.num_leaves,
            learning_rate=args.learning_rate,
            n_estimators=args.n_estimators,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=1337,
            n_jobs=-1,
        )

        lgbm.fit(X_train, y_train)

        y_pred = lgbm.predict(X_test)

        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("\nClassification report:")
        print(classification_report(y_test, y_pred, digits=4))

        dump(lgbm, args.model_path)
        print(f"\nSaved LightGBM model to: {args.model_path}")

    else:
        model_path = args.load or args.model_path
        print(f"\n[MODE] Loading existing LightGBM model from: {model_path}")

        lgbm = load(model_path)

        y_pred = lgbm.predict(X)

        acc = accuracy_score(y, y_pred)
        print(f"\nAccuracy on provided dataset: {acc:.4f}")
        print("\nClassification report:")
        print(classification_report(y, y_pred, digits=4))


if __name__ == "__main__":
    main()
