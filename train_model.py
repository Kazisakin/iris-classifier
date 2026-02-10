import pickle
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


def load_data():
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names, iris.target_names


def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, target_names):
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print(classification_report(y_test, y_pred, target_names=target_names))
    return accuracy_score(y_test, y_pred)


def save_model(model, filename='model.pkl'):
    with open(filename, 'wb') as f:
        pickle.dump(model, f)


def main():
    X, y, feature_names, target_names = load_data()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test, target_names)
    
    scores = cross_val_score(model, X, y, cv=5)
    print(f"Cross-Validation: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    save_model(model)
    print("Model saved to model.pkl")


if __name__ == "__main__":
    main()