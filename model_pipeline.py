"""
model_pipeline.py
-----------------
Pipeline ML modulaire pour la prédiction du churn bancaire
(modularisation du notebook customer_churn.ipynb).

Fonctions :
    prepare_data()   -> charger + prétraiter + découper les données
    train_model()    -> entraîner un RandomForest
    evaluate_model() -> accuracy, rapport de classification, matrice de confusion
    save_model()     -> sauvegarder le modèle (joblib)
    load_model()     -> recharger un modèle sauvegardé
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge le CSV, le nettoie et le découpe en train/test.

    Étapes (issues du notebook) :
        - lecture du CSV, vérification des valeurs manquantes
        - suppression des doublons éventuels
        - encodage de 'Gender' (LabelEncoder)
        - suppression des colonnes inutiles (RowNumber, CustomerId, Surname, Geography)
        - séparation features / cible puis train_test_split

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test (0 < test_size < 1).
        random_state (int): graine pour la reproductibilité.

    Returns:
        tuple: (x_train, x_test, y_train, y_test)
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path)

    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' absente du fichier.")

    # Nettoyage
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        print(f"[prepare_data] {n_missing} valeurs manquantes -> lignes supprimées")
        df = df.dropna()
    df = df.drop_duplicates()

    # Encodage
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # Features / cible
    df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")
    x = df.drop(columns=[TARGET])
    y = df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )
    print(f"[prepare_data] train={x_train.shape}, test={x_test.shape}")
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier.

    Args:
        x_train (DataFrame): features d'entraînement.
        y_train (Series): cible d'entraînement.
        n_estimators (int): nombre d'arbres.
        random_state (int): graine.

    Returns:
        RandomForestClassifier: modèle entraîné.
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    print("[train_model] modèle entraîné")
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test.

    Args:
        model: modèle scikit-learn entraîné.
        x_test (DataFrame): features de test.
        y_test (Series): cible de test.

    Returns:
        dict: {'accuracy', 'confusion_matrix', 'report'}
    """
    y_pred = model.predict(x_test)
    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
    }
    print(f"[evaluate_model] Accuracy : {results['accuracy'] * 100:.2f} %")
    print("Matrice de confusion :\n", results["confusion_matrix"])
    print(results["report"])
    return results


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    print(f"[save_model] modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Modèle introuvable : {path} (lancez d'abord --train)")
    model = joblib.load(path)
    print(f"[load_model] modèle chargé : {path}")
    return model
