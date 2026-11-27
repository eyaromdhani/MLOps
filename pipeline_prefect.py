"""Pipeline Prefect - Atelier 3 MLOps.

Usage :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install

NOTE : adapte les imports ci-dessous aux noms reels des fonctions de ton
model_pipeline.py / main.py (prepare_data, train_model, save_model,
load_model, evaluate_model).
"""

import argparse
import subprocess  # nosec B404
import sys

from prefect import flow, task

# Seuls ces fichiers sont analyses (qualite / securite) pour aller vite
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]

# Fichiers de modele
MODEL_PATH = "classifier.joblib"


def run_cmd(cmd):
    """Execute une commande shell et leve une erreur si elle echoue."""
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Commande echouee : {' '.join(cmd)}")
    return result.stdout


# ---------------------------------------------------------------------------
# TASKS : environnement et suivi du code
# ---------------------------------------------------------------------------
@task(name="Installer les dependances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="Qualite du code (flake8)")
def check_quality():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=100", *FILES])


@task(name="Securite du code (bandit)")
def check_security():
    run_cmd([sys.executable, "-m", "bandit", "-q", *FILES])


@task(name="Tests unitaires (pytest)")
def run_unit_tests():
    run_cmd([sys.executable, "-m", "pytest", "-v", "test_model_pipeline.py"])


# ---------------------------------------------------------------------------
# TASKS : data / modele
# ---------------------------------------------------------------------------
@task(name="Preparation des donnees")
def prepare_data_task():
    from model_pipeline import prepare_data

    return prepare_data("Churn_Modelling.csv")


@task(name="Entrainement du modele")
def train_model_task(data):
    from model_pipeline import train_model

    X_train, X_test, y_train, y_test = data
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modele")
def save_model_task(model):
    from model_pipeline import save_model

    save_model(model, MODEL_PATH)
    return MODEL_PATH


@task(name="Charger le modele")
def load_model_task():
    from model_pipeline import load_model

    return load_model(MODEL_PATH)


@task(name="Evaluer le modele")
def evaluate_model_task(model, data):
    from model_pipeline import evaluate_model

    X_train, X_test, y_train, y_test = data
    return evaluate_model(model, X_test, y_test)


# ---------------------------------------------------------------------------
# FLOWS
# ---------------------------------------------------------------------------
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    data = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, data)


@flow(name="all")
def all_flow():
    # Etapes code (apres l'installation des dependances)
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()
    # Etapes data / modele : 2-3-4 et 6
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)
    return evaluate_model_task(model, data)


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,  # alias
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
