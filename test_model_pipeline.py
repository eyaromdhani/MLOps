"""Exemple de test unitaire."""

import os


def test_project_files_exist():
    for f in ["model_pipeline.py", "main.py", "pipeline_prefect.py"]:
        assert os.path.exists(f), f"{f} est manquant"


def test_pipeline_functions_exist():
    import model_pipeline

    assert callable(model_pipeline.prepare_data)
