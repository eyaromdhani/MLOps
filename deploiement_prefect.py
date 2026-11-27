"""Deploiement Prefect : lance les flows de facon planifiee.

Terminal 1 : prefect server start
Terminal 2 : prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
             python deploiement_prefect.py
Terminal 3 : prefect deployment ls
             prefect deployment run 'all/ml-pipeline-all'
"""

from prefect import serve

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    train_flow,
)

if __name__ == "__main__":
    serve(
        # Tous les jours a 02:00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["mlops", "full-pipeline"],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train",
            tags=["mlops", "training"],
        ),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate",
            tags=["mlops", "evaluation"],
        ),
        code_flow.to_deployment(
            name="ml-pipeline-code",
            tags=["mlops", "code-quality"],
        ),
        install_flow.to_deployment(
            name="ml-pipeline-install",
            tags=["mlops", "setup"],
        ),
    )
