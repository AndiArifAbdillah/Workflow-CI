# Workflow-CI — Andi Arif Abdillah

Repository CI (Continuous Integration) untuk re-training model **Telco Customer
Churn** menggunakan **MLflow Project** + **GitHub Actions**, kemudian mem-build
Docker image dan mem-push-nya ke **Docker Hub** (Kriteria 3 — Advanced).

## Struktur
```
Workflow-CI
├── .github/workflows/ci.yml          # workflow CI GitHub Actions
└── MLProject/
    ├── MLProject                     # definisi MLflow Project
    ├── conda.yaml                    # environment
    ├── modelling.py                  # entry point training
    ├── telco_churn_preprocessing.csv # dataset siap latih
    └── DockerHub.txt                 # tautan image Docker Hub
```

## Alur CI (`ci.yml`)
1. `actions/checkout@v3`
2. Set up Python 3.12.7
3. Check Env
4. Install dependencies
5. **Run mlflow project** — `mlflow run MLProject --env-manager=local`
6. **Get latest MLflow run_id**
7. Install Python dependencies
8. **Upload to GitHub** — artefak model (`mlruns/`) diunggah sebagai artifact
9. **Build Docker Model** — `mlflow models build-docker`
10. **Log in to Docker Hub**
11. **Tag Docker Image**
12. **Push Docker Image**

## Secrets yang diperlukan (Settings → Secrets and variables → Actions)
| Secret | Keterangan |
|--------|------------|
| `DOCKERHUB_USERNAME` | username Docker Hub |
| `DOCKERHUB_TOKEN`    | access token Docker Hub |

## Menjalankan MLflow Project secara lokal
```bash
cd Workflow-CI
mlflow run MLProject --experiment-name "Telco Churn CI" --env-manager=local
```
