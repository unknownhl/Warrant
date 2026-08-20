# Warrant

## Requirements

- Python 3.11.14
- Git 2.25.1
- Complete, non-shallow Git repository histories
- An OpenAI API key

Create the validated Conda environment:

```bash
conda env create -f environment.yml
conda activate warrant
```

Alternatively, install `requirements.txt` in a Python environment.

Create a local credential file and set `OPENAI_API_KEY` in `.env`.

## Repositories

Download the required complete histories:

```bash
./scripts/fetch_repositories.sh kernel400
./scripts/fetch_repositories.sh crossrepo50
```

Set `REPO_ROOT` to use existing repositories.

## Run

Run the main experiments:

```bash
./scripts/run_warrant.sh full kernel400
./scripts/run_warrant.sh full crossrepo50
```

Each run writes per-sample predictions, `cra_summary.json`, and the independently scored `main_result.json` under `artifacts/<RUN_ID>/results/`.
