# Warrant

This repository contains the minimal runnable artifact for the Warrant main
experiments: two fixed datasets, the method pipeline, runtime checks, and
environment specifications. Dataset construction and cleaning code are not
included.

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

Alternatively, install `requirements.txt` in a Python 3.11.14 environment.

Create a local credential file and set `OPENAI_API_KEY`:

```bash
cp .env .env.local
```

Local credentials, downloaded repositories, and generated artifacts are
ignored by Git and must not be committed.

## Repositories

Download the required complete histories:

```bash
./scripts/fetch_repositories.sh kernel400
./scripts/fetch_repositories.sh crossrepo50
```

Set `REPO_ROOT` to use existing repositories. Shallow clones are rejected.

## Run

Run the main experiments:

```bash
./scripts/run_warrant.sh full kernel400
./scripts/run_warrant.sh full crossrepo50
```

Each run writes per-sample predictions, `cra_summary.json`, and the independently
scored `main_result.json` under `artifacts/<RUN_ID>/results/`.

The reference Exact@1 results are `369/400` for Kernel400 and `40/50` for
CrossRepo50. They are comparison values rather than pass/fail conditions.

## Fixed configuration

The pipeline performs P1-P4 retrieval, weighted RRF with V-SZZ and commit-subject
signals, Top-6 shortlisting, verification at depth 16 with extension to 24, and
up to five order-invariant OIDA duels. The original three LLM system prompts are
retained.

The API base URL is fixed to the official OpenAI endpoint
`https://api.openai.com/v1`; the requested model handle is fixed to `gpt-5.5`.
The main runner rejects provider, endpoint, model, and method overrides.

Recall consumes only sample identity, repository, fix commit, and language.
Selection does not receive dataset labels; the separate scorer reads
`bug_commit_hash` only after prediction completes.
