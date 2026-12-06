.PHONY: setup data parser test test-all lint fmt train evaluate baselines report serve docker bootstrap

setup:            ## Install everything needed for development
	uv sync --extra serve --extra train --extra lambda --extra parser
	uv run pre-commit install

data:             ## Download the SST trees
	uv run rntn download-data

parser:           ## Download the Stanza English models
	uv run rntn download-parser

test:             ## Fast tests
	uv run pytest

test-all: data    ## Everything, including parity with the 2019 model and a short training run
	uv run pytest --runslow

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

fmt:
	uv run ruff format .
	uv run ruff check --fix .
	terraform fmt -recursive infra

train: data       ## Retrain the RNTN (about 5 minutes on a laptop CPU)
	uv run rntn train --class-weight-power 0.5 --out models/rntn-retrained.npz

evaluate: data    ## Score the served model and the 2019 model on the test set
	uv run rntn evaluate -m models/rntn.npz --name rntn --notes "Retrained in PyTorch, served with NumPy"
	uv run rntn evaluate -m models/rntn-2019.npz --name rntn-2019 --notes "Original 2019 TF1 weights, converted"

baselines: data   ## Naive Bayes baseline (the transformer runs in GitHub Actions)
	uv run rntn baseline-nb

report:           ## Rebuild the README results table
	uv run rntn report

serve:            ## API + demo page on http://127.0.0.1:8000
	uv run rntn serve --reload

docker:           ## Same, in the production image
	docker compose up --build

bootstrap:        ## One-time AWS setup (state bucket + GitHub OIDC role), with your own credentials
	terraform -chdir=infra/bootstrap init
	terraform -chdir=infra/bootstrap apply
	@echo "Now run: terraform -chdir=infra/bootstrap output -raw github_variables"
