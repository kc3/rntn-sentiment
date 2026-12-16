# RNTN Sentiment

[![CI](https://github.com/kc3/rntn-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/kc3/rntn-sentiment/actions/workflows/ci.yml)
[![Deploy](https://github.com/kc3/rntn-sentiment/actions/workflows/deploy.yml/badge.svg)](https://github.com/kc3/rntn-sentiment/actions/workflows/deploy.yml)

Fine-grained (5-class) sentiment analysis with a **Recursive Neural Tensor Network**
([Socher et al., 2013](https://nlp.stanford.edu/~socherr/EMNLP2013_RNTN.pdf)), trained on the
Stanford Sentiment Treebank. The network composes word vectors bottom-up through a sentence's
parse tree, so it predicts sentiment for **every phrase**, not just the whole sentence, and it
can see negation flip *"good"* into *"not good"*.

**Live demo: https://d2nukg0ispry6u.cloudfront.net**. It parses your text, runs the model, and
draws the tree with each node colored by its predicted sentiment.

![Demo: "This film is not good." The model rates "good" positive (3), but "not good" and the whole sentence negative (1).](docs/demo-negation.png)

*"good" on its own is positive (3); the tensor composition with "not" flips the phrase, and the
sentence, to negative (1).*

This is a 2026 rebuild of my 2019 Springboard capstone
([original code](https://github.com/kc3/Springboard/tree/v0-springboard-2019/capstone_1)). See
[What changed since 2019](#what-changed-since-2019).

## Results

SST-5 test set. *Root* = one prediction per sentence (2,210). *All nodes* = every labeled
phrase in every test tree (82,600).

<!-- results:start -->
| Model | Root acc. | Root macro-F1 | All-nodes acc. | All-nodes weighted-F1 | Notes |
|---|---:|---:|---:|---:|---|
| transformer-distilbert-base-uncased | 0.532 | 0.517 | 0.810 | 0.808 | 2 epochs on 60,000 train phrases, CPU |
| rntn | 0.443 | 0.423 | 0.785 | 0.783 | Retrained 2026 (PyTorch), served with NumPy; seed 13, best of 2 seeds on dev |
| naive-bayes | 0.377 | 0.364 | 0.739 | 0.700 | Unigram+bigram counts, trained on all train phrases |
| rntn-2019 | 0.374 | 0.321 | 0.665 | 0.684 | Original 2019 TF1 weights, converted to NumPy |
<!-- results:end -->

The transformer row is DistilBERT fine-tuned for 2 epochs on a GitHub CPU runner
([`transformer-baseline.yml`](.github/workflows/transformer-baseline.yml)). It wins by about
9 points at sentence level, as you'd expect from a pretrained model. The RNTN gets within about
2.5 points on phrases with ~150K parameters versus 66M, and it explains each prediction through the
tree. The paper reports 45.7% root and 80.7% all-nodes accuracy for the RNTN.

## Architecture

```mermaid
flowchart LR
    U[Browser<br/>D3 tree view] -->|GET /| CF[CloudFront]
    U -->|POST /api/predict| CF
    CF -->|/*  OAC| S3[(S3<br/>static page)]
    CF -->|/api/*  OAC, SigV4| L[Lambda container<br/>FastAPI + Mangum]
    subgraph L2[Lambda image]
      P[Stanza constituency parser] --> B[binarize to SST-style tree] --> M[NumPy RNTN<br/>level-wise batched]
    end
    L --- L2
```

| Concern | Choice |
|---|---|
| Training | PyTorch, AdaGrad, all nodes supervised, level-wise batching (one tensor op per tree level, not per node), early stopping on dev root accuracy |
| Serving | NumPy only; ~150K parameters in a 3 MB `.npz` |
| Parsing | Stanza (pure Python) replaces the 2019 Java CoreNLP server; models are baked into the image |
| API | FastAPI with typed request/response, OpenAPI docs at `/api/docs` |
| Infra | Terraform: ECR, Lambda (container image), Function URL behind CloudFront with origin access control, S3, budget alarm. State in S3 with native locking |
| CI/CD | GitHub Actions: lint, tests (including exact parity with the 2019 model), Terraform validate, image build + smoke test through the Lambda runtime emulator. Tags deploy via OIDC, with no stored AWS keys |

## Quick start

```bash
make setup          # uv sync + pre-commit
make parser         # Stanza English models (SST trees ship in data/sst)
make serve          # http://127.0.0.1:8000
```

or, with only Docker:

```bash
docker compose up --build   # http://localhost:8000
```

CLI:

```bash
uv run rntn predict "The acting is superb, but the plot is not very interesting."
uv run rntn train --class-weight-power 0.5     # ~5 min on a laptop CPU
uv run rntn evaluate -m models/rntn.npz
uv run rntn baseline-nb
uv run rntn report                             # rebuild the table above from results/*.json
```

API:

```bash
curl -s localhost:8000/api/predict -H 'content-type: application/json' \
  -d '{"text": "Effective but too-tepid biopic."}' | jq '{label_name, probabilities}'
```

## Deploying to your own AWS account

1. **Bootstrap once, with your own credentials:** `make bootstrap`. This creates the Terraform
   state bucket and an IAM role that only this repository's `production` environment and
   `main` branch can assume through GitHub OIDC.
2. **Copy the outputs into the repo.** The role ARN and state bucket name contain your account
   ID, so they go in as secrets (masked in the public Actions logs); only the region is a
   plain variable:
   `terraform -chdir=infra/bootstrap output -raw github_secrets | gh secret set -f -`,
   `terraform -chdir=infra/bootstrap output -raw github_variables | gh variable set -f -`,
   and optionally `gh secret set ALERT_EMAIL --body you@example.com` for the budget alarm.
3. **Tag a release:** `git tag v1.0.0 && git push --tags`. The deploy workflow builds the image,
   applies Terraform, publishes the page, and smoke-tests the live URL.

The cost is close to zero when idle: Lambda and CloudFront bill per request, and S3 and ECR
store a few hundred MB. The first request after an idle period takes 10–20 s while torch and
Stanza load.

## Repository layout

```
src/rntn_sentiment/
  tree.py              SST tree parsing, post-order flattening for batching
  model/numpy_rntn.py  serving model (vectorized forward pass)
  model/torch_rntn.py  training model, exports to the NumPy format
  train.py, evaluate.py, cli.py
  parsing/             Stanza parser + binarization, regex fallback
  baselines/           Naive Bayes, fine-tuned transformer
  api/                 FastAPI app, Lambda handler, static D3 page
models/                rntn.npz (served), rntn-2019.npz (original, converted)
results/               metrics JSON per model; the README table is generated from these
infra/bootstrap        state bucket + GitHub OIDC role (run once, locally)
infra/app              ECR, Lambda, CloudFront, S3, budget (run by CI)
scripts/               2019 weight conversion, Lambda smoke test
```

## What changed since 2019

| 2019 | 2026 |
|---|---|
| TensorFlow 1.12, `tf.Session`, a `tf.while_loop` over nodes, 1,482-line model file | PyTorch for training, NumPy for serving, about 250 lines combined |
| Java Stanford CoreNLP server on port 9000 for every request | Stanza in-process; models baked into the image |
| Flask in debug mode, model reloaded on every request | FastAPI, model loaded once, typed API |
| Per-dimension Python loop for the tensor term | One `einsum` per tree level across the whole batch |
| Unknown words mapped to the last vocabulary column (a silent bug in the NumPy path) | Explicit all-zero UNK row |
| Windows `pip freeze` requirements; 36 MB of processed data and checkpoints in git | `pyproject.toml` + `uv.lock`; only the raw SST trees (2.9 MB) and two 3 MB models are versioned |
| No CI, no deployment | GitHub Actions, Terraform, AWS Lambda behind CloudFront |

The 2019 weights are kept in `models/rntn-2019.npz`. A test checks that they still reproduce the
2019 capstone's reported numbers exactly (66.47% all-nodes, 37.38% root accuracy), which shows
the port is faithful. The retrained model improves on them by a wide margin (see
[Results](#results)).

## License

MIT
