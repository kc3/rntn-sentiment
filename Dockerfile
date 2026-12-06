# syntax=docker/dockerfile:1.7
#
# One image, two targets:
#   lambda (default)  AWS Lambda container image (handler: rntn_sentiment.api.lambda_handler.handler)
#   local             same image running uvicorn on :8000 (docker compose up)
#
# Torch is installed from the CPU-only wheel index to keep the image ~1 GB instead of ~5 GB.

FROM ghcr.io/astral-sh/uv:0.9 AS uv

FROM public.ecr.aws/lambda/python:3.12 AS lambda
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_NO_CACHE=1 \
    PYTHONPATH=${LAMBDA_TASK_ROOT} \
    STANZA_RESOURCES_DIR=/opt/stanza_resources \
    RNTN_MODEL=${LAMBDA_TASK_ROOT}/models/rntn.npz \
    RNTN_PARSER=stanza \
    HOME=/tmp

WORKDIR ${LAMBDA_TASK_ROOT}

# 1. Third-party dependencies, pinned by uv.lock (torch swapped for its CPU build).
COPY pyproject.toml uv.lock README.md ./
RUN uv export --frozen --no-dev --no-emit-project --no-hashes \
        --extra serve --extra parser --extra lambda -o /tmp/all.txt \
 && TORCH_VERSION=$(sed -n 's/^torch==\([0-9.]*\).*/\1/p' /tmp/all.txt) \
 && grep -vE '^(torch|nvidia-|triton|cuda-)' /tmp/all.txt > /tmp/rest.txt \
 && uv pip install --python python3.12 --target ${LAMBDA_TASK_ROOT} --no-deps \
        "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu \
 && uv pip install --python python3.12 --target ${LAMBDA_TASK_ROOT} --no-deps -r /tmp/rest.txt

# 2. Stanza English models (tokenizer, POS, constituency), baked in so cold starts never download.
RUN python3.12 -c "import stanza; stanza.download('en', processors='tokenize,pos,constituency', model_dir='${STANZA_RESOURCES_DIR}')" \
 && rm -rf ${STANZA_RESOURCES_DIR}/en/default.zip

# 3. The application and the served model.
COPY src/rntn_sentiment ${LAMBDA_TASK_ROOT}/rntn_sentiment
COPY models/rntn.npz ${LAMBDA_TASK_ROOT}/models/rntn.npz

CMD ["rntn_sentiment.api.lambda_handler.handler"]


FROM lambda AS local
EXPOSE 8000
ENTRYPOINT ["python3.12", "-m", "uvicorn", "rntn_sentiment.api.app:create_app", "--factory", \
            "--host", "0.0.0.0", "--port", "8000"]
