# Secondary way to run the pipeline (the primary one is Google Colab, see README).
# Do not use Docker inside free Colab - it is not supported there.
#
#   CPU:         docker build -t pfz .
#   NVIDIA GPU:  docker build --build-arg TF_EXTRA="tensorflow[and-cuda]" -t pfz-gpu .
#                docker run --gpus all ...      (needs the NVIDIA Container Toolkit on the host)
FROM python:3.11-slim

ARG TF_EXTRA="tensorflow-cpu"
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    TF_CPP_MIN_LOG_LEVEL=2

# libgomp: used by scientific wheels; netCDF4/h5py wheels bring their own HDF5
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements-core.txt .
RUN pip install "${TF_EXTRA}" && pip install -r requirements-core.txt

COPY pyproject.toml config.yaml ./
COPY src ./src
COPY scripts ./scripts
COPY checkpoints/manifest.json ./checkpoints/manifest.json
RUN pip install --no-deps -e .

# Mount these from the host so data, results and weights survive the container:
#   -v $PWD/data:/workspace/data  -v $PWD/outputs:/workspace/outputs  -v $PWD/checkpoints:/workspace/checkpoints
# Credentials: --env-file .env
ENTRYPOINT ["python", "-m", "pfz"]
CMD ["--help"]
