FROM --platform=linux/amd64 pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime AS owl_virchow2_abmil
# OWL submission (Grand Challenge "invoke" API). Built from the root of the submission
# repository, which challenges/owl/docker/sync_submission.sh fills from the thesis repo.
# cuda12.6 is required for the T4 GPUs on Grand Challenge; Python 3.12 in this image.

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    HF_HOME=/opt/ml/model/hf_cache \
    WANDB_MODE=disabled \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user
WORKDIR /opt/app

# venv on top of the image's torch (see the official example)
RUN python -m venv --system-site-packages --without-pip /home/user/venv
ENV PATH="/home/user/venv/bin:$PATH" \
    PYTHONPATH="/opt/app/challenges"

COPY --chown=user:user requirements.txt /opt/app/
RUN python -m pip install --no-cache-dir --no-color --requirement /opt/app/requirements.txt

# pathfusion core (task-agnostic) + the OWL layer + configs
COPY --chown=user:user pyproject.toml /opt/app/
COPY --chown=user:user src /opt/app/src
RUN python -m pip install --no-cache-dir --no-color --no-deps /opt/app
COPY --chown=user:user challenges /opt/app/challenges
COPY --chown=user:user configs /opt/app/configs
COPY --chown=user:user SOURCE_COMMIT app.py inference.py /opt/app/

# Required: Grand Challenge uses this label to detect the invoke API
LABEL org.grand-challenge.api-method="invoke"

ENTRYPOINT ["python", "app.py"]
