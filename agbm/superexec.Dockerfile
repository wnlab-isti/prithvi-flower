FROM flwr/superexec:1.25.0 AS base

USER root

RUN apt-get update && apt-get install -y \
    build-essential \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install terratorch==1.1.0

##########################################################################################
##########################################################################################

FROM base AS flower-superexec

WORKDIR /app

COPY pyproject.toml .

RUN sed -i 's/.*flwr\[simulation\].*//' pyproject.toml \
   && python -m pip install -U --no-cache-dir .

#COPY terratorch-config.yaml .

ENTRYPOINT ["flower-superexec"]