FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends default-jre-headless curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy pytest

ADD https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar /opt/tla2tools.jar

COPY lean/lean-toolchain /tmp/lean-toolchain
RUN curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
    | sh -s -- -y --no-modify-path --default-toolchain none
ENV PATH=/root/.elan/bin:$PATH PYTHONDONTWRITEBYTECODE=1
RUN elan toolchain install "$(cat /tmp/lean-toolchain)" && elan default "$(cat /tmp/lean-toolchain)"

WORKDIR /mnt
CMD ["sh", "verification/verify.sh"]
