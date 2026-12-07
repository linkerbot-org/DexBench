FROM python:3.12-slim

ARG EMBODIMENT=ar508_l20_bimanual.v1

# Required OCI Labels for Luban Arena static precheck (Online / Agent API mode)
LABEL org.evolabs.vtla.protocol="1" \
      org.evolabs.vtla.embodiment="${EMBODIMENT}" \
      org.evolabs.vtla.gpu-count="0" \
      org.evolabs.vtla.network="internet" \
      org.evolabs.vtla.license="Apache-2.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    TMPDIR=/tmp \
    VTLA_EMBODIMENT="${EMBODIMENT}"

# Install CA root certificates (required for external HTTPS API egress) & non-root sandbox user
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --gid 65532 policy \
 && useradd --uid 65532 --gid 65532 --no-create-home --shell /usr/sbin/nologin policy

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=65532:65532 agent_server.py /app/agent_server.py

# Replace with your own rate-limited, revocable Agent Gateway URL and scoped submission token
ENV AGENT_API_BASE="https://your-agent-gateway.example.com/v1" \
    AGENT_API_KEY="replace-with-scoped-revocable-token" \
    AGENT_MODEL="your-agent-model" \
    MODEL_NAME="my-vtla-agent-api" \
    ACTION_HORIZON="30"

USER 65532:65532
EXPOSE 8000
ENTRYPOINT ["python3", "-u", "/app/agent_server.py"]
