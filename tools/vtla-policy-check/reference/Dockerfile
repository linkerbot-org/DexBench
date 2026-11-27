FROM python:3.12.15-slim@sha256:a0f57064cbdcd6285fa45f51237ab0b35ea8ebaed06a1f5973e89e19dfb86704

ARG VTLA_EMBODIMENT=ar508_o6_right.v1
LABEL org.evolabs.vtla.protocol=1 \
      org.evolabs.vtla.embodiment=${VTLA_EMBODIMENT} \
      org.evolabs.vtla.gpu-count=0

WORKDIR /opt/vtla-policy-check
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN pip install --no-cache-dir .

ENV VTLA_EMBODIMENT=${VTLA_EMBODIMENT} \
    VTLA_DEVICE=cpu \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp
USER 65532:65532
ENTRYPOINT ["python", "-m", "vtla_policy_check.reference_server"]
