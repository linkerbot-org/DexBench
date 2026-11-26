# Minimal starter image for VTLA-Bench / Luban Arena (evolabs.vtla.policy.v1)
# Build: docker build -t my-vtla-policy:v1 -f starter/Dockerfile starter/
ARG BASE_IMAGE=pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}

RUN pip install --no-cache-dir "websockets>=14,<16" "msgpack>=1.0.5,<2" "numpy>=1.26"

COPY server.py /opt/vtla/starter/server.py
COPY ar508_l20_bimanual.v1.json /opt/vtla/starter/ar508_l20_bimanual.v1.json
RUN chmod -R a+rX /opt/vtla

ENV VTLA_PORT=8000 \
    HOME=/tmp \
    TMPDIR=/tmp \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

USER 65532:65532
LABEL org.evolabs.vtla.protocol="1" \
      org.evolabs.vtla.embodiment="ar508_l20_bimanual.v1" \
      org.evolabs.vtla.gpu-count="1" \
      org.evolabs.vtla.gpu-memory-gb="8" \
      org.evolabs.vtla.license="Apache-2.0"
EXPOSE 8000
ENTRYPOINT ["python3", "-u", "/opt/vtla/starter/server.py"]
