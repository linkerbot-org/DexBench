# Minimal starter image for VTLA-Bench / Luban Arena (evolabs.vtla.policy.v1)
# Prebuilt public base includes PyTorch 2.7 + CUDA 12.8 (Blackwell-ready) + LeRobot + websockets + msgpack.
# Build: docker build -t my-vtla-policy:v1 -f starter/Dockerfile starter/
ARG BASE_IMAGE=registry.sim.luban.tech/public/vtla-policy-base:cu128
FROM ${BASE_IMAGE}

USER root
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
