# Build from repository root:
#   docker build -f baselines/rua_rl/l20/Dockerfile \
#     --build-arg L20_CKPT_DIR=checkpoints/rua_rl_l20 \
#     --build-arg MODEL_NAME=rua-rl-offline-l20 \
#     --build-arg MODEL_VERSION=l20-v1.0 \
#     -t my-rua-rl-l20:v1 .
FROM registry.sim.luban.tech/public/vtla-policy-base:cu128

ARG L20_CKPT_DIR=checkpoints/rua_rl_l20
ARG MODEL_NAME=rua-rl-offline-l20
ARG MODEL_VERSION=l20-v1.0

LABEL org.evolabs.vtla.protocol="1" \
      org.evolabs.vtla.embodiment="ar508_l20_bimanual.v1" \
      org.evolabs.vtla.gpu-count="1" \
      org.evolabs.vtla.gpu-memory-gb="8" \
      org.evolabs.vtla.network="offline" \
      org.evolabs.vtla.license="Apache-2.0"

USER root
RUN mkdir -p /app/rua /app/rua_rl/l20 /app/checkpoints
COPY baselines/rua/kinematics.py /app/rua/kinematics.py
COPY baselines/rua_rl/s5_vis.py \
     baselines/rua_rl/s6_vis.py \
     /app/rua_rl/
COPY baselines/rua_rl/l20/l20_common.py \
     baselines/rua_rl/l20/l20_kinematics.py \
     baselines/rua_rl/l20/l20_ppo_model.py \
     baselines/rua_rl/l20/l20_s1_vis.py \
     baselines/rua_rl/l20/l20_s6_skill.py \
     baselines/rua_rl/l20/l20_s7_skill.py \
     baselines/rua_rl/l20/l20_server.py \
     /app/rua_rl/l20/
COPY ${L20_CKPT_DIR} /app/checkpoints
RUN chmod -R a+rX /app/rua /app/rua_rl /app/checkpoints \
 && chown -R 65532:65532 /app/rua_rl /app/checkpoints

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    TMPDIR=/tmp \
    VTLA_PORT=8000 \
    VTLA_RUA_SRC=/app/rua \
    L20_CKPT_DIR=/app/checkpoints \
    L20_S1_PPO=/app/checkpoints/s1_l20_best.pt \
    L20_S5_PPO=/app/checkpoints/s5_l20_best.pt \
    MODEL_NAME=${MODEL_NAME} \
    MODEL_VERSION=${MODEL_VERSION}

WORKDIR /app/rua_rl/l20
USER 65532:65532
EXPOSE 8000
ENTRYPOINT ["python3", "-u", "/app/rua_rl/l20/l20_server.py"]
