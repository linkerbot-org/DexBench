# Build from repository root:
#   # 1. Offline RUA+RL (S1+S0 · RL, air-gapped, 0 external API calls):
#   docker build -f baselines/rua_rl/Dockerfile \
#     --build-arg CHECKPOINT_FILE=checkpoints/act_touch_o6/best.pt \
#     --build-arg RL_CKPT_DIR=checkpoints/rua_rl_o6 \
#     --build-arg RUA_RL_MODE=offline \
#     --build-arg VTLA_NETWORK=offline \
#     --build-arg RUA_MAX_LLM_CALLS=0 \
#     --build-arg MODEL_NAME=rua-rl-offline \
#     -t my-rua-rl-offline:v5 .
#
#   # 2. Online RUA+RL (S2+S1+S0 · RL, async VLM planner on RUA tasks + RL/contact skills):
#   docker build -f baselines/rua_rl/Dockerfile \
#     --build-arg CHECKPOINT_FILE=checkpoints/act_touch_o6/best.pt \
#     --build-arg RL_CKPT_DIR=checkpoints/rua_rl_o6 \
#     --build-arg RUA_RL_MODE=online \
#     --build-arg VTLA_NETWORK=internet \
#     --build-arg RUA_MAX_LLM_CALLS=10 \
#     --build-arg MODEL_NAME=rua-rl-online-vlm \
#     -t my-rua-rl-online:v5 .
FROM registry.sim.luban.tech/public/vtla-policy-base:cu128

ARG CHECKPOINT_FILE=checkpoints/act_touch_o6/best.pt
ARG RL_CKPT_DIR=checkpoints/rua_rl_o6
ARG RUA_RL_MODE=offline
ARG VTLA_NETWORK=offline
ARG RUA_API_FORMAT=gemini_native
ARG RUA_MODEL=gemini-4-neon
ARG RUA_API_BASE=https://generativelanguage.googleapis.com/v1beta
ARG RUA_MAX_LLM_CALLS=0
ARG MODEL_NAME=rua-rl-offline
ARG MODEL_VERSION=o6-v5.0

LABEL org.evolabs.vtla.protocol="1" \
      org.evolabs.vtla.embodiment="ar508_o6_bimanual.v1" \
      org.evolabs.vtla.gpu-count="1" \
      org.evolabs.vtla.gpu-memory-gb="8" \
      org.evolabs.vtla.network="${VTLA_NETWORK}" \
      org.evolabs.vtla.license="Apache-2.0"

USER root
RUN mkdir -p /app/rua /app/s1_dex_s0_vec /app/rua_rl /opt/models /opt/rua_rl_ckpts
COPY baselines/act/act_policy_server.py /app/act_policy_server.py
COPY baselines/rua/kinematics.py \
     baselines/rua/skills.py \
     baselines/rua/gemini_brain.py \
     baselines/rua/viz.py \
     /app/rua/
COPY envs/s1_dex_s0_vec/bc_base.py \
     envs/s1_dex_s0_vec/features.py \
     envs/s1_dex_s0_vec/ppo_model.py \
     envs/s1_dex_s0_vec/vis_prior.py \
     /app/s1_dex_s0_vec/
COPY baselines/rua_rl/server.py \
     baselines/rua_rl/rl_controllers.py \
     baselines/rua_rl/s1_controller.py \
     baselines/rua_rl/s2_vis.py \
     baselines/rua_rl/s3_vis.py \
     baselines/rua_rl/s4_vis.py \
     baselines/rua_rl/s4_controller.py \
     baselines/rua_rl/s5_vis.py \
     baselines/rua_rl/s6_vis.py \
     baselines/rua_rl/s6_controller.py \
     /app/rua_rl/
COPY ${CHECKPOINT_FILE} /opt/models/best.pt
COPY ${RL_CKPT_DIR} /opt/rua_rl_ckpts
RUN chmod -R a+rX /app/act_policy_server.py /app/rua /app/s1_dex_s0_vec /app/rua_rl /opt/models /opt/rua_rl_ckpts \
 && chown -R 65532:65532 /app/rua_rl

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    TMPDIR=/tmp \
    VTLA_PORT=8000 \
    RUA_RL_MODE=${RUA_RL_MODE} \
    RUA_ACT_BACKEND=local \
    CHECKPOINT_PATH=/opt/models/best.pt \
    ACT_ACTION_HORIZON=10 \
    VTLA_RUA_SRC=/app/rua \
    VTLA_S1_SRC=/app/s1_dex_s0_vec \
    VTLA_RUA_RL_CKPT_ROOT=/opt/rua_rl_ckpts \
    RUA_API_FORMAT=${RUA_API_FORMAT} \
    RUA_MODEL=${RUA_MODEL} \
    RUA_API_BASE=${RUA_API_BASE} \
    RUA_API_KEY="" \
    GEMINI_THINKING_LEVEL=LOW \
    GEMINI_MEDIA_RESOLUTION=MEDIA_RESOLUTION_LOW \
    RUA_MAX_LLM_CALLS=${RUA_MAX_LLM_CALLS} \
    RUA_HTTP_TIMEOUT_S=45 \
    RUA_SAVE_VIZ=0 \
    RUA_TELEMETRY_DIR=/tmp/rua_rl_telemetry \
    MODEL_NAME=${MODEL_NAME} \
    MODEL_VERSION=${MODEL_VERSION}

WORKDIR /app/rua_rl
USER 65532:65532
EXPOSE 8000
ENTRYPOINT ["python3", "-u", "/app/rua_rl/server.py"]
