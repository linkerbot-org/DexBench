"""协议草案与 relay 默认预算的本地镜像；冻结正式榜单前必须经算力实测确认。"""

MAX_IMAGE_BYTES = 30 * 1000**3  # 【假设值】草案 §2：30 GB 解压后镜像上限
TMPFS_BYTES = 8 * 1024**3  # 【假设值】草案 §2：/tmp tmpfs 8 GiB
STARTUP_TIMEOUT_S = 600.0  # 【假设值】草案 §5.5 / policy_relay 默认启动预算
REQUEST_TIMEOUT_S = 30.0  # 【假设值】草案 §5.5 / policy_relay 离线模式默认推理硬上限
INTERNET_REQUEST_TIMEOUT_S = 120.0  # 联网（Online / Agent API）模式单步推理硬上限
DEFAULT_STEPS = 50
SANDBOX_UID = 65532
SANDBOX_GID = 65532
MAX_LOG_CHARS = 16_000
