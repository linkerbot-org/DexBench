#!/usr/bin/env python3
"""VTLA-Bench Arena Policy Server (evolabs.vtla.policy.v1 + openPI msgpack_numpy WebSocket).

Serves either:
  - SmolVLA-Touch (46-DoF L20 or 26-DoF O6 proprio + 3 RGB cameras + bilateral tactile history)
  - SmolVLA-Vision (46-DoF L20 or 26-DoF O6 proprio + 3 RGB cameras, no tactile ablation)

Conforms strictly to `evolabs.vtla.policy.v1` (`vtla_policy_check.protocol`):
  - Binds 0.0.0.0:${VTLA_PORT:-8000}, compression=None, max_size=64 MiB
  - Immediately sends binary msgpack metadata frame on connect (bit-identical every connection)
  - Accepts msgpack observation frames, returns {"actions": (action_horizon, D) float64}
  - Runs fully offline under read-only rootfs, non-root UID 65532, /tmp writable.
"""
from __future__ import annotations

import asyncio
import functools
import os
import sys
from collections import deque
from pathlib import Path

import msgpack
import numpy as np
import torch
import torch.nn as nn
import websockets
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from safetensors.torch import load_file

# ---- OpenPI-compatible msgpack_numpy codec (zero extra dependency) ----
def _pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"],
            dtype=np.dtype(obj[b"dtype"]),
            shape=obj[b"shape"],
        ).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array, use_bin_type=True)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array, raw=False)

# ---- Model definition (exact match to train_smolvla_touch.py) ----
CAMERAS = ("head", "wrist_left", "wrist_right")
ARENA_TO_TRAIN_CAM = {
    "head_left": "head",
    "wrist_left": "wrist_left",
    "wrist_right": "wrist_right",
}
STATE_DIM = 46
ACTION_DIM = 46
TACTILE_LATENT = 32
DEEP_TACTILE_LATENT = 128
COMBINED_STATE_DIM = STATE_DIM + TACTILE_LATENT  # 78
TACTILE_NORM_SCALE = 32.0  # Matches train_smolvla_touch.py (raw uint8 counts ~0..25)

# Bilingual prompt normalization: SmolVLM2-500M action expert was trained on English task
# prompts while the Arena sends Chinese task instructions from the scene catalog.
_ZH_TO_EN_PROMPT_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("罐子", "止滑", "s1_grasp_slip_recovery"),
        "Grasp the aluminum can gently without pre-shock over-gripping, arrest slip under sudden downward load impulse using tactile feedback, and place it stably on the target zone.",
    ),
    (
        ("掌心", "重定向", "绕正 Z 轴", "90 度", "s2_inhand_reorient"),
        "Reorient the grasped object +90 degrees about the palm Z axis with palm facing downward using multi-finger tactile gaiting and zero external support.",
    ),
    (
        ("全黑", "孔位", "插入孔座", "s3_blind_insertion"),
        "Under complete camera blackout, search the hidden millimeter bore offset via compliant tactile probing and stably seat the peg into the hole.",
    ),
    (
        ("瓶盖", "拧开", "瓶体", "旋拧", "s4_bimanual_screw"),
        "Stabilize the unfixed bottle with the left hand while unscrewing and retaining the bottle cap with dexterous right-hand strokes.",
    ),
    (
        ("递给", "交接", "s5_tactile_handover"),
        "Hand over the object from the left hand to the right hand in mid-air with continuous bilateral tactile contact overlap and zero drop.",
    ),
    (
        ("杯", "套叠", "叠杯", "s6_vbd_cup_stack"),
        "Stabilize the base deformable cup with the left hand while gently grasping, coaxially aligning, and nesting the upper deformable craft cup without crushing.",
    ),
    (
        ("球", "盲抓", "不透明", "分拣", "s7_vbd_blind_ball_grasp"),
        "Sweep inside the opaque bin without pre-closing fingers, gently grasp the deformable therapy ball upon tactile contact without crushing, and transfer it to the sorting tray.",
    ),
)


def _normalize_prompt(prompt: str) -> str:
    p = prompt.strip()
    if not p:
        return "Complete the manipulation task safely."
    for keywords, en_prompt in _ZH_TO_EN_PROMPT_RULES:
        if any(kw in p for kw in keywords):
            return en_prompt
    return p


class TactileEncoder(nn.Module):
    def __init__(self, history: int = 8, latent_dim: int = TACTILE_LATENT) -> None:
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(10, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.temporal = nn.Sequential(
            nn.Linear(history * 65, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
            nn.Tanh(),
        )

    def forward(self, tactile: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, H = tactile.shape[:2]
        x = tactile.reshape(B * H, 10, 12, 6)
        feat = self.spatial(x).reshape(B, H, 64)
        feat = feat * valid.unsqueeze(-1)
        cat = torch.cat([feat, valid.unsqueeze(-1)], dim=-1).reshape(B, H * 65)
        return self.temporal(cat)


class TactileTokenEncoder(nn.Module):
    """Zero-anchored spatial-temporal tactile encoder for independent VLM prefix token fusion."""

    def __init__(self, history: int = 4, latent_dim: int = TACTILE_LATENT) -> None:
        super().__init__()
        self.history = int(history)
        self.spatial = nn.Sequential(
            nn.Conv2d(10, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.temporal = nn.Sequential(
            nn.Linear(history * 84, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
        )

    def _encode_raw(self, tactile: torch.Tensor) -> torch.Tensor:
        B, H = tactile.shape[:2]
        x = tactile.reshape(B * H, 10, 12, 6)
        conv_feat = self.spatial(x)
        ch_mean = x.mean(dim=(2, 3))
        ch_max = x.amax(dim=(2, 3))
        feat = torch.cat([conv_feat, ch_mean, ch_max], dim=-1).reshape(B, H * 84)
        return self.temporal(feat)

    def forward(self, tactile: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        z = self._encode_raw(tactile)
        z0 = self._encode_raw(torch.zeros_like(tactile[:1]))
        has_contact = (tactile.amax(dim=(1, 2, 3, 4, 5)) > 0).to(dtype=z.dtype).unsqueeze(-1)
        return torch.tanh(z - z0) * has_contact


class StateAndTactileTokenProj(nn.Module):
    """Emits [proprio_token, tactile_token] as two independent prefix tokens in SmolVLA."""

    def __init__(self, base_proj: nn.Linear, tac_dim: int = TACTILE_LATENT) -> None:
        super().__init__()
        self.base_proj = base_proj
        self.tac_proj = nn.Linear(tac_dim, base_proj.out_features)
        self._cur_tac: torch.Tensor | None = None

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        s_tok = self.base_proj(state)
        if s_tok.ndim == 2:
            s_tok = s_tok.unsqueeze(1)
        assert self._cur_tac is not None
        t_tok = self.tac_proj(self._cur_tac).unsqueeze(1)
        return torch.cat([s_tok, t_tok], dim=1)


class ActionTimeAndTactileProj(nn.Module):
    """Zero-anchored FiLM + residual tactile conditioning directly on Action Expert tokens."""

    def __init__(self, base_out: nn.Linear, tac_dim: int = TACTILE_LATENT) -> None:
        super().__init__()
        self.base_out = base_out
        hidden = base_out.out_features
        self.tac_shift = nn.Linear(tac_dim, hidden, bias=False)
        self.tac_scale = nn.Linear(tac_dim, hidden, bias=False)
        self._cur_tac: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.base_out(x)
        assert self._cur_tac is not None
        z = self._cur_tac.to(dtype=self.tac_shift.weight.dtype)
        shift = self.tac_shift(z).to(dtype=h.dtype).unsqueeze(1)
        scale = torch.tanh(self.tac_scale(z)).to(dtype=h.dtype).unsqueeze(1)
        return h * (1.0 + scale) + shift


class DeepTactileEncoder(nn.Module):
    """High-sensitivity zero-anchored spatial-temporal tactile encoder for 16-layer Action Expert adaLN."""

    def __init__(self, history: int = 4, latent_dim: int = DEEP_TACTILE_LATENT) -> None:
        super().__init__()
        self.history = int(history)
        self.spatial = nn.Sequential(
            nn.Conv2d(10, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(192, 64),
            nn.SiLU(),
        )
        in_dim = self.history * 94 + max(0, self.history - 1) * 20
        self.temporal = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
        )

    def _encode_raw(self, tactile: torch.Tensor) -> torch.Tensor:
        B, H = tactile.shape[:2]
        x_lin = tactile.reshape(B, H, 10, 12, 6).clamp_min(0.0)
        x_log = torch.log1p(8.0 * x_lin)
        conv_feat = self.spatial(x_log.reshape(B * H, 10, 12, 6)).reshape(B, H, 64)
        ch_mean = x_log.mean(dim=(3, 4))
        ch_max = x_log.amax(dim=(3, 4))
        ch_area = (x_lin > 0.005).to(dtype=x_log.dtype).mean(dim=(3, 4))
        step_feat = torch.cat([conv_feat, ch_mean, ch_max, ch_area], dim=-1).reshape(B, H * 94)
        if H > 1:
            d_mean = (ch_mean[:, 1:] - ch_mean[:, :-1]).reshape(B, (H - 1) * 10)
            d_max = (ch_max[:, 1:] - ch_max[:, :-1]).reshape(B, (H - 1) * 10)
            feat = torch.cat([step_feat, d_mean, d_max], dim=-1)
        else:
            feat = step_feat
        return self.temporal(feat)

    def forward(self, tactile: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        z = self._encode_raw(tactile)
        z0 = self._encode_raw(torch.zeros_like(tactile[:1]))
        has_contact = (tactile.amax(dim=(1, 2, 3, 4, 5)) > 0).to(dtype=z.dtype).unsqueeze(-1)
        return torch.tanh(z - z0) * has_contact


class TactileModulatedRMSNorm(nn.Module):
    """Wraps a LlamaRMSNorm in SmolVLA's Action Expert with zero-anchored adaLN FiLM."""

    def __init__(self, base_norm: nn.Module, tac_dim: int = DEEP_TACTILE_LATENT, hidden_size: int = 720) -> None:
        super().__init__()
        self.base_norm = base_norm
        self.tac_proj = nn.Linear(tac_dim, 2 * hidden_size, bias=False)
        self._cur_tac: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.base_norm(x)
        z = self._cur_tac
        if z is None:
            return h
        ss = self.tac_proj(z.to(dtype=self.tac_proj.weight.dtype)).to(dtype=h.dtype)
        scale, shift = ss.chunk(2, dim=-1)
        scale = torch.tanh(scale).unsqueeze(1)
        shift = shift.unsqueeze(1)
        return (h * (1.0 + scale) + shift).to(dtype=h.dtype)


_EMBODIMENT_DOF = {
    "ar508_l20_bimanual.v1": 46,
    "ar508_o6_bimanual.v1": 26,
    "ar508_l20_bimanual_syn6.v1": 26,
    "ar508_l20_right.v1": 23,
    "ar508_o6_right.v1": 13,
    "ar508_l20_right_syn6.v1": 13,
}


def _resolve_embodiment(action_dim: int) -> str:
    env_emb = os.environ.get("VTLA_EMBODIMENT", "").strip()
    if env_emb in _EMBODIMENT_DOF and _EMBODIMENT_DOF[env_emb] == action_dim:
        return env_emb
    return {
        46: "ar508_l20_bimanual.v1",
        26: "ar508_o6_bimanual.v1",
        23: "ar508_l20_right.v1",
        13: "ar508_o6_right.v1",
    }.get(action_dim, "ar508_l20_bimanual.v1")


def _sample_tactile_window(
    cur: list[np.ndarray],
    history: int,
    ring_stride: int,
    *,
    edge_pad: bool,
) -> tuple[np.ndarray, np.ndarray]:
    tac_win = np.zeros((history, 2, 5, 12, 6), dtype=np.float32)
    tac_valid = np.zeros((history,), dtype=np.float32)
    n = len(cur)
    for h in range(history):
        idx = n - 1 - (history - 1 - h) * ring_stride
        if edge_pad:
            tac_win[h] = cur[max(0, idx)]
            tac_valid[h] = 1.0
        elif idx >= 0:
            tac_win[h] = cur[idx]
            tac_valid[h] = 1.0
    return tac_win, tac_valid


def _canonicalize_side_tactile(arr: np.ndarray) -> np.ndarray:
    """Convert single-hand tactile frame to canonical (5, 12, 6) (center-padding O6 10x4 if needed)."""
    if arr.shape[-2:] == (12, 6):
        return arr
    if arr.shape[-2:] == (10, 4):
        out = np.zeros((*arr.shape[:-2], 12, 6), dtype=arr.dtype)
        out[..., 1:11, 1:5] = arr
        return out
    raise ValueError(f"Unsupported tactile shape {arr.shape} (expected (*, 12, 6) or (*, 10, 4))")


class SmolVLAArenaModel(nn.Module):
    def __init__(
        self,
        pretrained_dir: Path,
        checkpoint_path: Path,
        device: torch.device,
    ) -> None:
        super().__init__()
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        ckpt_args = ckpt.get("args") or {}
        self.stats = ckpt["stats"]
        self.state_dim_raw = int(len(self.stats["state_mean"]))
        self.action_dim = int(len(self.stats["action_mean"]))
        self.embodiment = _resolve_embodiment(self.action_dim)
        self.use_tactile = not bool(ckpt_args.get("no_tactile", False))
        self.tactile_fusion = str(ckpt_args.get("tactile_fusion", "concat"))
        self.contact_gated = bool(ckpt_args.get("contact_gated", False))
        self.image_size = int(ckpt_args.get("image_size", 384))
        self.chunk_size = int(ckpt_args.get("chunk_size", 50))
        self.tactile_history = int(ckpt_args.get("tactile_history", 8))
        self.tactile_stride = max(1, int(ckpt_args.get("tactile_stride", 1)))
        vlm_model_name = str(ckpt_args.get("vlm_model_name", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"))

        use_token_fusion = self.use_tactile and self.tactile_fusion == "token"
        use_expert_fusion = self.use_tactile and self.tactile_fusion == "expert"
        use_deep_expert_fusion = self.use_tactile and self.tactile_fusion == "deep_expert"
        no_concat_state = use_token_fusion or use_expert_fusion or use_deep_expert_fusion
        state_dim = (
            (self.state_dim_raw + TACTILE_LATENT)
            if (self.use_tactile and not no_concat_state)
            else self.state_dim_raw
        )
        cfg = PreTrainedConfig.from_pretrained(str(pretrained_dir))
        cfg.input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
            **{
                f"observation.images.{cam}": PolicyFeature(
                    type=FeatureType.VISUAL, shape=(3, self.image_size, self.image_size)
                )
                for cam in CAMERAS
            },
        }
        cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))}
        cfg.normalization_mapping = {k: NormalizationMode.IDENTITY for k in ("VISUAL", "STATE", "ACTION")}
        cfg.max_state_dim = max(48, ((state_dim + 7) // 8) * 8)
        cfg.max_action_dim = max(32, ((self.action_dim + 7) // 8) * 8)
        cfg.vlm_model_name = vlm_model_name
        cfg.load_vlm_weights = False
        cfg.chunk_size = self.chunk_size
        cfg.n_action_steps = 10
        cfg.num_steps = 10
        cfg.resize_imgs_with_padding = (self.image_size, self.image_size)
        cfg.freeze_vision_encoder = True
        cfg.train_expert_only = True
        cfg.train_state_proj = True
        cfg.device = "cpu"

        self.policy = SmolVLAPolicy(cfg)
        base_sd = load_file(str(pretrained_dir / "model.safetensors"))
        cur_sd = self.policy.state_dict()
        loadable = {k: v for k, v in base_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
        self.policy.load_state_dict(loadable, strict=False)

        self._tac_norms: list[TactileModulatedRMSNorm] = []
        if not self.use_tactile:
            self.tactile_encoder = None
        elif use_deep_expert_fusion:
            exp = self.policy.model.vlm_with_expert.lm_expert
            hidden = int(exp.config.hidden_size)
            for layer in exp.layers:
                layer.input_layernorm = TactileModulatedRMSNorm(
                    layer.input_layernorm, tac_dim=DEEP_TACTILE_LATENT, hidden_size=hidden
                )
                layer.post_attention_layernorm = TactileModulatedRMSNorm(
                    layer.post_attention_layernorm, tac_dim=DEEP_TACTILE_LATENT, hidden_size=hidden
                )
                self._tac_norms.append(layer.input_layernorm)
                self._tac_norms.append(layer.post_attention_layernorm)
            exp.norm = TactileModulatedRMSNorm(
                exp.norm, tac_dim=DEEP_TACTILE_LATENT, hidden_size=hidden
            )
            self._tac_norms.append(exp.norm)
            self.tactile_encoder = DeepTactileEncoder(
                history=self.tactile_history, latent_dim=DEEP_TACTILE_LATENT
            )
        elif use_expert_fusion:
            self.policy.model.action_time_mlp_out = ActionTimeAndTactileProj(
                self.policy.model.action_time_mlp_out, tac_dim=TACTILE_LATENT
            )
            self.tactile_encoder = TactileTokenEncoder(history=self.tactile_history, latent_dim=TACTILE_LATENT)
        elif use_token_fusion:
            self.policy.model.state_proj = StateAndTactileTokenProj(
                self.policy.model.state_proj, tac_dim=TACTILE_LATENT
            )
            self.tactile_encoder = TactileTokenEncoder(history=self.tactile_history, latent_dim=TACTILE_LATENT)
        else:
            self.tactile_encoder = TactileEncoder(history=self.tactile_history, latent_dim=TACTILE_LATENT)

        # Load trained trainable parameters
        trainable_sd = ckpt["trainable_state_dict"]
        missing, unexpected = self.load_state_dict(trainable_sd, strict=False)
        print(
            f"[SmolVLAArena] Loaded checkpoint {checkpoint_path.name} (step={ckpt.get('step')}, "
            f"use_tactile={self.use_tactile}, fusion={self.tactile_fusion}, H={self.tactile_history}, "
            f"loaded={len(trainable_sd)}, unexpected={len(unexpected)})",
            flush=True,
        )

        self.state_mean = np.asarray(self.stats["state_mean"], dtype=np.float32)
        self.state_std = np.maximum(np.asarray(self.stats["state_std"], dtype=np.float32), 1e-6)
        self.action_mean = np.asarray(self.stats["action_mean"], dtype=np.float32)
        self.action_std = np.maximum(np.asarray(self.stats["action_std"], dtype=np.float32), 1e-6)

        self.device = device
        self.to(device)
        self.eval()
        self._tok_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _tokenize(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt not in self._tok_cache:
            tok = self.policy.model.vlm_with_expert.processor.tokenizer
            p = prompt if prompt.endswith("\n") else f"{prompt}\n"
            enc = tok(
                [p],
                padding="max_length",
                truncation=True,
                max_length=self.policy.config.tokenizer_max_length,
                return_tensors="pt",
            )
            self._tok_cache[prompt] = (
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device).bool(),
            )
        return self._tok_cache[prompt]

    @torch.inference_mode()
    def infer(
        self,
        obs: dict,
        tac_ring: deque[np.ndarray],
        action_horizon: int,
    ) -> np.ndarray:
        raw_state = np.asarray(obs["observation.state"], dtype=np.float32).reshape(self.state_dim_raw)
        norm_state = (raw_state - self.state_mean) / self.state_std
        state_t = torch.from_numpy(norm_state).unsqueeze(0).to(self.device)

        if self.use_tactile and self.tactile_encoder is not None:
            raw_left = obs.get("observation.tactile.left")
            left = (
                np.zeros((5, 12, 6), dtype=np.float32)
                if raw_left is None
                else _canonicalize_side_tactile(np.asarray(raw_left, dtype=np.float32)) / TACTILE_NORM_SCALE
            )
            raw_right = obs.get("observation.tactile.right")
            right = (
                np.zeros((5, 12, 6), dtype=np.float32)
                if raw_right is None
                else _canonicalize_side_tactile(np.asarray(raw_right, dtype=np.float32)) / TACTILE_NORM_SCALE
            )
            frame_tac = np.stack([left, right], axis=0)  # (2, 5, 12, 6)
            tac_ring.append(frame_tac)
            ring_stride = max(1, round(self.tactile_stride / max(1, action_horizon)))
            if self.tactile_fusion in ("token", "expert", "deep_expert"):
                tac_win, _ = _sample_tactile_window(
                    list(tac_ring), self.tactile_history, ring_stride, edge_pad=True
                )
                tac_t = torch.from_numpy(tac_win).unsqueeze(0).to(self.device)
                tac_latent = self.tactile_encoder(tac_t)
                if self.tactile_fusion == "deep_expert":
                    for mod in self._tac_norms:
                        mod._cur_tac = tac_latent
                elif self.tactile_fusion == "expert":
                    self.policy.model.action_time_mlp_out._cur_tac = tac_latent
                else:
                    self.policy.model.state_proj._cur_tac = tac_latent
                combined_state = state_t
            else:
                tac_win, tac_valid = _sample_tactile_window(
                    list(tac_ring), self.tactile_history, ring_stride, edge_pad=False
                )
                tac_t = torch.from_numpy(tac_win).unsqueeze(0).to(self.device)
                valid_t = torch.from_numpy(tac_valid).unsqueeze(0).to(self.device)
                tac_latent = self.tactile_encoder(tac_t, valid_t)
                if self.contact_gated:
                    has_contact = (tac_t.abs().amax(dim=(1, 2, 3, 4, 5)) > 0).to(tac_latent.dtype).unsqueeze(-1)
                    tac_latent = tac_latent * has_contact
                combined_state = torch.cat([state_t, tac_latent], dim=-1)
        else:
            combined_state = state_t

        prompt = _normalize_prompt(str(obs.get("prompt") or ""))
        lang_tokens, lang_masks = self._tokenize(prompt)

        policy_batch = {
            "observation.state": combined_state,
            "observation.language.tokens": lang_tokens,
            "observation.language.attention_mask": lang_masks,
        }
        for arena_cam, train_cam in ARENA_TO_TRAIN_CAM.items():
            raw_img = obs.get(f"observation.images.{arena_cam}")
            if raw_img is None:
                img = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            else:
                img = np.array(raw_img, dtype=np.uint8, copy=True)
            # HWC uint8 -> (1, 3, H, W) float32 in [0, 1]
            img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
            policy_batch[f"observation.images.{train_cam}"] = img_t

        if self.device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                chunk = self.policy.predict_action_chunk(policy_batch)
        else:
            chunk = self.policy.predict_action_chunk(policy_batch)

        # chunk: (1, chunk_size, 46) — return full 50-step unnormalized chunk for temporal ensembling
        chunk_np = chunk[0, :, :self.action_dim].float().cpu().numpy()
        actions = (chunk_np * self.action_std[None, :] + self.action_mean[None, :]).astype(np.float64)
        return actions


class ChunkSmoother:
    """Temporal ensembling + EMA + velocity/acceleration limiter across 30Hz action chunks.

    Eliminates chunk-boundary discontinuities and joint velocity/jerk spikes while preserving
    responsive manipulation tracking.
    """

    def __init__(
        self,
        action_horizon: int = 10,
        chunk_size: int = 50,
        ensemble_k: float = 0.25,
        ema_alpha: float = 0.65,
        action_dim: int = ACTION_DIM,
    ) -> None:
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.chunk_size = int(chunk_size)
        self.ensemble_k = float(ensemble_k)
        self.ema_alpha = float(ema_alpha)

        # Conservative per-step (dt=1/30s) joint delta limits [rad/step] aligned with AR5-08 + L20/O6 limits
        max_dq = np.full(self.action_dim, 0.080, dtype=np.float64)
        max_dq[0 : min(14, self.action_dim)] = 0.045  # dual AR5-08 7-DoF arms (~1.35 rad/s)
        if self.action_dim == 46:
            max_dq[14:18] = 0.045
            max_dq[30:34] = 0.045
        elif self.action_dim == 26:
            max_dq[14:16] = 0.050
            max_dq[20:22] = 0.050
        self.max_dq = max_dq
        # Max change in step-delta per 30Hz step (caps joint acceleration & jerk at boundaries)
        self.max_ddq = np.where(np.arange(self.action_dim) < 14, 0.020, 0.035)

        self._history: list[tuple[int, np.ndarray]] = []
        self._last_cmd: np.ndarray | None = None
        self._last_dq: np.ndarray = np.zeros(self.action_dim, dtype=np.float64)
        self._step_cursor: int = 0

    def reset(self) -> None:
        self._history.clear()
        self._last_cmd = None
        self._last_dq = np.zeros(self.action_dim, dtype=np.float64)
        self._step_cursor = 0

    def step_chunk(self, raw_chunk: np.ndarray, cur_state: np.ndarray) -> np.ndarray:
        """Consume a (chunk_size, D) prediction and emit a C1-smooth (action_horizon, D) chunk."""
        t0 = self._step_cursor
        self._history.append((t0, raw_chunk))
        # Prune chunks that no longer overlap [t0, t0 + action_horizon)
        self._history = [(s, ch) for (s, ch) in self._history if s + len(ch) > t0]

        if self._last_cmd is None:
            self._last_cmd = np.asarray(cur_state, dtype=np.float64).reshape(self.action_dim).copy()
            self._last_dq = np.zeros(self.action_dim, dtype=np.float64)

        out = np.zeros((self.action_horizon, self.action_dim), dtype=np.float64)
        for h in range(self.action_horizon):
            t_abs = t0 + h
            # Temporal ensemble over all chunks covering t_abs (newer chunks get higher weight)
            w_sum = 0.0
            acc = np.zeros(self.action_dim, dtype=np.float64)
            for s, ch in self._history:
                idx = t_abs - s
                if 0 <= idx < len(ch):
                    # Weight decays with chunk age (t0 - s) so newer observations dominate smoothly
                    age = float(t0 - s) / max(1.0, float(self.action_horizon))
                    w = float(np.exp(-self.ensemble_k * age))
                    acc += w * ch[idx]
                    w_sum += w
            target = acc / w_sum if w_sum > 0.0 else raw_chunk[min(h, len(raw_chunk) - 1)]

            # Causal EMA blend toward ensemble target
            blended = self._last_cmd + self.ema_alpha * (target - self._last_cmd)

            # Acceleration-bounded + velocity-bounded step increment
            desired_dq = blended - self._last_cmd
            ddq = np.clip(desired_dq - self._last_dq, -self.max_ddq, self.max_ddq)
            dq = np.clip(self._last_dq + ddq, -self.max_dq, self.max_dq)

            cmd = self._last_cmd + dq
            out[h] = cmd
            self._last_cmd = cmd
            self._last_dq = dq

        self._step_cursor += self.action_horizon
        return out


def _contract_observation_keys(embodiment: str, use_tactile: bool) -> list[str]:
    is_bimanual = "bimanual" in embodiment
    obs_keys = ["observation.state", "prompt", "observation.images.head_left"]
    if is_bimanual:
        obs_keys.append("observation.images.wrist_left")
    obs_keys.append("observation.images.wrist_right")
    if use_tactile:
        if is_bimanual:
            obs_keys.append("observation.tactile.left")
        obs_keys.append("observation.tactile.right")
    return obs_keys


def build_metadata(model: SmolVLAArenaModel, model_name: str, model_version: str, action_horizon: int) -> dict:
    obs_keys = _contract_observation_keys(model.embodiment, model.use_tactile)
    image_resize = os.environ.get(
        "IMAGE_RESIZE",
        "stretch" if model.embodiment == "ar508_o6_bimanual.v1" else "letterbox",
    )
    return {
        "schema": "evolabs.vtla.policy.v1",
        "embodiment": model.embodiment,
        "observation_keys": obs_keys,
        "image_layout": "HWC",
        "image_size": [model.image_size, model.image_size],
        "image_resize": image_resize,
        "action_horizon": int(action_horizon),
        "model_name": model_name,
        "model_version": model_version,
    }


async def run_server() -> None:
    port = int(os.environ.get("VTLA_PORT", "8000"))
    dev_str = os.environ.get("VTLA_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_str if (dev_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    pretrained_dir = Path(os.environ.get("PRETRAINED_DIR", "/opt/models/smolvla_base"))
    checkpoint_path = Path(os.environ.get("CHECKPOINT_PATH", "/opt/models/best.pt"))
    action_horizon = int(os.environ.get("ACTION_HORIZON", "10"))
    model_name = os.environ.get("MODEL_NAME", "smolvla-touch-v2")
    model_version = os.environ.get("MODEL_VERSION", "v2-s1-s7")

    model = SmolVLAArenaModel(pretrained_dir, checkpoint_path, device)
    metadata = build_metadata(model, model_name, model_version, action_horizon)
    metadata_bytes = packb(metadata)
    ring_stride = max(1, round(model.tactile_stride / max(1, action_horizon)))
    ring_cap = (model.tactile_history - 1) * ring_stride + 1
    tac_grid = (5, 10, 4) if "o6" in model.embodiment else (5, 12, 6)

    # Warmup one dummy forward pass before opening port so first episode latency is low
    dummy_obs: dict = {
        "observation.state": np.zeros(model.state_dim_raw, dtype=np.float32),
        "prompt": "Warmup.",
    }
    for key in metadata["observation_keys"]:
        if key.startswith("observation.images."):
            dummy_obs[key] = np.zeros((model.image_size, model.image_size, 3), dtype=np.uint8)
        elif key.startswith("observation.tactile."):
            dummy_obs[key] = np.zeros(tac_grid, dtype=np.uint8)
    _ = model.infer(dummy_obs, deque(maxlen=ring_cap), action_horizon)
    print(f"[SmolVLAArena] Warmup done on {device}; listening on ws://0.0.0.0:{port}", flush=True)

    async def handler(websocket):
        try:
            await websocket.send(metadata_bytes)
            tac_ring: deque[np.ndarray] = deque(maxlen=ring_cap)
            smoother = ChunkSmoother(
                action_horizon=action_horizon,
                chunk_size=model.chunk_size,
                action_dim=model.action_dim,
            )
            cur_ep: str | None = None
            async for raw in websocket:
                obs = unpackb(raw)
                ep_id = obs.get("vtla.episode_id")
                step = obs.get("vtla.step", 0)
                if ep_id != cur_ep or step == 0:
                    tac_ring.clear()
                    smoother.reset()
                    cur_ep = ep_id
                raw_chunk = model.infer(obs, tac_ring, action_horizon)
                actions = smoother.step_chunk(raw_chunk, obs["observation.state"])
                await websocket.send(packb({"actions": actions}))
        except websockets.exceptions.ConnectionClosed:
            return

    async with websockets.serve(
        handler,
        "0.0.0.0",
        port,
        compression=None,
        max_size=64 * 1024 * 1024,
    ):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(run_server())
