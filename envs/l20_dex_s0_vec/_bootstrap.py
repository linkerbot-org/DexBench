"""Zero-duplication module path bootstrap for LinkerHand L20 RL training & prior scripts.

Resolves the shared L20 primitives under ``baselines/rua_rl/l20/`` (``l20_common``,
``l20_kinematics``, ``l20_ppo_model``) and ``baselines/rua/`` (``kinematics``).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterator
import zipfile

import numpy as np


def setup_l20_paths() -> Path:
    """Prepend ``baselines/rua_rl/l20`` and ``baselines/rua`` to ``sys.path``."""
    here = Path(__file__).resolve().parent
    repo_root = here.parents[1] if len(here.parents) >= 2 else here
    candidates = [
        *(Path(p) for p in [os.environ.get("VTLA_L20_COMMON_DIR", "").strip()] if p),
        repo_root / "baselines" / "rua_rl" / "l20",
        Path("/dexgauge/baselines/rua_rl/l20"),
        Path("/workspace/DexGauge/baselines/rua_rl/l20"),
    ]
    for l20_dir in candidates:
        if (l20_dir / "l20_common.py").is_file():
            rua_dir = l20_dir.parents[1] / "rua"
            if rua_dir.is_dir() and str(rua_dir) not in sys.path:
                sys.path.insert(0, str(rua_dir))
            if str(l20_dir) not in sys.path:
                sys.path.insert(0, str(l20_dir))
            if str(here) not in sys.path:
                sys.path.insert(0, str(here))
            try:
                import rich  # noqa: F401
            except ModuleNotFoundError:
                for prebundle in sorted(Path("/isaac-sim/extscache").glob("omni.cip.pip-*/pip_prebundle")):
                    if prebundle.is_dir() and str(prebundle) not in sys.path:
                        sys.path.append(str(prebundle))
            return l20_dir
    raise ImportError(
        "Cannot locate baselines/rua_rl/l20/l20_common.py. When running inside Docker, "
        "mount the full DexGauge repository root (e.g. -v \"$PWD:/dexgauge\" -w /dexgauge) "
        "or set VTLA_L20_COMMON_DIR."
    )


def rewrite_runtime_asset_roots(raw_json_text: str, sil_root: str | Path) -> str:
    """Rewrite serialized asset root prefixes in simulator world JSONs to ``sil_root``."""
    try:
        from vtla_s1_s7_eval.o6_envs import _rewrite_sil_paths

        raw_json_text = _rewrite_sil_paths(raw_json_text, sil_root)
    except Exception:
        pass
    return re.sub(r'/[^"\s]*(?:sil-source|native-runtime-resolved)', str(sil_root), raw_json_text)


def iter_public_demos(
    demo_root: Path,
    *,
    ep_prefix: str,
    task_slug: str = "",
) -> Iterator[tuple[str, dict[str, Any], dict[str, np.ndarray]]]:
    """Yield ``(ep_name, episode_meta, state_action_arrays)`` from extracted dirs or ``.zip`` archives.

    Accepts any of:
      - ``<DexGaugeDataset>/<task_slug>`` (containing ``episodes/<ep_prefix>*`` or ``<ep_prefix>*``)
      - ``<DexGaugeDataset>/<task_slug>/episodes``
      - ``<DexGaugeDataset>/<task_slug>.zip`` (or ``<DexGaugeDataset>`` containing ``<task_slug>.zip``)
    """
    root = Path(demo_root)
    zip_cand: Path | None = None
    if root.is_file() and root.suffix.lower() == ".zip":
        zip_cand = root
    elif root.is_dir():
        for search_dir in (root, root / "episodes", *( [root / task_slug, root / task_slug / "episodes"] if task_slug else [] )):
            if search_dir.is_dir():
                eps = sorted(p for p in search_dir.glob(f"{ep_prefix}*") if (p / "episode.json").is_file())
                if eps:
                    for ep in eps:
                        meta = json.loads((ep / "episode.json").read_text(encoding="utf-8"))
                        with np.load(ep / "public-state-action.npz") as zf:
                            arrays = {k: zf[k] for k in zf.files}
                        yield ep.name, meta, arrays
                    return
        if task_slug and (root / f"{task_slug}.zip").is_file():
            zip_cand = root / f"{task_slug}.zip"

    if zip_cand is not None:
        with zipfile.ZipFile(zip_cand, "r") as zf:
            names = set(zf.namelist())
            ep_jsons = sorted(
                n for n in names
                if n.endswith("/episode.json") and Path(n).parent.name.startswith(ep_prefix)
            )
            for ej in ep_jsons:
                parent = str(Path(ej).parent)
                npz_member = f"{parent}/public-state-action.npz"
                if npz_member not in names:
                    continue
                meta = json.loads(zf.read(ej).decode("utf-8"))
                with np.load(io.BytesIO(zf.read(npz_member))) as nz:
                    arrays = {k: nz[k] for k in nz.files}
                yield Path(parent).name, meta, arrays
        return

