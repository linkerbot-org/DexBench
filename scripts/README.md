# LinkerBot DexGauge Dataset & Evaluation Utilities

Utility scripts for verifying official **LinkerBot DexGauge** datasets (`luban-arena/DexGaugeDataset`), pre-caching training frames, generating subtask stage annotations, and running paired tactile masking / perturbation ablations.

## Scripts

| Script | Purpose |
|---|---|
| [`verify_dataset.py`](verify_dataset.py) | Validates extracted `S1–S7` dataset integrity across **L20 (`46-DoF`, `5×12×6`)**, **O6 (`26-DoF`, `5×10×4`)**, and **O30 (`54-DoF`, `5×10×7`)** cohorts |
| [`generate_stages_json.py`](generate_stages_json.py) | Generates per-episode subtask `stages.json` annotations from `traj.npz` / metadata |
| [`build_jpeg_cache.py`](build_jpeg_cache.py) | Pre-extracts multi-view MP4 videos into fast packed JPEG caches (`frames.jpack` + `offsets.npy`) for DataLoader throughput |
| [`tactile_perturb_proxy.py`](tactile_perturb_proxy.py) | Transparent `evolabs.vtla.policy.v1` WebSocket proxy injecting paired zero-masking (`TRI`) or 7-channel `L1`/`L2` tactile degradations (`noise`, `gain`, `bias`, `failure`, `delay`, `dropout`, `deadband`) |

## Usage Examples

```bash
# 1. Verify L20 (46-DoF) and O6 (26-DoF) cohorts downloaded from luban-arena/DexGaugeDataset
python3 scripts/verify_dataset.py --data-root ./vtla_data --expected-dof 46
python3 scripts/verify_dataset.py --data-root ./vtla_data_o6 --expected-dof 26

# 2. Generate subtask stage boundaries & optional JPEG frame pack cache
python3 scripts/generate_stages_json.py ./vtla_data
python3 scripts/build_jpeg_cache.py --data-root ./vtla_data --cache-dir ./vtla_data/.jpeg_cache --workers 8

# 3. Interpose paired tactile zero-masking (TRI) or L2 noise perturbation in front of any policy server
python3 scripts/tactile_perturb_proxy.py \
  --port 8000 --upstream ws://127.0.0.1:8001 \
  --mode masked

python3 scripts/tactile_perturb_proxy.py \
  --port 8000 --upstream ws://127.0.0.1:8001 \
  --mode perturb --factor noise --level L2 --seeds 1,2,3,4,5
```
