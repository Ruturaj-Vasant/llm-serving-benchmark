# Running the A100 matrix on a Slurm cluster

These scripts run every line of `configs.txt` (model, precision) at batch limits 16, 64 and 256, across both workload shapes and concurrency 1 to 128, inside a Singularity/Apptainer container.

## What you need

- A Slurm account with A100 access.
- `SIF`: a Singularity/Apptainer image with CUDA.
- `OV2`: an ext3 overlay whose `/ext3/env.sh` activates a Python environment with `vllm` and `httpx`.

## Run

```bash
cd /path/to/llm-serving-benchmark
export ACCT=<your-slurm-account> SIF=/path/to/image.sif OV2=/path/to/overlay.ext3
export GPU_PARTITION=<a100-partition> CPU_PARTITION=<cpu-partition>   # optional
bash slurm/start_all.sh
```

- `setup.sbatch` (CPU only) checks the vLLM environment, tests the harness against the mock server and downloads every model, so GPU jobs never download.
- `gpu.sbatch` runs one model and precision per job through `run_config.sh`: start vLLM, warm up, sweep both shapes, save vLLM's `/metrics` after every level and sample `nvidia-smi` once a second.
- Jobs are resumable. Running `start_all.sh` again sends only what is missing or unfinished.

## Collect

```bash
bash slurm/finish.sh   # what finished, the highest prefix-cache hit rate, and ~/llmbench_results.tar.gz
```
