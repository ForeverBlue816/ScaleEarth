# Runbook: ScaleEarth Stage-2 training on a Slurm cluster

This file is written for a coding agent (or a person) working on the cluster under the account
of the user who owns the run. Follow it top to bottom. Each stage ends with a gate; do not start
the next stage until the gate passes. When a gate fails and the fix is not listed here, stop and
report (see "When to stop").

## The job

Train the ScaleEarth Stage-2 adapters (CS-HLoRA + the SSE-U scale head) on top of a frozen
Qwen3-VL-8B backbone, for one epoch over 1,489,916 QA pairs from six remote-sensing sources.
Training runs on one node with DDP. The result is a directory `adapter_final/` of about 0.7 GB
holding `cshlora_adapters.safetensors`, `sse_u.safetensors` and `scaleearth_config.json`.

You do not design anything: the recipe is fixed in `configs/stage2_geoscale.yaml`. Your work is to
get the environment, data and checkpoint in place, prove they are right, launch, watch, and report.

## Rules

1. Read the cluster's own agent guide before running anything, and let it override this file
   wherever they differ. On NTU EEE Cluster 02 that is `agent.md` of the cluster documentation.
   Its rules that matter most here: no heavy work on login nodes (login-node processes die when
   the session disconnects), always request GPUs by model, never set `--mem` or `--cpus-per-task`
   together with `--gpus`, one job cannot span nodes, batch jobs are capped at 3 days, and all
   data, weights and conda environments live on project storage, never in `$HOME` or `/tmp`.
2. Do not change hyperparameters, the dataset list, or the code. If something looks wrong,
   report it instead. The one exception is a crash you can attribute to a concrete bug: fix it
   minimally, keep the diff, and include it in the report.
3. Do not train on anything that is not in `configs/datasets_geoscale.json`. In particular,
   benchmark data (XLRS-Bench, OmniEarth-Bench, RSVQA test splits) must never enter training.
4. Never write a token or password into a file, a script, or a job command line.
5. Do not edit files that a pending or running job will read. Slurm reads scripts at start
   time. To change something, `scancel` the job, edit, and submit again.
6. Do not delete checkpoints, and do not upload anything anywhere unless the user asks.

## Things only the user can provide

Check these first and ask for whatever is missing in one message, so the user is asked once.

| Needed | How to check | If missing |
|---|---|---|
| Hugging Face access to the checkpoint `ForeverBlue/ScaleEarth` (private) | `hf auth whoami` | ask the user to run `hf auth login` on the cluster |
| The two non-public annotation files | `ls data/annotations/mtsccd_vqa.json data/annotations/patternnet_vqa.json` | ask the user to copy `data/annotations/` from their workstation into the repo |
| MtSCCD images | `ls $SE_DATA_ROOT/MtSCCD/MtSCCD_LUCD/Train/Time1 \| head` | ask the user to place the `MtSCCD_LUCD` folder there (authors' SharePoint, needs a browser) |
| A project directory on SSD storage with about 250 GB free | the cluster's storage tool | ask which directory to use |

If the user decides to train without a source, they must say so explicitly; then export
`SE_SKIP_SOURCES` (for example `SE_SKIP_SOURCES=mtsccd`) for every command below and say in the
final report which source was skipped. Do not skip a source on your own.

## Stage 0: preflight

```bash
sacctmgr show assoc where user=$USER format=Account,QOS,DefaultQOS     # which QoS applies
sacctmgr show qos -P format=Name,MaxTRESPerUser                        # GPUs allowed at once
sinfo                                                                   # what is free
```

Also check the monthly GPU-hour quota with the command from the cluster documentation. The run
needs roughly 60 to 200 GPU-hours on RTX PRO 6000 class cards (a wide estimate: it has not been
timed on this hardware; Stage 3 gives the real number). If the quota left is below that, tell the
user before launching.

Decide the GPU count: the largest of 8, 4, 2, 1 that the QoS allows on one node. The scripts
default to 4 GPUs of model `pro6000`.

Gate: you know the QoS, the GPU count you will use, and the project directory.

## Stage 1: code and environment

```bash
cd <project dir>
git clone https://github.com/ForeverBlue816/ScaleEarth.git && cd ScaleEarth
# edit scripts/slurm/env.sh: set SE_PROJECT to the project directory (and SE_GPU_TYPE if needed)
bash scripts/slurm/setup_env.sh
```

All later commands are run from the repository root. `setup_env.sh` only installs packages and
is fine on a login node.

The conda environment must sit on SSD storage: an environment on an HDD tier makes every Python
start crawl. Check with `readlink -f "$SE_PROJECT"`; on NTU EEE Cluster 02 an HDD project resolves
to `/projects/_hdd/...`. In that case set `SE_ENV` in `env.sh` to a directory on an SSD project
(ask the user which one) before running `setup_env.sh`. Images, the checkpoint and run outputs
may stay on the HDD project: training reads only a few tens of files per second.

Gate: the script ends with `Environment ready` and prints torch and transformers versions
(transformers must be 4.57 or newer).

## Stage 2: checkpoint, images, annotations

First find out whether compute nodes have internet access:

```bash
sbatch --job-name=se-net --time=00:05:00 --output=se-net-%j.out \
    --wrap "curl -sI https://huggingface.co | head -1; curl -sI https://zenodo.org | head -1"
```

If both lines show an HTTP status, submit the whole download as a CPU job:

```bash
sbatch scripts/slurm/download_assets.sh
```

If compute nodes are offline, run the steps one at a time on the login node, in this order.
Each step can be re-run and resumes partial downloads, so a dropped session costs nothing:

```bash
for s in model rsvqa_lr rsvqa_hr xben patternnet geollava mtsccd annotations index config check; do
    bash scripts/slurm/download_assets.sh $s || break
done
```

What the steps do: `model` downloads the backbone (17.5 GB). `rsvqa_lr`, `rsvqa_hr`, `xben`,
`patternnet` and `geollava` download and unpack the images (about 80 GB of archives) and link them
into the layout the annotations expect (`patternnet` downloads nothing when
`$SE_DATA_ROOT/PatternNet/images` is already there). `mtsccd` only checks that the user-provided
images exist.
`annotations` rebuilds any missing public annotation file from the official sources and verifies
all of them against `configs/annotations.sha256`. `index` records GeoLLaVA-8K image sizes.
`config` writes `configs/datasets.local.json`. `check` validates every record and every image path.

The archive layouts of the image downloads were not verified when this runbook was written. The
script locates the images inside each archive and creates the links itself; if `check` reports
missing images for a source, look at `$SE_DATA_ROOT/_extracted/<source>` and fix the symlink under
`$SE_DATA_ROOT` so that the "Expected image layout" in `README.md` holds.

Gate, all three must hold:

- `sha256sum -c` in the `annotations` step printed `OK` for every file.
- `check` ends with `OK`, reports `images on disk: N / N` for every source, and this total:
  `TOTAL 1,489,916 usable records: exact=1,362,544 (91.5%), range=127,372 (8.5%)`.
- Per source: rsvqa_hr 728,183, rsvqa_lr 57,223, rsvqa_xben 354,000, mtsccd 193,548,
  patternnet 76,845, geollava8k 80,117.

Once the gate passes, `$SE_DATA_ROOT/_downloads` is no longer needed; mention in the report that
it can be deleted (about 100 GB), but leave the deletion to the user.

## Stage 3: smoke test on one GPU

```bash
sbatch scripts/slurm/smoke_test.sbatch        # add --gpus=<model>:1 to use another GPU model
```

It runs a few optimizer steps on the largest images with the real pixel budget, resumes from a
checkpoint, runs a short mixed pass over all sources, and answers one question with the trained
adapter. It takes 10 to 25 minutes.

Gate, read from `se-smoke-<jobid>.out`:

- the last line is `SMOKE TEST PASSED`;
- `archs` contains the GPU's architecture (`sm_120` for RTX PRO 6000 Blackwell). If it does not,
  the torch build does not support the card: reinstall torch from the right index in
  `setup_env.sh` and repeat;
- the log lines `{'loss': ...}` show finite values, and `gpu_mem_gb` in the heavy run is below
  the card's memory with a margin of a few GB;
- the second training command printed `resuming from .../checkpoint-4`.

Take the throughput from the mixed run (`train_samples_per_second`, one GPU) and from the heavy
run, and estimate the full run:

    hours ≈ (1,409,799 / mixed_samples_per_s + 80,117 / heavy_samples_per_s) / 3600 / num_gpus

Report this estimate to the user before launching if it exceeds the time or quota they expect.
An out-of-memory error in the heavy run is not something to tune around: stop and report it with
the GPU model and `gpu_mem_gb`.

## Stage 4: the training job

```bash
sbatch scripts/slurm/train_stage2.sbatch                       # 4 GPUs
sbatch --gpus=pro6000:8 scripts/slurm/train_stage2.sbatch      # or another count / model
```

The script keeps the effective batch at 256 samples per optimizer step by setting gradient
accumulation to 256 / GPUs, so the run always has 5,820 optimizer steps. Output goes to
`$SE_RUNS/stage2_geoscale`, the Slurm log to `se-stage2-<jobid>.out` in the repository root.

Check the start of the log. It must show:

- `CS-HLoRA on 252 projections` and about 175M trainable parameters;
- `train set: 1489916 samples | exact=1362544 range=127372 unknown=0`;
- `sampler: window=256 ... 5820 optimizer steps per epoch, every sample drawn at least once (4 re-draws)`.

If any of these differs, cancel the job and report.

Monitoring, every hour or two is enough:

```bash
squeue -u $USER
grep -o "{'loss'.*}" se-stage2-<jobid>.out | tail -3
grep -c "skipping sample" se-stage2-<jobid>.err se-stage2-<jobid>.out
```

Healthy signs: `vlm_loss` falls over the first few hundred steps and then flattens;
`sse_abs_err_log10` drops well below 0.3; `frac_sse_routed` hovers near 0.18; `tau_object`,
`tau_structure` and `tau_semantic` stay close to 0, 1 and 4; `gpu_mem_gb` is stable.
Problems: a loss that becomes `nan`, or more than a few hundred `skipping sample` warnings
(unreadable images). In both cases cancel the job and report with the last 50 log lines.

A checkpoint is written every 100 optimizer steps. If the job ends before step 5,820, for any
reason (wall-time limit, preemption, node failure), submit the same command again: it resumes
from the newest checkpoint. Do not change the GPU count between submissions of the same run.

Gate: the log ends with `done. adapter + SSE-U saved to .../adapter_final`, and that directory
holds `cshlora_adapters.safetensors`, `sse_u.safetensors` and `scaleearth_config.json`.

## Stage 5: verify and report

```bash
python -m scaleearth.infer --base_model $SE_MODEL_DIR \
    --adapter $SE_RUNS/stage2_geoscale/adapter_final \
    --image $SE_DATA_ROOT/RSVQA_HR/Data/12.tif --question "Is a nature reserve present?"
```

Run this inside a 1-GPU job, not on the login node. It must print an answer together with
`gsd_used`, `gsd_source` and `sse_gsd`; for this 0.15 m image `sse_gsd` should be near 0.15.

Then report to the user:

1. Job ids, GPU model and count, total wall-clock time, GPU-hours used.
2. Path of `adapter_final/` and its size.
3. The first and the last logged values of `vlm_loss`, `gsd_nll`, `range_nll`,
   `sse_abs_err_log10`, `sse_sigma`, `tau_object`, `tau_structure`, `tau_semantic`, `alpha_mean`.
4. The number of `skipping sample` warnings, and any source that was skipped on purpose.
5. The output of the inference check.
6. Anything you changed (with the diff) and anything that deviated from this runbook.

## When to stop

Stop and report, rather than improvise, when: a gate fails in a way this file does not cover;
the quota or the queue makes the run impossible as specified; anything would require a change to
hyperparameters, data or code beyond a minimal crash fix; or a command would delete data.
