#!/bin/bash
# D9: refresh all tables and figures once the evaluation jobs of a campaign have ended (CPU, minutes).
# Submitted by dominoes/dyn_campaign.sh with --dependency=afterany on every finalize job, so it also runs
# when some evaluation timed out; dyn_status.py then lists what is missing and how to resume it.
#   results/dominoes_dynamics/                 every evaluated epoch (pilot dense; new runs E20)
#   results/dominoes_dynamics/e20/             all runs on the common E20 epochs (comparison across seeds)
#   results/dominoes_dynamics/p0/              P0 summary (if P0 results exist)
#SBATCH --job-name=dyn_aggregate
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=slurm_logs/dyn_aggregate_%j.out
set -uo pipefail
DFR_ENV=${DFR_ENV:-$HOME/dfr_env}
if [ -z "${D9_LOCAL_TEST:-}" ]; then
  module load python3.10-anaconda/2023.03
  source "$DFR_ENV/bin/activate"
fi
cd "${SLURM_SUBMIT_DIR:-.}"
echo "[$(date)] job ${SLURM_JOB_ID:-local} on $(hostname)"
python dominoes/plot_dynamics.py --results_dir results/dominoes_dynamics
python dominoes/plot_dynamics.py --results_dir results/dominoes_dynamics --epochs e20 --out_dir results/dominoes_dynamics/e20
ls results/dominoes_dynamics/p0/*/ep*.json >/dev/null 2>&1 && python dominoes/dyn_p0.py --summarize --out_dir results/dominoes_dynamics/p0
python dominoes/dyn_status.py ${STATUS_ARGS:-}
echo "[$(date)] done"
