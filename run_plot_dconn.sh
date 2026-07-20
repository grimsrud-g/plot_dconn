#!/bin/bash
#SBATCH --job-name=plot_dconn
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --partition=russpold
#SBATCH --output=/oak/stanford/groups/russpold/users/grimsrud/projects/pfm_compare/code/plot_dconn/logs/plot_dconn_%j.out
#SBATCH --error=/oak/stanford/groups/russpold/users/grimsrud/projects/pfm_compare/code/plot_dconn/logs/plot_dconn_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=grimsrud@stanford.edu

PYTHON=/oak/stanford/groups/russpold/users/grimsrud/envs/miniconda3/bin/python3
CODE_DIR=/oak/stanford/groups/russpold/users/grimsrud/projects/pfm_compare/code/plot_dconn

mkdir -p "${CODE_DIR}/logs"

echo "=== parcel matrix ==="
echo "Started: $(date)"
${PYTHON} "${CODE_DIR}/plot_dconn_parcel_matrix.py"
echo "Finished: $(date)  exit=$?"

echo ""
echo "=== seed maps ==="
echo "Started: $(date)"
${PYTHON} "${CODE_DIR}/plot_dconn_seed_maps.py"
echo "Finished: $(date)  exit=$?"
