#!/usr/bin/env bash
# Run every paper-inputs step from the repo root. CPU only, reads archives read-only.
set -euo pipefail
cd "$(dirname "$0")/../.."
for s in a_inventory b_t1_macro_f1 c_t2_per_stage d_t3_flops e_t4_seed_noise f_abstract_facts; do
  echo "== $s"
  python3 "scripts/paper_inputs/$s.py"
done
python3 scripts/paper_inputs/g_markdown_tables.py > /dev/null
echo "done"
