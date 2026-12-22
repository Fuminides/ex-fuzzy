#!/bin/bash
# Submit the equal-time benchmark on every split of TabArena-v0.1 to an SGE cluster, one array task per unit: the 13
# learners of docs/performance/tabarena_equal_time.md and the 13 of external_learners.py (random forest, XGBoost,
# LightGBM, CatBoost and FRRnew's rule learners), so that every learner is searched on the same machines: the budget is
# wall-clock time.
#
#   DRY_RUN=1 bash benchmarks/cluster/submit_equal_time_bench.sh       # count the units, submit nothing
#   TASK_RANGE=1-15444:1188 bash benchmarks/cluster/submit_equal_time_bench.sh   # a few units, as a trial
#   bash benchmarks/cluster/submit_equal_time_bench.sh
#   AFTER=<job id> bash benchmarks/cluster/submit_equal_time_bench.sh  # fill that run's gaps once it has ended
#
# Needs: the data in OpenML's cache (~/.cache/openml), FERL's native kernels built in this tree
# (EX_FUZZY_BUILD_FERL=1 python setup.py build_ext --inplace), and the FRRnew checkout at FRRNEW_ROOT.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/benchmarks/results/tabarena-equal-time}"
LOG_DIR="${REPO_ROOT}/logs/equal_time_bench"
BENCH_ENV="${BENCH_ENV:-exfuzzy_bench}"
MAX_CONCURRENT="${MAX_CONCURRENT:-200}"
BUDGET="${BUDGET:-600}"
PROTOCOL="${PROTOCOL:-full}"
export FRRNEW_ROOT="${FRRNEW_ROOT:-$HOME/Github/FRRnew}"
METHODS="${METHODS:-exfuzzy-ga exfuzzy-frc-additive exfuzzy-frc-sufficient exfuzzy-ferl exfuzzy-ferl-deep sklearn-tree sklearn-logreg interpret-ebm imodels-rulefit imodels-figs imodels-hstree imodels-boosted-rules wittgenstein-ripper sklearn-forest xgboost lightgbm catboost corels rrl rl-net neurules dr-net gradtree kanfis furia fuzzy-ucs}"

export MAMBA_EXE="${MAMBA_EXE:-$HOME/bin/micromamba}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba_env}"
eval "$("${MAMBA_EXE}" shell hook --shell bash --root-prefix "${MAMBA_ROOT_PREFIX}")"
micromamba activate "${BENCH_ENV}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd "${REPO_ROOT}" || exit 2
LISTING="$(python benchmarks/benchmark_tabarena.py --equal-time "${BUDGET}" --protocol "${PROTOCOL}" \
  --methods ${METHODS} --list-units)" || exit 2
# A missing package drops its learner from the grid with a message: stop instead of running a smaller one.
if grep -q '^Skipping ' <<< "${LISTING}"; then
  grep '^Skipping ' <<< "${LISTING}" >&2
  exit 2
fi
UNITS=$(grep -c . <<< "${LISTING}")
echo "${UNITS} units: $(awk '{print $1}' <<< "${LISTING}" | sort -u | wc -l | tr -d ' ') tasks, $(awk '{print $2}' <<< "${LISTING}" | sort -u | wc -l | tr -d ' ') learners, at most ${MAX_CONCURRENT} at once"
if [ "${DRY_RUN:-0}" = "1" ]; then exit 0; fi
if ! python -c 'import ex_fuzzy._ferl_kernels'; then
  echo "FERL's native kernels are not built: see the top of this script." >&2
  exit 2
fi

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
UNIT_LIST="${OUTPUT_DIR}/units-$(date -u +%Y%m%dT%H%M%SZ).txt"
printf '%s\n' "${LISTING}" > "${UNIT_LIST}"
export REPO_ROOT OUTPUT_DIR BENCH_ENV BUDGET PROTOCOL METHODS UNITS UNIT_LIST
qsub -t "${TASK_RANGE:-1-${UNITS}}" -tc "${MAX_CONCURRENT}" ${AFTER:+-hold_jid "${AFTER}"} -o "${LOG_DIR}" \
  -v REPO_ROOT,OUTPUT_DIR,BENCH_ENV,BUDGET,PROTOCOL,METHODS,UNITS,UNIT_LIST,MAMBA_EXE,MAMBA_ROOT_PREFIX,FRRNEW_ROOT \
  "${REPO_ROOT}/benchmarks/cluster/equal_time_bench_array.qsub"
