#!/bin/bash
# Submit the shuffled-label (null) runs of the equal-time benchmark to an SGE cluster, one array task per unit.
#
#   DRY_RUN=1 bash benchmarks/cluster/submit_equal_time_null.sh   # count the units, submit nothing
#   bash benchmarks/cluster/submit_equal_time_null.sh
#
# The grid is TabArena-Lite (the first split of the 38 tasks), the learners whose models are rules, and for each the
# real labels plus 19 shuffles, the fewest that can give p < 0.05. The real labels run here too: the budget is wall-clock
# time, so the shuffled fits are comparable only with real fits searched on the same machines, not with another computer's.
#
# The data must be in OpenML's cache (~/.openml, or EX_FUZZY_OPENML_CACHE) before submitting, splits included: the
# tasks of an array must not all download it. FERL needs its native kernels for the same speed as elsewhere:
#   EX_FUZZY_BUILD_FERL=1 python setup.py build_ext --inplace

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/benchmarks/results/tabarena-equal-time-null}"
LOG_DIR="${REPO_ROOT}/logs/equal_time_null"
BENCH_ENV="${BENCH_ENV:-exfuzzy_tests}"
MAX_CONCURRENT="${MAX_CONCURRENT:-80}"
BUDGET="${BUDGET:-600}"
DRAWS="${DRAWS:-19}"
METHODS="${METHODS:-exfuzzy-ga exfuzzy-frc-additive exfuzzy-frc-sufficient exfuzzy-ferl exfuzzy-ferl-deep sklearn-tree imodels-rulefit imodels-figs imodels-hstree imodels-boosted-rules wittgenstein-ripper}"
PYTHON="${PYTHON:-}"

if [ -z "${PYTHON}" ]; then
  export MAMBA_EXE="${MAMBA_EXE:-$HOME/bin/micromamba}"
  export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba_env}"
  eval "$("${MAMBA_EXE}" shell hook --shell bash --root-prefix "${MAMBA_ROOT_PREFIX}")"
  micromamba activate "${BENCH_ENV}"
  PYTHON=python
fi

cd "${REPO_ROOT}" || exit 2
LISTING="$("${PYTHON}" benchmarks/benchmark_tabarena.py --equal-time "${BUDGET}" --protocol lite --null-draws "${DRAWS}" \
  --methods ${METHODS} --list-units)" || exit 2
# A missing package drops its learner from the grid with a message: stop instead of running a smaller one.
if grep -q '^Skipping ' <<< "${LISTING}"; then
  grep '^Skipping ' <<< "${LISTING}" >&2
  exit 2
fi
UNITS=$(grep -c . <<< "${LISTING}")
echo "${UNITS} units: $(awk '{print $1}' <<< "${LISTING}" | sort -u | wc -l | tr -d ' ') tasks, $(awk '{print $2}' <<< "${LISTING}" | sort -u | wc -l | tr -d ' ') learners, at most ${MAX_CONCURRENT} at once"
if [ "${DRY_RUN:-0}" = "1" ]; then exit 0; fi
if ! "${PYTHON}" -c 'import ex_fuzzy._ferl_kernels'; then
  echo "FERL's native kernels are not built: see the top of this script." >&2
  exit 2
fi

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
export REPO_ROOT OUTPUT_DIR BENCH_ENV BUDGET DRAWS METHODS UNITS MAMBA_EXE MAMBA_ROOT_PREFIX
qsub -t "1-${UNITS}" -tc "${MAX_CONCURRENT}" -o "${LOG_DIR}" \
  -v REPO_ROOT,OUTPUT_DIR,BENCH_ENV,BUDGET,DRAWS,METHODS,UNITS,MAMBA_EXE,MAMBA_ROOT_PREFIX \
  "${REPO_ROOT}/benchmarks/cluster/equal_time_null_array.qsub"
