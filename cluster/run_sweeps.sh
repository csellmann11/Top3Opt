#!/bin/bash
# One descriptive SLURM job per combination, using job_template.sh.
set -euo pipefail

DRY_RUN=0
SMOKE=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --smoke) SMOKE=1 ;;
        -h|--help)
            echo "Usage: bash cluster/run_sweeps.sh [--dry-run] [--smoke]"
            echo "Edit the axes and fixed parameters below. --smoke selects one small, five-step MBB run."
            echo "INTEGRATOR=explicit|semi_implicit selects the density update (default: semi_implicit)."
            echo "REGULARIZATION=gradient|helmholtz (default: gradient); SCALING=mean|local_max|local_lambda|local_free (default: mean)."
            echo "DIAG=true|false secant damping (default: false); MOVE_LIMIT=<number > 0>|Inf (default: Inf)."
            echo "PROJECTION=true|false (default: false): sharpening; projection (helmholtz) or double-obstacle term (gradient)."
            echo "SHARPEN_IMBALANCE_TOLERANCE, SHARPEN_GRAY_TOLERANCE=<number in (0,1)> (defaults: 0.1, 0.01)."
            echo "PROJECTION_GROWTH_RATE, PROJECTION_BETA_INITIAL=<number > 0> (helmholtz; defaults: 0.3, 1.0)."
            echo "OBSTACLE_MAX_WEIGHT=<number > 0>|Inf (gradient; default: Inf)."
            echo "BETA0=<number >= 0> (default: 3.0); ETA0=<number > 0> (default: 15.0)."
            echo "--dry-run generates scripts without submitting jobs."
            exit 0 ;;
        *) echo "Unknown argument: $arg" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Experiment axes. Defaults reproduce the 16 combinations in the old sweep.
BENCHMARK_CASES=(MBB_sym L_cantilever)        # Options: MBB_sym | Cantilever_sym | Bending_Beam_sym | simple_lever | pressure_plate | L_cantilever
SOLVERS=(hypre)                  # petsc | hypre
MAX_REF_LEVELS=(3 4 5 6)
MESH_TYPES=(Hexahedra Voronoi)
ADAPTIVITY_OPTIONS=(true false)
DENSITY_MARKING_OPTIONS=(true)

# Fixed run parameters shared by every job. Settings written as ${NAME:-default}
# can also be overridden from the submitting environment, e.g.
#   REGULARIZATION=helmholtz PROJECTION=true bash cluster/run_sweeps.sh --dry-run
#
# Available options:
#   BENCHMARK_CASES  MBB_sym | Cantilever_sym | Bending_Beam_sym | simple_lever | pressure_plate | L_cantilever
#   SOLVERS          petsc | hypre
#   MESH_TYPES       Hexahedra | Voronoi
#   ADAPTIVITY_OPTIONS, DENSITY_MARKING_OPTIONS, ADAPTIVITY_AT_START   true | false
#   FLUX_SCHEME      tpfa (only option)
#   INTEGRATOR       explicit | semi_implicit      (semi_implicit only for scaling mean/local_max)
#   REGULARIZATION   gradient  gradient penalty, beta = 2*beta0*hmin^2 on every cell, hmin = finest cell size
#                    helmholtz PDE filter, r² = 2*beta0*hmin^2 (forces INTEGRATOR=explicit,
#                              requires SCALING=mean and DIAG=false)
#   SCALING          mean      uniform boost b_i = 1
#                    local_max beta_i and eta_i boosted by the neighbor max |p|
#                    local_lambda  local_max without the mean floor: boost max(neighbor max |p|, |lambda|)/2
#                              (forces INTEGRATOR=explicit)
#                    local_free    local_lambda, but a gaining cell weights neighbor |p| by 4*theta*(1-theta)
#                              (forces INTEGRATOR=explicit)
#   DIAG             true | false                  secant reaction damping (gradient penalty only)
#   MOVE_LIMIT       number > 0 | Inf              largest |x^p - x_old^p| per cell and unit time (per-cell box)
#   PROJECTION       true | false                  sharpening with continuation: projection (helmholtz)
#                                                  or double-obstacle term (gradient penalty)
#   SHARPEN_IMBALANCE_TOLERANCE  number in (0,1)   both mechanisms: beta or g grows only below this imbalance
#   SHARPEN_GRAY_TOLERANCE       number in (0,1)   both mechanisms: continuation stops at this grayness
#   PROJECTION_GROWTH_RATE       number > 0        projection only: largest ln(beta) step per optimization step
#   PROJECTION_BETA_INITIAL      number > 0        projection only: initial steepness beta
#   OBSTACLE_MAX_WEIGHT          number > 0 | Inf  obstacle only: cap of the weight g
#                                Settings of the inactive mechanism are ignored.
#   BETA0            number >= 0                   regularization strength; coefficient 2*beta0*hmin^2.
#                                                  Above beta0 = 1 a one-cell 0->1 interface cannot
#                                                  be stationary under SCALING=local_max
#   ETA0            number > 0                    viscosity; larger = smaller density steps.
#                                                  Explicit stability on cubes: eta0 >= 12*beta0/substeps
#                                                  (14*beta0/substeps at a 2:1 interface)
#   PETSC_GAMG_SQUARE_GRAPH  1 | 0                 PETSc only: squared graph | MIS-2
MAX_OPT_STEPS=200
ADAPTIVITY_AT_START=true
FLUX_SCHEME=tpfa              # TPFA is the only supported gradient approximation.
if [[ -n "${UPDATE_MODE:-}" ]]; then
    echo "UPDATE_MODE was removed; use INTEGRATOR=explicit|semi_implicit." >&2; exit 2
fi
INTEGRATOR=${INTEGRATOR:-semi_implicit} # Options: explicit | semi_implicit
REGULARIZATION=${REGULARIZATION:-gradient} # Options: gradient | helmholtz
SCALING=${SCALING:-mean}               # Options: mean | local_max | local_lambda | local_free
DIAG=${DIAG:-false}                    # Options: true | false
MOVE_LIMIT=${MOVE_LIMIT:-Inf}          # Positive number or Inf
PROJECTION=${PROJECTION:-false}        # Options: true | false
SHARPEN_IMBALANCE_TOLERANCE=${SHARPEN_IMBALANCE_TOLERANCE:-0.1} # Number in (0,1)
SHARPEN_GRAY_TOLERANCE=${SHARPEN_GRAY_TOLERANCE:-0.01}          # Number in (0,1)
PROJECTION_GROWTH_RATE=${PROJECTION_GROWTH_RATE:-0.3}           # Positive number
PROJECTION_BETA_INITIAL=${PROJECTION_BETA_INITIAL:-1.0}         # Positive number
OBSTACLE_MAX_WEIGHT=${OBSTACLE_MAX_WEIGHT:-Inf}                 # Positive number or Inf
BETA0=${BETA0:-3.0}                    # Regularization strength beta0 (>= 0)
ETA0=${ETA0:-15.0}                     # Viscosity eta0 (> 0)
PETSC_GAMG_SQUARE_GRAPH=${PETSC_GAMG_SQUARE_GRAPH:-1} # PETSc only: 1 = squared graph, 0 = MIS-2

case "$FLUX_SCHEME" in
    tpfa) ;;
    *) echo "Unknown FLUX_SCHEME: $FLUX_SCHEME (only tpfa is supported)." >&2; exit 2 ;;
esac

case "$INTEGRATOR" in
    explicit|semi_implicit) ;;
    *) echo "Unknown INTEGRATOR: $INTEGRATOR (choose explicit or semi_implicit)." >&2; exit 2 ;;
esac

case "$REGULARIZATION" in
    gradient|helmholtz) ;;
    mean|local_max|local_lambda|local_free)
        echo "REGULARIZATION=$REGULARIZATION was removed; use REGULARIZATION=gradient SCALING=$REGULARIZATION." >&2; exit 2 ;;
    *) echo "Unknown REGULARIZATION: $REGULARIZATION (choose gradient or helmholtz)." >&2; exit 2 ;;
esac

case "$SCALING" in
    mean|local_max|local_lambda|local_free) ;;
    *) echo "Unknown SCALING: $SCALING (choose mean, local_max, local_lambda or local_free)." >&2; exit 2 ;;
esac

case "$DIAG" in
    true|false) ;;
    *) echo "Invalid DIAG: $DIAG (choose true or false)." >&2; exit 2 ;;
esac

if [[ "$REGULARIZATION" == helmholtz && ( "$SCALING" != mean || "$DIAG" != false ) ]]; then
    echo "Helmholtz has no boost or damping; use SCALING=mean DIAG=false." >&2; exit 2
fi

case "$PROJECTION" in
    true|false) ;;
    *) echo "Invalid PROJECTION: $PROJECTION (choose true or false)." >&2; exit 2 ;;
esac

number_pattern='^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$'
if [[ ! "$BETA0" =~ $number_pattern ]]; then
    echo "Invalid BETA0: $BETA0 (use a nonnegative number such as 1.0 or 5e-1)." >&2; exit 2
fi
if [[ ! "$ETA0" =~ $number_pattern || "$ETA0" =~ ^0*([.]0*)?([eE].*)?$ ]]; then
    echo "Invalid ETA0: $ETA0 (use a positive number such as 15.0)." >&2; exit 2
fi
if [[ "$MOVE_LIMIT" != Inf && ( ! "$MOVE_LIMIT" =~ $number_pattern || "$MOVE_LIMIT" =~ ^0*([.]0*)?([eE].*)?$ ) ]]; then
    echo "Invalid MOVE_LIMIT: $MOVE_LIMIT (use a positive number such as 0.1, or Inf)." >&2; exit 2
fi
# Sharpening settings; checked here so that a bad value fails before submission.
positive() { [[ "$1" =~ $number_pattern ]] && awk -v x="$1" 'BEGIN { exit !(x > 0) }'; }
fraction() { positive "$1" && awk -v x="$1" 'BEGIN { exit !(x < 1) }'; }
for name in SHARPEN_IMBALANCE_TOLERANCE SHARPEN_GRAY_TOLERANCE; do
    if ! fraction "${!name}"; then
        echo "Invalid $name: ${!name} (use a number in (0,1))." >&2; exit 2
    fi
done
for name in PROJECTION_GROWTH_RATE PROJECTION_BETA_INITIAL; do
    if ! positive "${!name}"; then
        echo "Invalid $name: ${!name} (use a positive number)." >&2; exit 2
    fi
done
if [[ "$OBSTACLE_MAX_WEIGHT" != Inf ]] && ! positive "$OBSTACLE_MAX_WEIGHT"; then
    echo "Invalid OBSTACLE_MAX_WEIGHT: $OBSTACLE_MAX_WEIGHT (use a positive number, or Inf)." >&2; exit 2
fi

if [[ ( "$REGULARIZATION" == helmholtz || "$SCALING" == local_lambda || "$SCALING" == local_free ) && "$INTEGRATOR" == semi_implicit ]]; then
    echo "Warning: $REGULARIZATION/$SCALING has no semi-implicit update; switched INTEGRATOR to explicit." >&2
    INTEGRATOR=explicit
fi
# Former names in the job label: the scaling of a gradient penalty, or helmholtz.
if [[ "$REGULARIZATION" == helmholtz ]]; then LABEL=helmholtz; else LABEL=$SCALING; fi
# Sharpening settings of the active mechanism enter the job name only when they
# differ from the defaults, so default names stay unchanged.
SHARPEN_LABEL=
if [[ "$PROJECTION" == true ]]; then
    [[ "$SHARPEN_IMBALANCE_TOLERANCE" == 0.1 ]] || SHARPEN_LABEL+="_I$SHARPEN_IMBALANCE_TOLERANCE"
    [[ "$SHARPEN_GRAY_TOLERANCE" == 0.01 ]] || SHARPEN_LABEL+="_Y$SHARPEN_GRAY_TOLERANCE"
    if [[ "$REGULARIZATION" == helmholtz ]]; then
        [[ "$PROJECTION_GROWTH_RATE" == 0.3 ]] || SHARPEN_LABEL+="_P$PROJECTION_GROWTH_RATE"
        [[ "$PROJECTION_BETA_INITIAL" == 1.0 ]] || SHARPEN_LABEL+="_Q$PROJECTION_BETA_INITIAL"
    else
        [[ "$OBSTACLE_MAX_WEIGHT" == Inf ]] || SHARPEN_LABEL+="_W$OBSTACLE_MAX_WEIGHT"
    fi
fi

case "$PETSC_GAMG_SQUARE_GRAPH" in
    0|1) ;;
    *) echo "Invalid PETSC_GAMG_SQUARE_GRAPH: $PETSC_GAMG_SQUARE_GRAPH (choose 0 or 1)." >&2; exit 2 ;;
esac

# Cluster resources; override these through the submitting environment.
PARTITION=${PARTITION:-smp}
CPUS_PER_TASK=${CPUS_PER_TASK:-16}
# Empty overrides select total job RAM automatically below.
MEM_PER_JOB=${MEM_PER_JOB:-}
MEM_PER_CPU=${MEM_PER_CPU:-}
TIME_LIMIT=${TIME_LIMIT:-}       # Empty selects a limit by mesh/refinement.
CONSTRAINT=${CONSTRAINT-'[CPU_ARCH:avx512|CPU_ARCH:avx2]'}
MAIL_USER=${MAIL_USER:-}         # Empty means no email notifications.

if (( SMOKE )); then
    BENCHMARK_CASES=(MBB_sym)
    SOLVERS=(petsc)
    MAX_REF_LEVELS=(1)
    MESH_TYPES=(Hexahedra)
    ADAPTIVITY_OPTIONS=(true)
    DENSITY_MARKING_OPTIONS=(true)
    MAX_OPT_STEPS=5
    CPUS_PER_TASK=${SMOKE_CPUS:-2}
    if [[ -n "${SMOKE_MEM_PER_JOB:-}" || -n "${SMOKE_MEM_PER_CPU:-}" ]]; then
        MEM_PER_JOB=${SMOKE_MEM_PER_JOB:-}
        MEM_PER_CPU=${SMOKE_MEM_PER_CPU:-}
    fi
    TIME_LIMIT=${SMOKE_TIME_LIMIT:-0-00:30:00}
fi

if [[ -n "$MEM_PER_JOB" && -n "$MEM_PER_CPU" ]]; then
    echo "Set either MEM_PER_JOB or MEM_PER_CPU, not both." >&2
    exit 2
fi

# Provisional limits with headroom over measured hex levels 3/4 and extrapolated
# levels 5/6. Time is in minutes, memory in total GiB (independent of CPU count).
# Same limits for adaptive/nonadaptive runs; no assumed saving from adaptivity.
suggested_resource() {
    local mesh=$1 ref=$2 resource=$3 memory minutes value
    case "$ref" in
        1|2|3) memory=4; minutes=60 ;;
        4) memory=8; minutes=120 ;;
        5) memory=16; minutes=720 ;;
        6) memory=100; minutes=6000 ;;
        *) echo "No $resource estimate for level $ref; set MEM_PER_JOB/TIME_LIMIT explicitly." >&2; return 2 ;;
    esac
    case "$resource" in
        memory) value=$memory ;;
        time) value=$minutes ;;
    esac
    case "$mesh" in
        Hexahedra) ;;
        Voronoi) value=$(( (value * 5 + 3) / 4 )) ;; # +25%, rounded up
        *) echo "No $resource estimate for mesh $mesh; set MEM_PER_JOB/TIME_LIMIT explicitly." >&2; return 2 ;;
    esac
    if [[ "$resource" == memory ]]; then
        printf '%sG\n' "$value"
    else
        printf '%d-%02d:%02d:00\n' "$((value / 1440))" "$((value / 60 % 24))" "$((value % 60))"
    fi
}

if (( ! DRY_RUN )) && ! command -v sbatch >/dev/null 2>&1; then
    echo "sbatch is unavailable. Use --dry-run to generate scripts locally." >&2
    exit 1
fi

# Pin current PETSc defaults/overrides into the generated scripts.
PETSC_KEYS=(PETSC_CG_RTOL PETSC_CG_MAXIT PETSC_GAMG_THRESHOLD PETSC_GAMG_SQUARE_GRAPH PETSC_GAMG_RBM
    PETSC_GAMG_L1CHEB PETSC_GAMG_CHEB_EMIN PETSC_GAMG_CHEB_EMAX PETSC_GAMG_VIEW PETSC_VERBOSE)
PETSC_DEFAULTS=(1e-4 1000 0.01 1 1 0 0.1 1.0 0 1)

# mktemp provides a unique suite even when two submissions start simultaneously.
mkdir -p "$SCRIPT_DIR/jobs" "$SCRIPT_DIR/logs" "$SCRIPT_DIR/results"
JOB_DIR=$(mktemp -d "$SCRIPT_DIR/jobs/$(date +%Y%m%d-%H%M%S)_XXXXXX")
SUITE=$(basename "$JOB_DIR")
LOG_DIR="$SCRIPT_DIR/logs/$SUITE"
RESULTS_DIR="$SCRIPT_DIR/results/$SUITE"
# SLURM opens log files before running the script: parents must exist now.
mkdir -p "$LOG_DIR" "$RESULTS_DIR"
printf 'job_name\tjob_script\tsubmission\n' > "$JOB_DIR/submissions.tsv"

COUNT=0
for ref in "${MAX_REF_LEVELS[@]}"; do
for benchmark in "${BENCHMARK_CASES[@]}"; do
for solver in "${SOLVERS[@]}"; do
for mesh in "${MESH_TYPES[@]}"; do
for adapt in "${ADAPTIVITY_OPTIONS[@]}"; do
for density in "${DENSITY_MARKING_OPTIONS[@]}"; do
    NAME="toopt_${benchmark}_${solver}_${mesh}_r${ref}_a${adapt}_b${ADAPTIVITY_AT_START}_f${FLUX_SCHEME}_u${INTEGRATOR}_g${LABEL}_D${DIAG}_M${MOVE_LIMIT}_p${PROJECTION}${SHARPEN_LABEL}_B${BETA0}_E${ETA0}_lfalse_d${density}_s${MAX_OPT_STEPS}"
    JOB_SCRIPT="$JOB_DIR/$NAME.sh"
    if [[ -n "$MEM_PER_CPU" ]]; then
        MEMORY_OPTION=--mem-per-cpu
        MEMORY_VALUE=$MEM_PER_CPU
    else
        MEMORY_OPTION=--mem
        MEMORY_VALUE=${MEM_PER_JOB:-$(suggested_resource "$mesh" "$ref" memory)}
    fi
    JOB_TIME_LIMIT=${TIME_LIMIT:-$(suggested_resource "$mesh" "$ref" time)}
    ARGS=(-c "$benchmark" --solver "$solver" -r "$ref" -m "$mesh"
        -a "$adapt" -b "$ADAPTIVITY_AT_START" --flux_scheme "$FLUX_SCHEME" --laplace_rescale false
        --integrator "$INTEGRATOR" --regularization "$REGULARIZATION" --scaling "$SCALING"
        --diag "$DIAG" --move_limit "$MOVE_LIMIT" --projection "$PROJECTION"
        --sharpen_imbalance_tolerance "$SHARPEN_IMBALANCE_TOLERANCE"
        --sharpen_gray_tolerance "$SHARPEN_GRAY_TOLERANCE"
        --projection_growth_rate "$PROJECTION_GROWTH_RATE"
        --projection_beta_initial "$PROJECTION_BETA_INITIAL"
        --obstacle_max_weight "$OBSTACLE_MAX_WEIGHT"
        --beta0 "$BETA0" --eta0 "$ETA0"
        -d "$density" -s "$MAX_OPT_STEPS")
    {
        printf '#!/bin/bash -l\n'
        printf '#SBATCH --job-name=%s\n' "$NAME"
        printf '#SBATCH --nodes=1\n#SBATCH --ntasks=1\n'
        printf '#SBATCH --cpus-per-task=%s\n' "$CPUS_PER_TASK"
        printf '#SBATCH %s=%s\n' "$MEMORY_OPTION" "$MEMORY_VALUE"
        printf '#SBATCH --time=%s\n#SBATCH --partition=%s\n' "$JOB_TIME_LIMIT" "$PARTITION"
        if [[ -n "$CONSTRAINT" ]]; then printf '#SBATCH --constraint=%s\n' "$CONSTRAINT"; fi
        if [[ -n "$MAIL_USER" ]]; then
            printf '#SBATCH --mail-user=%s\n#SBATCH --mail-type=END,FAIL\n' "$MAIL_USER"
        fi
        printf '#SBATCH --output="%s/%s_%%j.out"\n' "$LOG_DIR" "$NAME"
        printf '#SBATCH --error="%s/%s_%%j.err"\n' "$LOG_DIR" "$NAME"
        printf '\nPROJECT_ROOT=%q\nRESULTS_BASE=%q\n' "$PROJECT_ROOT" "$RESULTS_DIR/$NAME"
        printf 'ARGS=('; printf ' %q' "${ARGS[@]}"; printf ' )\n'
        for i in "${!PETSC_KEYS[@]}"; do
            key=${PETSC_KEYS[$i]}
            printf 'export %s=%q\n' "$key" "${!key-${PETSC_DEFAULTS[$i]}}"
        done
        cat "$SCRIPT_DIR/job_template.sh"
    } > "$JOB_SCRIPT"
    bash -n "$JOB_SCRIPT"
    if (( DRY_RUN )); then
        SUBMISSION=dry-run
    else
        SUBMISSION=$(sbatch --parsable "$JOB_SCRIPT")
    fi
    printf '%s\t%s\t%s\n' "$NAME" "$JOB_SCRIPT" "$SUBMISSION" >> "$JOB_DIR/submissions.tsv"
    echo "$SUBMISSION: $NAME (integrator=$INTEGRATOR, regularization=$REGULARIZATION, scaling=$SCALING, diag=$DIAG, move_limit=$MOVE_LIMIT, projection=$PROJECTION${SHARPEN_LABEL:+ ($SHARPEN_LABEL)}, beta0=$BETA0, eta0=$ETA0, $MEMORY_OPTION=$MEMORY_VALUE, --time=$JOB_TIME_LIMIT)"
    COUNT=$((COUNT + 1))
done; done; done; done; done; done

echo "$COUNT jobs; scripts: $JOB_DIR"
echo "Logs: $LOG_DIR"
echo "Results: $RESULTS_DIR"
