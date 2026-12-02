using ArgParse 


function def_rhs_fun(x)
    SA[0.0, 0.0, 0.0]
end
pu3d_body_iszero(::typeof(def_rhs_fun)) = true

"""Parse the driver options. Removed names (`--update_mode`, `--regularization
mean|local_max|local_lambda|local_free`) are rejected; `exc_handler` lets tests catch errors."""
function parse_commandline(argv=ARGS;exc_handler=ArgParse.default_handler)
    s = ArgParseSettings(;exc_handler)
    @add_arg_table! s begin
        "--max_opt_steps","-s"
            help = "Maximum number of optimization steps"
            arg_type = Int
            default  = 300
        "--max_ref_level","-r"
            help = "Maximum refinement level"
            arg_type = Int
            default  = 3
        "--mesh_type","-m"
            help = "Mesh type"
            arg_type = Symbol
            default  = :Hexahedra # :Hexahedra # :Voronoi
        "--do_adaptivity","-a"
            help = "Boolean to determine if adaptivity is enabled"
            arg_type = Bool
            default  = false
        "--do_adaptivity_at_the_start","-b"
            help = "if true, the mesh is refined to the finest level at the start"
            arg_type = Bool
            default  = true
        "--b_case","-c"
            help = "Case name"
            arg_type = Symbol
            default  = :MBB_sym #[:simple_lever,:MBB_sym,:Cantilever_sym,:Bending_Beam_sym,:pressure_plate,:L_cantilever]
        "--density_marking","-d"
            help = "Toogle if elements are marked for refinement if density is growing"
            arg_type = Bool
            default  = true
        "--error_estimator"
            help = "Adaptive error indicator: sdwr or pu_dwr"
            arg_type = Symbol
            default = :sdwr
        "--pu_marking_exponent"
            help = "PU-DWR marking weight: cell volume times physical density to this power"
            arg_type = Float64
            default = 1.0
        "--laplace_rescale","-l"
            help = "Deprecated compatibility option; TPFA does not use Laplace rescaling"
            arg_type = Bool
            default  = true
        "--flux_scheme"
            help = "Face-gradient approximation (tpfa only)"
            arg_type = Symbol
            default = :tpfa
            range_tester = x -> x == :tpfa
        "--regularization"
            help = "Density regularization: gradient (gradient penalty) or helmholtz (filter)"
            arg_type = Symbol
            default = :gradient
        "--scaling"
            help = "Gradient-penalty boost: mean, local_max, local_lambda or local_free (both explicit only)"
            arg_type = Symbol
            default = :mean
        "--integrator"
            help = "Density update: explicit (automatic CFL substeps) or semi_implicit (gradient penalty only)"
            arg_type = Symbol
            default = :explicit
        "--diag"
            help = "Secant reaction damping of the gradient-penalty update"
            arg_type = Bool
            default = false
        "--move_limit"
            help = "Per-cell move limit: |x^3 - x_old^3| <= move_limit*dt in every substep, a box in the volume projection; Inf disables it"
            arg_type = Float64
            default = Inf
            range_tester = x -> x > 0
        "--projection"
            help = "Enable volume-preserving smooth projection with automatic continuation"
            arg_type = Bool
            default = false
        "--beta0"
            help = "Regularization strength beta0; the coefficient is 2*beta0*hmin^2 on every cell, hmin = size of the finest cell the run can reach. beta0 = 1 is the value above which a one-cell 0->1 interface cannot be stationary under local_max"
            arg_type = Float64
            default = 3.0
            range_tester = x -> isfinite(x) && x >= 0
        "--eta0"
            help = "Viscosity eta0 of the density update; larger values give smaller density steps"
            arg_type = Float64
            default = 15.0
            range_tester = x -> isfinite(x) && x > 0
        "--filter_radius"
            help = "Uniform Helmholtz radius override; zero uses r²_i = 2*beta0*h_i^2 like the gradient penalties"
            arg_type = Float64
            default = 0.0
            range_tester = x -> isfinite(x) && x >= 0
        "--density_substeps"
            help = "Density substeps: zero (default) takes the explicit gradient substeps from the measured CFL limit (one semi-implicit step) and one Helmholtz design step; n > 0 caps the substep length at 1/n"
            arg_type = Int
            default = 0
            range_tester = x -> x >= 0
        "--filter_tolerance"
            help = "Relative tolerance for Helmholtz forward/adjoint solves"
            arg_type = Float64
            default = 1e-12
            range_tester = x -> isfinite(x) && 0 < x < 1
        "--density_activity_tolerance"
            help = "Absolute physical-density change used by adaptive mesh marking"
            arg_type = Float64
            default = 1e-3
            range_tester = x -> isfinite(x) && 0 <= x <= 1
        "--rhs_fun","-f"
            help = "Right hand side function"
            arg_type = Function
            default  = def_rhs_fun 
        "--solver"
            help = "Linear solver backend: petsc (CG + GAMG with rigid-body near-null space) or hypre (PCG + BoomerAMG)"
            arg_type = Symbol
            default  = :petsc
    end
    args = parse_args(argv,s)
    args["error_estimator"] in (:sdwr, :pu_dwr) ||
        throw(ArgumentError("error_estimator must be sdwr or pu_dwr"))
    isfinite(args["pu_marking_exponent"]) && args["pu_marking_exponent"] >= 0 ||
        throw(ArgumentError("pu_marking_exponent must be finite and nonnegative"))
    regularization,scaling,integrator = args["regularization"],args["scaling"],args["integrator"]
    regularization in (:mean,:local_max,:local_lambda,:local_free) && throw(ArgumentError(
        "--regularization $regularization was removed; use --regularization gradient --scaling $regularization"))
    regularization in (:gradient,:helmholtz) ||
        throw(ArgumentError("regularization must be gradient or helmholtz"))
    scaling in (:mean,:local_max,:local_lambda,:local_free) ||
        throw(ArgumentError("scaling must be mean, local_max, local_lambda, or local_free"))
    integrator in (:explicit,:semi_implicit) ||
        throw(ArgumentError("integrator must be explicit or semi_implicit"))
    scaling in (:local_lambda,:local_free) && integrator != :explicit &&
        throw(ArgumentError("$scaling needs the current multiplier in the boost; choose --integrator explicit"))
    if regularization == :helmholtz
        integrator == :explicit ||
            throw(ArgumentError("Helmholtz uses an explicit design update; choose --integrator explicit"))
        scaling == :mean || throw(ArgumentError("Helmholtz has no local boost; choose --scaling mean"))
        args["diag"] && throw(ArgumentError("--diag applies to the gradient penalty only"))
    end
    return args
end


function get_simulation_times(to::TimerOutput)
    sim_times = SimulationTimes() 
    sim_times.solve_time = TimerOutputs.time(to["compute_displacement"]["solver"])/(1e09)
    sim_times.assembly_time = TimerOutputs.time(to["compute_displacement"]["assembly"])/(1e09)
    sim_times.state_update_time = TimerOutputs.time(to["state_update"])/(1e09)
    try
        sim_times.adaptivity_time = TimerOutputs.time(to["adaptivity"])/(1e09)
    catch
        sim_times.adaptivity_time = 0.0
    end
    # Wall time since the timer was created or last reset.
    sim_times.total_time = TimerOutputs.tottime(to)/(1e09)
    return sim_times
end

# Normally defined with the solvers (utils/amg_utils.jl); a driver with its own
# `solve_lse` leaves the record at zero.
if !isdefined(@__MODULE__, :LAST_SOLVE)
    const LAST_SOLVE = Ref((n=0, nnz=0, iterations=0, setup=0.0, solve=0.0))
end

"""
    record_step_times!(sim_results, to, step, previous) -> SimulationTimes

Append the times of optimization step `step` (the cumulative timer minus `previous`)
and the data of its linear solve to `sim_results.first_steps`. Called at the start of
the following step, so the adaptation that closes `step` is included. On a given
refinement level step 1 solves the same system in every run, which makes these
records a speed test of the node the job ran on.
"""
function record_step_times!(sim_results, to::TimerOutput, step::Int, previous)
    now_times = get_simulation_times(to)
    last = LAST_SOLVE[]
    push!(sim_results.first_steps, (
        step = step,
        n_dofs = last.n,
        nnz = last.nnz,
        iterations = last.iterations,
        linear_setup = last.setup,
        linear_solve = last.solve,
        solver = now_times.solve_time - previous.solve_time,
        assembly = now_times.assembly_time - previous.assembly_time,
        state_update = now_times.state_update_time - previous.state_update_time,
        adaptivity = now_times.adaptivity_time - previous.adaptivity_time,
        total = now_times.total_time - previous.total_time))
    return now_times
end
