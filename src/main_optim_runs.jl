ENV["OMP_NUM_THREADS"] = Threads.nthreads()
using MKL
using Ju3VEM
using Ju3VEM.FixedSizeArrays
using StaticArrays
using LinearAlgebra
using SparseArrays
using Chairmarks
import Ju3VEM.FR as FR
using Statistics
using Random
using Bumper
using TimerOutputs
using OrderedCollections
using Dates
using Bumper
using JLD2
using Infiltrator
using Dates: today
using Pardiso
using HYPRE
using PETSc
using MPI
# HYPRE.Init defaults to ONE OpenMP thread and overrides OMP_NUM_THREADS; ask for the
# Julia thread count instead (HYPRE_NUM_THREADS overrides, e.g. 1 for serial).
HYPRE.Init(; nthreads = parse(Int, get(ENV, "HYPRE_NUM_THREADS", string(Threads.nthreads()))))
println("HYPRE OpenMP threads: ", HYPRE.NumThreads())
const to = TimerOutput()
const ps = MKLPardisoSolver()
set_matrixtype!(ps, 2)
set_nprocs!(ps, Threads.nthreads()) # Sets the number of threads to use



include("utils/amg_utils.jl")
include("utils/petsc_utils.jl")
include("utils/general_utils.jl")
include("hash_output.jl")
args = parse_commandline()
const LINEAR_SOLVER = args["solver"]::Symbol   # :petsc (CG + GAMG) or :hypre (PCG + BoomerAMG)
LINEAR_SOLVER === :petsc && petsc_init!()
include("mat_states.jl")
include("laplace_operator.jl")
include("compute_displacement.jl")
include("bisection.jl")
include("utils/mesh_processing_utils.jl")
include("refinement_utils/estiamte_element_error.jl")
include("postprocessing/sim_data.jl")
include("postprocessing/topopt_vtk_export.jl")
include("optim_run.jl")
include("get_sparsity_pattern.jl")
include("utils/temp_utils.jl") #TODO: move into Ju3VEM
include("utils/benchmark_meshes.jl")

const K = 1
const U = 3

MAX_OPT_STEPS = args["max_opt_steps"]
MAX_REF_LEVEL = args["max_ref_level"]
MeshType = args["mesh_type"]
do_adaptivity = args["do_adaptivity"]
do_adaptivity_at_the_start = args["do_adaptivity_at_the_start"]
b_case = args["b_case"]
rhs_fun = args["rhs_fun"]
density_marking = args["density_marking"]




println("Optimization level: ", Base.JLOptions().opt_level)
println("Inline: ", Base.JLOptions().can_inline)
println("Check bounds: ", Base.JLOptions().check_bounds)
println("Julia version: ", VERSION)
println("Julia executable: ", Base.julia_cmd())
println("BLAS vendor: ", BLAS.vendor())
println("BLAS config: ", BLAS.get_config())


println("Running simulation with:")
println("MAX_OPT_STEPS: $MAX_OPT_STEPS")
println("MAX_REF_LEVEL: $MAX_REF_LEVEL")
println("MeshType: $MeshType")
println("do_adaptivity: $do_adaptivity")
println("do_adaptivity_at_the_start: $do_adaptivity_at_the_start")
println("b_case: $b_case")
println("rhs_fun: $rhs_fun")
println("density_marking: $density_marking")
println("error_estimator: ", args["error_estimator"])
println("pu_marking_exponent: ", args["pu_marking_exponent"])
println("flux_scheme: ", args["flux_scheme"])
println("regularization: ", args["regularization"])
println("scaling: ", args["scaling"])
println("integrator: ", args["integrator"])
println("diag: ", args["diag"])
println("move_limit: ", args["move_limit"])
println("projection: ", args["projection"])
println("filter_radius: ", args["filter_radius"])
println("beta0: ", args["beta0"])
println("eta0: ", args["eta0"])
println("Linear solver: $LINEAR_SOLVER")
println("Number of threads: $(Threads.nthreads())")
println("Number of BLAS threads: $(BLAS.get_num_threads())")
println("Number of Paridso threads: $(get_nprocs(ps))")
println("Active project: ", Base.active_project())


function main(
    MAX_OPT_STEPS::Int,
    MAX_REF_LEVEL::Int,
    MeshType::Symbol,
    do_adaptivity::Bool,
    do_adaptivity_at_the_start::Bool,
    density_marking::Bool,
    rhs_fun::F,
    b_case::Symbol) where {F<:Function}

    

    setting_hash = generate_setting_hash()

    n = 4
    l_beam, ly, lz, nx, ny, nz, ρ_init = if b_case == :MBB_sym
        3.0, 0.5, 1.0, 3n, div(n, 2), n, 0.15
    elseif b_case == :Cantilever_sym
        2.0, 0.5, 1.0, 2n, div(n, 2), n, 0.15
    elseif b_case == :Bending_Beam_sym
        3.0, 0.5, 1.0, 3n, div(n, 2), n, 0.15
    elseif b_case == :simple_lever
        3.0, 0.5, 3.0, 3n, div(n, 2), 3n,0.15
    elseif b_case == :pressure_plate
        3.0,3.0,1.0,3n,3n,n,0.10
    elseif b_case == :L_cantilever
        2.0, 2.0, 0.5, 2n, 2n, div(n,2), 0.15
    else
        error("Invalid b_case: $b_case")
    end

    function build_mesh(ref_level::Int)
        # Not named `mesh`: that would be the variable of the enclosing function.
        base = create_benchmark_mesh(b_case, MeshType,
            l_beam, ly, lz, nx, ny, nz, StandardEl{K})
        (do_adaptivity_at_the_start || !do_adaptivity) || return base
        for _ in 1:(ref_level-1)
            for element in RootIterator{4}(base.topo)
                _refine!(element, base.topo)
            end
        end
        return Mesh(base.topo, StandardEl{1}())
    end

    (do_adaptivity_at_the_start || !do_adaptivity) && println("Refining mesh to the finest level")
    mesh = build_mesh(MAX_REF_LEVEL)




    n_els = count(is_active_root, get_volumes(mesh.topo))
    println("Number of elements: $n_els")
    n_nodes = count(is_active, get_nodes(mesh.topo))
    println("Number of nodes: $n_nodes")



    E = 210.e03
    ν = 0.33
    λ, μ = E_ν_to_lame(E, ν)
    mat_law = Helmholtz{3,3}(Ψlin_totopt, (λ, μ, 1.0))

    χmin = 1e-03
    η0 = args["eta0"]
    sim_pars = SimPars(mat_law, λ, μ, χmin, η0, args["beta0"], ρ_init)

    # Get project root directory (robust to where script is called from)
    project_root = dirname(@__DIR__)
    results_root = abspath(get(ENV, "TOOPT_RESULTS_DIR", joinpath(project_root, "Results")))
    mkpath(joinpath(results_root, "SimData"))
    folder_name = "$(string(b_case))_$(today())_$(setting_hash)"
    println("The folder name is $folder_name")

    run(mesh, vtk_folder_name, max_opt_steps, max_ref_level, take_snapshots_at) = run_optimization(
        mesh,
        rhs_fun,
        sim_pars,
        vtk_folder_name=vtk_folder_name,
        MAX_OPT_STEPS=max_opt_steps,
        MAX_REF_LEVEL=max_ref_level,
        density_marking=density_marking,
        error_estimator=args["error_estimator"],
        pu_marking_exponent=args["pu_marking_exponent"],
        flux_scheme=args["flux_scheme"],
        regularization=args["regularization"],
        scaling=args["scaling"],
        integrator=args["integrator"],
        diag=args["diag"],
        move_limit=args["move_limit"],
        projection=args["projection"],
        filter_radius=args["filter_radius"],
        density_substeps=args["density_substeps"],
        filter_tolerance=args["filter_tolerance"],
        density_activity_tolerance=args["density_activity_tolerance"],
        take_snapshots_at=take_snapshots_at,
        do_adaptivity=do_adaptivity,
        b_case=b_case
    )

    # Warm-up: the same run on a small mesh compiles the code, so that the first step
    # of the real run is free of compile time and usable as a speed test of the node.
    # Its output is discarded and the timer restarts. TOOPT_WARMUP=0 skips it.
    if get(ENV, "TOOPT_WARMUP", "1") != "0"
        warmup_level = min(2, MAX_REF_LEVEL)
        t_warmup = time()
        mktempdir() do dir
            redirect_stdout(devnull) do
                run(build_mesh(warmup_level), joinpath(dir, "vtk"), 4, warmup_level, Int[1])
            end
        end
        @printf("Warm-up run (level %d, 4 steps): %.1f s\n", warmup_level, time() - t_warmup)
        reset_timer!(to)
    end

    println("="^100)
    println("Starting optimization")
    println("="^100)
    @time sim_results = run(mesh, joinpath(results_root, "vtk", "Adaptive_Runs", folder_name),
        MAX_OPT_STEPS, MAX_REF_LEVEL, Int[1, 10, 20, 30, 50, 100, 200])



    show(to)
    print_first_steps(sim_results)


    println("The folder hash is $(setting_hash)")
    jld2_path = joinpath(results_root, "SimData", folder_name * ".jld2")

    @save jld2_path sim_results ARGS
    export_sim_data_for_latex(sim_results, joinpath(results_root, "SimData", folder_name * ".csv"))
end

main(
    MAX_OPT_STEPS, MAX_REF_LEVEL,
    MeshType, do_adaptivity,
    do_adaptivity_at_the_start,
    density_marking,
    rhs_fun, b_case) 
