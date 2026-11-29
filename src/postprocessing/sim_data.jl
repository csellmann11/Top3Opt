using Dates
using Printf
using Ju3VEM.FixedSizeArrays
@kwdef mutable struct SimulationTimes 
    solve_time       ::Float64 = 0.0
    assembly_time    ::Float64 = 0.0
    state_update_time::Float64 = 0.0
    adaptivity_time  ::Float64 = 0.0
    total_time       ::Float64 = 0.0
end


@kwdef mutable struct SimulationResults{H<:Helmholtz,D}

    sim_data         ::DateTime = now()
    max_ref_level    ::Int
    max_opt_steps    ::Int
    sim_pars         ::SimPars{H}

    conv_n_iter      ::Int = 0
    sim_times_conv_iter::SimulationTimes = SimulationTimes()

    simulation_times ::SimulationTimes = SimulationTimes()
    # Times of the first two optimization steps (see record_step_times!).
    first_steps      ::Vector{NamedTuple} = NamedTuple[]

    mod             ::Vector{Float64} = Float64[]
    strain_energy    ::Vector{Float64} = Float64[]
    number_of_states ::Vector{Int} = Int[]
    number_of_dofs   ::Vector{Int} = Int[]

    regularization   ::Symbol = :gradient
    scaling          ::Symbol = :mean
    integrator       ::Symbol = :explicit
    diag             ::Bool = false
    move_limit       ::Float64 = Inf
    filter_radius    ::Float64 = 0.0
    error_estimator  ::Symbol = :sdwr
    pu_marking_exponent::Float64 = 1.0
    error_history    ::Vector{NamedTuple} = NamedTuple[]
    projection_history::Vector{NamedTuple} = NamedTuple[]
    density_history  ::Vector{NamedTuple} = NamedTuple[]
    final_strain_energy::Float64 = NaN
    final_design     ::Vector{Float64} = Float64[]
    final_density    ::Vector{Float64} = Float64[]
    final_volumes    ::Vector{Float64} = Float64[]

    el_error_at_snapshots::Vector{Dict{Int,Float64}} = Vector{Dict{Int,Float64}}()
    states_at_snapshots::Vector{DesignVarInfo{D}} = Vector{DesignVarInfo{D}}()
    topology_nodes_at_snapshots::Vector{Vector{SVector{D,Float64}}} = Vector{Vector{SVector{D,Float64}}}()
    topology_connectivity_at_snapshots::Vector{Matrix{Vector{FixedSizeVectorDefault{Int}}}} = Vector{Matrix{Vector{FixedSizeVectorDefault{Int}}}}()

end


function SimulationResults(
    max_ref_level::Int,
    max_opt_steps::Int,
    sim_pars::SimPars{H},
    ::Val{D}
) where {H<:Helmholtz,D}


    return SimulationResults{H,D}(
        max_ref_level=max_ref_level,
        max_opt_steps=max_opt_steps,
        sim_pars=sim_pars
    )

    # sim_data            = now()
    # mod                 = Float64[]
    # strain_energy       = Float64[]
    # number_of_states    = Int[]
    # number_of_dofs      = Int[]
    # el_error_at_snapshots = Vector{Dict{Int,Float64}}()
    # states_at_snapshots   = Vector{DesignVarInfo{D}}()
    # topology_nodes_at_snapshots = Vector{Vector{SVector{D,Float64}}}()
    # topology_connectivity_at_snapshots = Vector{Matrix{Vector{FixedSizeVectorDefault{Int}}}}()

    # simulation_times = SimulationTimes()

    # SimulationResults(sim_data,max_ref_level,
    #     max_opt_steps,sim_pars,simulation_times,mod, 
    #     strain_energy,number_of_states,number_of_dofs,
    #     el_error_at_snapshots,states_at_snapshots,topology_nodes_at_snapshots,topology_connectivity_at_snapshots)
end

function update_sim_data!(
    sim_data::SimulationResults,
    mod::Float64,
    strain_energy::Float64,
    number_of_states::Int,
    number_of_dofs::Int)

    push!(sim_data.mod,mod)
    push!(sim_data.strain_energy,strain_energy)
    push!(sim_data.number_of_states,number_of_states)
    push!(sim_data.number_of_dofs,number_of_dofs)
end

"""
    print_first_steps(sim_data::SimulationResults)

Print the times of the first optimization steps next to the run totals. All times in
seconds; `lin_setup`/`lin_solve` are the native solver times, `solver` also holds the
matrix conversion.
"""
function print_first_steps(sim_data::SimulationResults)
    println("\nCalibration: first optimization steps (seconds)")
    @printf("%-6s %9s %11s %5s %10s %10s %10s %10s %10s %10s %10s\n",
        "step","n_dofs","nnz","its","lin_setup","lin_solve","solver","assembly","state_upd","adaptivity","total")
    for s in sim_data.first_steps
        @printf("%-6d %9d %11d %5d %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f\n",
            s.step,s.n_dofs,s.nnz,s.iterations,s.linear_setup,s.linear_solve,
            s.solver,s.assembly,s.state_update,s.adaptivity,s.total)
    end
    t = sim_data.simulation_times
    @printf("%-6s %9s %11s %5s %10s %10s %10.3f %10.3f %10.3f %10.3f %10.3f\n",
        "run","","","","","",t.solve_time,t.assembly_time,t.state_update_time,t.adaptivity_time,t.total_time)
    flush(stdout)
end

"""
    export_sim_data_for_latex(sim_data::SimulationResults, filepath::String)

Export simulation results to a CSV file for use with LaTeX/pgfplots.
The CSV file contains columns: step, mod, relative_strain_energy, number_of_states, number_of_dofs
Strain energy is normalized by dividing all values by the first value.
"""
function export_sim_data_for_latex(sim_data::SimulationResults, filepath::String)
    n_steps = length(sim_data.mod)
    
    # Get the first strain energy value for normalization
    first_strain_energy = sim_data.strain_energy[1]
    
    open(filepath, "w") do io
        # Write header
        println(io, "step,mod,relative_strain_energy,number_of_states,number_of_dofs")
        
        # Write data rows
        for i in 1:n_steps
            rel_strain_energy = sim_data.strain_energy[i] / first_strain_energy
            println(io, "$i,$(sim_data.mod[i]),$rel_strain_energy,$(sim_data.number_of_states[i]),$(sim_data.number_of_dofs[i])")
        end
    end
    
    @info "Simulation data exported to $filepath"
    return filepath
end