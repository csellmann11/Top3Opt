# Plain include entry for reusable density kernels; no module or global solver.
isdefined(@__MODULE__, :DensityOptions) || include("regularization/load.jl")

"""Mechanical descent force per unit cell volume, with displacement held fixed."""
function compute_driving_force!(p,energy,states::DesignVarInfo)
    @inbounds for i in eachindex(p,energy,states.χ_vec)
        p[i] = 3states.χ_vec[i]^2*energy[i]
    end
    return p
end

struct DensityMechanicalWorkspace{C}
    energy::Vector{Float64}
    driving::Vector{Float64}
    dofs::C
end
DensityMechanicalWorkspace(n) = DensityMechanicalWorkspace(zeros(n),zeros(n),CachedVector(Int))

function compute_strain_energy!(
    Ψvec::Vector{Float64},
    dofs,
    dh::DofHandler{D,U},
    eldata_col::Dict{Int,<:ElData},
    u::AbstractVector{Float64},
    states::DesignVarInfo{D}, 
    sim_pars::SimPars) where {D,U}
    mat_law = sim_pars.mat_law

    resize!(Ψvec,length(states.χ_vec))
    base = get_base(BaseInfo{3,1,3}())
    el_ids = states.el_id_to_state_id.keys # active elements in state order
    pars = (sim_pars.λ,sim_pars.μ,1.0)

    # Cells are independent: each task reads `u` and writes its own entries of Ψvec.
    Threads.@threads for chunk in index_chunks(eachindex(el_ids))
        for state_id in chunk
            elem_data = eldata_col[el_ids[state_id]]
            uπ = projected_displacement(base,elem_data,dh,u)
            # h is the VEM scaling length (cell diameter)
            ∇u = ∇x(uπ,elem_data.hvol,zero(states.x_vec[state_id]))
            Ψvec[state_id] = eval_psi_fun(mat_law,∇u,pars)
        end
    end
    Ψvec
end

"""
Polynomial projection of the displacement on one element: component c has the
coefficients `proj_s * u_c`, with u_c the nodal values of that component.
"""
function projected_displacement(base::Ju3VEM.VEMGeo.PolynomialBase{D,O,U,L},
        elem_data::ElData,dh::DofHandler{D,U},u::AbstractVector{Float64}) where {D,O,U,L}
    proj_s = elem_data.proj_s
    coeffs = zero(SMatrix{L,U,Float64})
    @inbounds for (j,node_id) in enumerate(elem_data.node_ids)
        dofs = dh.dof_mapping[node_id]
        column = SVector{L,Float64}(ntuple(l -> proj_s[l,j],Val(L)))
        coeffs += column * SVector{U,Float64}(ntuple(c -> u[dofs[c]],Val(U)))'
    end
    return component_polynomials(coeffs,base)
end
# Separate function: `coeffs` is reassigned above and must not be captured there.
component_polynomials(coeffs::SMatrix{L,U},base) where {L,U} = SVector{U}(ntuple(
    c -> Ju3VEM.VEMGeo.Polynomial(SVector{L,Float64}(ntuple(l -> coeffs[l,c],Val(L))),base.base),Val(U)))



function compute_strain_energy(dh,eldata_col,u,states,sim_pars)
    return compute_strain_energy!(zeros(length(states.χ_vec)),CachedVector(Int),
        dh,eldata_col,u,states,sim_pars)
end

"""Size of the finest cell the run can reach: the smallest h_K/2^(max_ref_level - level_K)
over the cells, h_K = cbrt(cell volume). It does not change under mesh adaptation of
hexahedra (a refinement halves h_K and raises the level by one)."""
function finest_cell_size(cv,states,max_ref_level)
    volumes = get_volumes(cv.mesh.topo)
    return minimum(states.h_vec[state_id]/2.0^(max_ref_level-volumes[el_id].refinement_level)
        for (el_id,state_id) in states.el_id_to_state_id)
end

"""Build on mesh changes only. Helmholtz retains its work arrays across remeshing.
A new gradient cache starts without secant damping history.

All regularizations share the per-cell coefficient 2*beta0*h_i^2: the gradient
penalties use it as beta_i, Helmholtz as r²_i. A positive `radius` overrides
Helmholtz with a uniform physical radius; zero keeps the beta0 scaling.
The regularization length is h_i = cbrt(cell volume), the edge length on cubes.
A number `hmin` replaces h_i on every cell: the global coefficient 2*beta0*hmin^2 of the
thesis runs (`finest_cell_size`); both agree on a uniform mesh of the finest level.
"""
function prepare_density_cache(cache,cv,states,pars,options,radius;hmin=nothing)
    helmholtz = options.regularization == :helmholtz
    # A cache of the same kind lends its storage to the rebuilt one.
    reuse = (helmholtz ? cache isa HelmholtzCache : cache isa DensityCache) ? cache : nothing
    faces = reuse === nothing ? build_tpfa_faces(cv,states) :
        build_tpfa_faces(cv,states,reuse.faces,reuse.assembly)
    beta = [2pars.β0*(hmin === nothing ? h : hmin)^2 for h in states.h_vec]
    if helmholtz
        radius2 = radius > 0 ? fill(Float64(radius)^2,length(beta)) : beta
        return reuse === nothing ? HelmholtzCache(faces,radius2) : rebuild_filter!(reuse,faces,radius2)
    end
    return reuse === nothing ? DensityCache(faces,beta) : rebuild_density!(reuse,faces,beta)
end

function map_design!(states,cache::DensityCache,projection,options)
    projection_apply!(states.χ_vec,projection,states.design_vec)
    return nothing
end
function map_design!(states,cache::HelmholtzCache,projection,options)
    map_filtered_design!(states.χ_vec,states.design_vec,cache,projection;
        tolerance=options.filter_tolerance)
    return nothing
end

"""Advance design with reusable force/energy buffers.

Returns the update result: the physical activity mask `changed` and the
move-limit counter `move_limited` (cells ending a substep on a box bound
tighter than [lower, 1], summed over the substeps).
"""
function state_update!(states::DesignVarInfo,cv::CellValues,pars::SimPars,
        cache,u,eldata_col;options=DensityOptions(),density_projection=nothing,
        workspace=DensityMechanicalWorkspace(length(states.χ_vec)))
    resize!(workspace.driving,length(states.χ_vec))
    compute_strain_energy!(workspace.energy,workspace.dofs,cv.dh,eldata_col,u,states,pars)
    refresh!(p) = compute_driving_force!(p,workspace.energy,states)
    if cache isa HelmholtzCache
        result = advance_filtered_design!(states.design_vec,states.χ_vec,workspace.driving,
            refresh!,cache;options,eta0=pars.η0,rho=pars.ρ_init,lower=pars.χmin,density_projection)
    else
        result = advance_density!(states.design_vec,workspace.driving,refresh!,cache;
            options,eta0=pars.η0,rho=pars.ρ_init,lower=pars.χmin,
            physical=states.χ_vec,density_projection)
    end
    return result
end

"""Prepare the next projection strength, remap, and include continuation in activity.
A beta step changes the design-to-force map, so the secant damping history is reset.
"""
function advance_projection!(states,cache,projection,options,objective;allow_advance=true)
    changed = projection_advance!(projection,objective;allow_advance)
    if changed
        reset_secant!(cache)
        # Continuation changes only the scalar projection, not the filter input.
        input = cache isa HelmholtzCache ? cache.filtered : states.design_vec
        projection_apply!(states.χ_vec,projection,input)
        mark_physical_activity!(cache.changed,states.χ_vec,cache.activity_reference,options)
    end
    return changed
end
