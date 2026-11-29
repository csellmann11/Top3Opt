using IterativeSolvers, AlgebraicMultigrid
using Ju3VEM.VEMUtils.Octavian: matmul!
isdefined(@__MODULE__,:pu3d_body_load!) || include("body_loads.jl")
isdefined(@__MODULE__,:SparsityWorkspace) || include("get_sparsity_pattern.jl")
isdefined(@__MODULE__,:index_chunks) || include("utils/threading.jl")

#### INFO: 2nd try 

struct ElData{D}
    el_id ::Int 
    proj_s::FixedSizeMatrixDefault{Float64}
    proj  ::FixedSizeMatrixDefault{Float64}
    node_ids ::FixedSizeVectorDefault{Int}
    
    γ_stab ::Float64
    hvol   ::Float64
    volume ::Float64
    bc     ::SVector{D,Float64}
end

function collect_nodes_by_order(map::Dict{I,<:Integer}) where I <: Integer
    node_ids = FixedSizeVector{I}(undef,length(map))
    for (node_id,i) in map
        node_ids[i] = node_id
    end
    return node_ids
end


function build_k_poly_space(
    mat_law::H,
    pars::Tuple{Float64,Float64,Float64}
) where H<:Helmholtz
 
    base3d = get_base(BaseInfo{3,1,3}())

    ℂ0 = eval_hessian(mat_law,zero(SMatrix{3,3,Float64,9}),pars)
    ∇x_base = SVector{length(base3d)}(∇(m,1.0)(SA[0.0,0.0,0.0]) for m in base3d)
    k_poly_space = MMatrix{length(base3d),length(base3d),Float64} |> zero
    for (i,∇mx) in enumerate(∇x_base)
        ∇mxℂ0 = ℂ0 ⊡₂ ∇mx
        for (j,∇nx) in enumerate(∇x_base)
            k_poly_space[i,j] += ∇mxℂ0 ⋅ ∇nx
        end
    end
    return SMatrix(k_poly_space)
end


function project_matrix!(
    dest::AbstractMatrix{Float64},
    g::AbstractMatrix{Float64},
    proj::AbstractMatrix{Float64}
    )

    @no_escape begin
        destretch_cache = @alloc(Float64,size(proj,1),size(proj,2))
        mul_cache       = @alloc(Float64,size(g,1),size(proj,2))
        Ju3VEM.VEMGeo.destretch!(destretch_cache,stretch(proj,Val(U)))
        mul!(mul_cache,g,destretch_cache)
        matmul!(dest,destretch_cache',mul_cache)
    end
    dest
end

"""
Element stiffness from the projectors: the consistency term
`proj_s' * k_poly_space * proj_s * volume/hvol^2 * χ^3` plus the stabilization
`hvol*γ * (I - proj)'(I - proj)`.

Called from several threads, so the products use `mul!`: Octavian's `matmul!` indexes
its packing buffer by thread id and overruns it on Julia's default thread pool when an
interactive thread exists (Julia >= 1.12).
"""
function local_stiffness!(
    kelement::CachedMatrix{Float64},
    cache1::CachedMatrix{Float64},
    cache2::CachedMatrix{Float64},
    k_poly_space::SMatrix{L,L,Float64},
    proj_s::AbstractMatrix{Float64},
    proj::AbstractMatrix{Float64},
    hvol::Float64,
    volume::Float64,
    γ::Float64,
    χ::Float64) where {L}

    n_nodes = size(proj,1)
    n_dofs = n_nodes*U
    setsize!(kelement,(n_dofs,n_dofs))

    begin # computes proj_s' * k_poly_space * proj_s
        setsize!(cache2,(L,n_dofs))
        Ju3VEM.VEMGeo.destretch!(cache2.array,stretch(proj_s,Val(U)))
        setsize!(cache1,(L,n_dofs))
        mul!(cache1.array,k_poly_space,cache2.array)
        mul!(kelement.array,cache2.array',cache1.array)
    end
    kelement .*= volume/(hvol^2) * χ^3

    setsize!(cache1,(n_nodes,n_nodes))
    setsize!(cache2,(n_nodes,n_nodes))

    cache1 .= I(n_nodes) .- proj
    mul!(cache2.array,cache1.array',cache1.array)
    cache2.array .*= hvol*γ
    kelement .+= stretch(cache2.array,Val(U))
    return kelement
end

function build_local_kel_and_f_topo!(
    k_poly_space::SMatrix{L,L,Float64},
    kelement::CachedMatrix{Float64},
    rhs_element::CachedVector{Float64},
    cv::CellValues{D,U,ET},
    element_id::Int,
    cache1::CachedMatrix{Float64},
    cache2::CachedMatrix{Float64},
    γ::Float64,
    χ::Float64) where {L,D,U,ET<:ElType{1}}

    proj_s, proj = create_volume_vem_projectors(
        element_id,cv.mesh,cv.volume_data,cv.facedata_col,cv.vnm)
    setsize!(rhs_element,(size(proj,1)*U,))
    local_stiffness!(kelement,cache1,cache2,k_poly_space,proj_s,proj,
        cv.volume_data.hvol,cv.volume_data.integrals[1],γ,χ)
    return proj_s, proj
end




"""
    validate_vem_projectors(cv)

Check polynomial reproduction on the first active cell and its faces before a
long optimization. In particular, reject a Ju3VEM checkout with the faulty
Octavian/static-matrix projector products instead of silently optimizing an
invalid elasticity model.
"""
function validate_vem_projectors(cv::CellValues{3})
    element = first(RootIterator{4}(cv.mesh.topo))
    reinit!(element.id,cv)
    Ju3VEM.VEMGeo.iterate_volume_areas(cv.facedata_col,cv.mesh.topo,element.id) do face,fd,_
        D = Ju3VEM.VEMUtils.create_D_mat(cv.mesh,fd)
        defect = norm(Matrix(fd.ΠsL2)*Matrix(D)-I,Inf)
        isfinite(defect) && defect <= 1e-8 || error(
            "Ju3VEM face $(face.id) fails polynomial reproduction (error=$defect). " *
            "Update Ju3VEM's face and volume projector matrix products before optimizing.")
    end
    D = Ju3VEM.VEMUtils.create_volume_dmat(element.id,cv.mesh,
        cv.facedata_col,cv.volume_data,cv.vnm)
    Ps,P = create_volume_vem_projectors(element.id,cv.mesh,
        cv.volume_data,cv.facedata_col,cv.vnm)
    defect = max(norm(Matrix(Ps)*Matrix(D)-I,Inf),norm(Matrix(P)*Matrix(D)-Matrix(D),Inf))
    isfinite(defect) && defect <= 1e-8 || error(
        "Ju3VEM cell $(element.id) fails polynomial reproduction (error=$defect). " *
        "Update Ju3VEM's face and volume projector matrix products before optimizing.")
    return nothing
end

"""
State of the assembly that outlives one optimization step.

`eldata` holds the projectors and geometry of every active element. They depend on
the mesh only, so an element is rebuilt only if the mesh changed around it; the
stiffness pattern likewise survives while the mesh is unchanged. The caller reports
a mesh change with `mesh_changed!`; without a report since the last assembly the
mesh is taken to be the same.

`sparsity` is the storage of the global matrix (`nothing`: a fresh matrix per call).
"""
mutable struct AssemblyWorkspace{D}
    const sparsity::Union{Nothing,SparsityWorkspace}
    const eldata::Dict{Int,ElData{D}}
    mesh_valid::Bool
    # Faces (by id) that are new or changed since `eldata` was built; `nothing` = unknown.
    changed_faces::Union{Nothing,BitVector}
    # Dofs and element matrices of one batch (see `assemble_stiffness!`).
    const dofs::Vector{Int}
    const kvalues::Vector{Float64}
end
AssemblyWorkspace{D}(sparsity=SparsityWorkspace()) where {D} =
    AssemblyWorkspace{D}(sparsity,Dict{Int,ElData{D}}(),false,nothing,Int[],Float64[])

"""
    mesh_changed!(workspace, changed_faces=nothing)

Report a mesh adaptation. `changed_faces[face_id]` marks the faces that are new or
have new nodes (see `update_facedata!`); elements bounded only by unmarked faces keep
their data. Without the marks, or after two changes in a row, everything is rebuilt.
"""
function mesh_changed!(workspace::AssemblyWorkspace,changed_faces=nothing)
    workspace.changed_faces = workspace.mesh_valid ? changed_faces : nothing
    workspace.mesh_valid = false
    return workspace
end

"""True if no root face of the element is marked in `changed`."""
function faces_unchanged(topo,element_id::Int,changed::BitVector)
    areas = Ju3VEM.VEMGeo.get_areas(topo)
    return all(id -> face_unchanged(areas,id,changed),
        Ju3VEM.VEMGeo.get_volume_area_ids(topo,element_id))
end
function face_unchanged(areas,face_id::Int,changed::BitVector)
    area = areas[face_id]
    Ju3VEM.VEMGeo.is_root(area) && return !changed[face_id]
    return all(id -> face_unchanged(areas,id,changed),area.childs)
end

"""Projectors and geometry of one element; the stabilization is set by the assembly."""
function element_data(cv::CellValues{D,U},element_id::Int) where {D,U}
    reinit!(element_id,cv)
    proj_s, proj = create_volume_vem_projectors(
        element_id,cv.mesh,cv.volume_data,cv.facedata_col,cv.vnm)
    node_ids = FixedSizeVector{Int}(undef,length(cv.vnm.map))
    copyto!(node_ids,cv.vnm.map.keys)
    vol_data = cv.volume_data
    return ElData(element_id,proj_s,proj,node_ids,
        0.0,vol_data.hvol,vol_data.integrals[1],vol_data.vol_bc)
end

"""Bring `workspace.eldata` up to date with the active elements `el_ids` of `cv`."""
function update_eldata!(workspace::AssemblyWorkspace{D},cv::CellValues{D,U},
        el_ids::AbstractVector{Int}) where {D,U}
    eldata, changed = workspace.eldata, workspace.changed_faces
    workspace.mesh_valid && length(eldata) == length(el_ids) && return eldata
    topo = cv.mesh.topo
    stale = changed === nothing || isempty(eldata) ? el_ids :
        filter(id -> !haskey(eldata,id) || !faces_unchanged(topo,id,changed),el_ids)
    for id in stale
        eldata[id] = element_data(cv,id)
    end
    if length(eldata) != length(el_ids) # elements removed by the adaptation
        active = Set(el_ids)
        filter!(entry -> entry.first in active,eldata)
    end
    return eldata
end

"""
The zeroed global matrix for the elements `el_ids`: the stored pattern while the mesh
is unchanged, otherwise a new one from the node lists in `workspace.eldata`.
"""
function stiffness_pattern(workspace::AssemblyWorkspace,dh::DofHandler{D,U},
        el_ids::AbstractVector{Int}) where {D,U}
    sparsity, eldata = workspace.sparsity, workspace.eldata
    if workspace.mesh_valid && sparsity !== nothing && !isempty(sparsity.colptr)
        n = length(sparsity.colptr)-1
        n == U*length(dh.dof_mapping) && length(eldata) == length(el_ids) ||
            error("The mesh changed without `mesh_changed!` on the assembly workspace")
        return SparseMatrixCSC(n,n,sparsity.colptr,sparsity.rowvals,
            threaded_fill!(sparsity.values,0.0))
    end
    # Node numbers 1..n_nodes of every element, in the order of the dof numbering.
    first_node = ones(Int,length(el_ids)+1)
    for (e,id) in enumerate(el_ids)
        first_node[e+1] = first_node[e]+length(eldata[id].node_ids)
    end
    nodes = Vector{Int}(undef,first_node[end]-1)
    for (e,id) in enumerate(el_ids), (k,node_id) in enumerate(eldata[id].node_ids)
        nodes[first_node[e]+k-1] = (first(dh.dof_mapping[node_id])-1) ÷ U + 1
    end
    node_lists = [view(nodes,first_node[e]:first_node[e+1]-1) for e in eachindex(el_ids)]
    return sparsity_pattern(node_lists,length(dh.dof_mapping),U;workspace=sparsity)
end

# Element-matrix entries buffered between the two parallel passes (64 MiB).
const ASSEMBLY_BATCH_ENTRIES = 1 << 23

"""
Add the element stiffness matrices of `el_ids` (densities `χ_vec`, same order) to the
zeroed pattern `K`, and store each element's stabilization in `workspace.eldata`.

Elements are taken in batches. Per batch the element matrices are computed in
parallel, then scattered in parallel: thread t adds the columns of the nodes with
`node mod nthreads == t`. A matrix entry is therefore written by one thread only and
receives its contributions in element order, independent of the thread count.
The dofs of a node are consecutive and all its columns have the same rows, so the
U×U block of a node pair is located with one search.
"""
function assemble_stiffness!(K::SparseMatrixCSC,workspace::AssemblyWorkspace{D},
        dh::DofHandler{D,U},el_ids::AbstractVector{Int},χ_vec::AbstractVector{Float64},
        k_poly_space::SMatrix,γ::Float64) where {D,U}
    eldata, dofs, kvalues = workspace.eldata, workspace.dofs, workspace.kvalues
    nt = Threads.nthreads()
    caches = [ntuple(_ -> DefCachedMatrix{Float64}(),3) for _ in 1:nt]
    batch = ElData{D}[]
    dof_start, k_start = Int[], Int[] # offsets of each element in `dofs`/`kvalues`
    colptr, rows, nzval = K.colptr, rowvals(K), nonzeros(K)
    next = 1
    while next <= length(el_ids)
        empty!(batch); empty!(dof_start); empty!(k_start)
        n_dofs = n_entries = 0
        while next <= length(el_ids) && n_entries < ASSEMBLY_BATCH_ENTRIES
            id = el_ids[next]
            old = eldata[id]
            data = ElData(id,old.proj_s,old.proj,old.node_ids,
                γ/4 * χ_vec[next]^3,old.hvol,old.volume,old.bc)
            eldata[id] = data
            push!(batch,data); push!(dof_start,n_dofs); push!(k_start,n_entries)
            nd = length(data.node_ids)*U
            n_dofs += nd; n_entries += nd*nd
            next += 1
        end
        first_state = next-length(batch)
        resize!(dofs,n_dofs); resize!(kvalues,n_entries)

        @timeit to "element_matrices" Threads.@threads :static for t in 1:nt
            kelement, cache1, cache2 = caches[t]
            for b in t:nt:length(batch)
                data = batch[b]
                local_stiffness!(kelement,cache1,cache2,k_poly_space,data.proj_s,data.proj,
                    data.hvol,data.volume,data.γ_stab,χ_vec[first_state+b-1])
                copyto!(kvalues,k_start[b]+1,kelement.array,1,length(kelement.array))
                offset = dof_start[b]
                for node_id in data.node_ids, dof in dh.dof_mapping[node_id]
                    dofs[offset += 1] = dof
                end
            end
        end

        @timeit to "scatter" Threads.@threads :static for t in 1:nt
            @inbounds for b in eachindex(batch)
                offset, koffset = dof_start[b], k_start[b]
                n_nodes = length(batch[b].node_ids)
                nd = n_nodes*U
                for col_node in 1:n_nodes
                    col = dofs[offset+(col_node-1)*U+1] # first dof of the node
                    ((col-1) ÷ U) % nt == t-1 || continue
                    lo, hi = colptr[col], colptr[col+1]-1
                    for row_node in 1:n_nodes
                        row = dofs[offset+(row_node-1)*U+1]
                        k = searchsortedfirst(rows,row,lo,hi,Base.Order.Forward)
                        (k <= hi && rows[k] == row) ||
                            error("Entry ($row,$col) is missing in the stiffness pattern")
                        # The block of the node pair: U consecutive rows in each of U columns.
                        for c in 0:U-1, r in 0:U-1
                            nzval[colptr[col+c]+(k-lo)+r] +=
                                kvalues[koffset+((col_node-1)*U+c)*nd+(row_node-1)*U+r+1]
                        end
                    end
                end
            end
        end
    end
    return K
end

"""
    assembly(cv, states, f, sim_pars; workspace) -> k_global, rhs_global, eldata

Global stiffness matrix and load vector. With a persistent `workspace` the element
data and the matrix storage are reused between calls (see `AssemblyWorkspace`); the
returned matrix and `eldata` then belong to the workspace and are overwritten by the
next call. A body force `f` takes the serial path `assembly_with_body_load`.
"""
function assembly(cv::CellValues{D,U,ET},
    states::DesignVarInfo{D},
    f::F,
    sim_pars::SimPars;
    sparsity_workspace = nothing,
    workspace::AssemblyWorkspace{D} = AssemblyWorkspace{D}(sparsity_workspace)) where {D,U,F<:Function,K,ET<:ElType{K}}

    if !pu3d_body_iszero(f)
        mesh_changed!(workspace) # this path does not maintain the workspace
        return assembly_with_body_load(cv,states,f,sim_pars;sparsity_workspace=workspace.sparsity)
    end
    mat_law = sim_pars.mat_law
    Is = SMatrix{U,U,Float64}(I)
    γ = Is ⊡₂ eval_hessian(mat_law,Is,(sim_pars.λ,sim_pars.μ,1.0)) ⊡₂ Is
    k_poly_space = build_k_poly_space(mat_law,(sim_pars.λ,sim_pars.μ,1.0))
    el_ids = states.el_id_to_state_id.keys # active elements in state order

    @timeit to "element_data" eldata = update_eldata!(workspace,cv,el_ids)
    @timeit to "set up assembler" k_global = stiffness_pattern(workspace,cv.dh,el_ids)
    @timeit to "element_stiffness" assemble_stiffness!(k_global,workspace,cv.dh,el_ids,
        states.χ_vec,k_poly_space,γ)
    workspace.mesh_valid = true
    workspace.changed_faces = nothing

    return k_global, zeros(size(k_global,1)), eldata
end

"""Serial assembly with the body force `f`; rebuilds all element data."""
function assembly_with_body_load(cv::CellValues{D,U,ET},
    states::DesignVarInfo{D},
    f::F,
    sim_pars::SimPars;
    sparsity_workspace = nothing) where {D,U,F<:Function,K,ET<:ElType{K}}

    mat_law = sim_pars.mat_law
    @timeit to "set up assembler" k_global = get_sparsity_pattern(cv;workspace=sparsity_workspace)
    ass = FR.start_assemble(k_global,zeros(size(k_global,1)))

    Is = SMatrix{U,U,Float64}(I)
    γ = Is ⊡₂ eval_hessian(mat_law,Is,(sim_pars.λ,sim_pars.μ,1.0)) ⊡₂ Is
    rhs_element = DefCachedVector{Float64}()
    kelement    = DefCachedMatrix{Float64}()
    cache1      = DefCachedMatrix{Float64}()
    cache2      = DefCachedMatrix{Float64}()

    eldata_col  = Dict{Int,ElData{D}}()

    e2s = states.el_id_to_state_id
    dofs = Int[]

    k_poly_space = build_k_poly_space(mat_law,(sim_pars.λ,sim_pars.μ,1.0))

    for element in RootIterator{4}(cv.mesh.topo)
        χ = states.χ_vec[e2s[element.id]]
        reinit!(element.id,cv)

        γ_stab = γ/4 * χ^3

        proj_s, proj = build_local_kel_and_f_topo!(
            k_poly_space,kelement,
            rhs_element,
            cv,element.id,cache1,cache2,γ_stab,χ)

        pu3d_body_load!(rhs_element,cv,element.id,f,proj_s)

        node_ids = FixedSizeVector{Int}(undef,length(cv.vnm.map))
        copyto!(node_ids,cv.vnm.map.keys)

        resize!(dofs,length(node_ids)*U)
        get_dofs!(dofs,cv.dh,node_ids)

        vol_data = cv.volume_data
        eldata_col[element.id] = ElData(
            element.id,proj_s,proj,
            node_ids,
            γ_stab,vol_data.hvol,vol_data.integrals[1],vol_data.vol_bc)

        FR.assemble!(ass,dofs,kelement.array,rhs_element.array)
    end

    kglobal, rhsglobal = FR.finish_assemble(ass)

    kglobal, rhsglobal, eldata_col
end


function compute_displacement(cv::CellValues{D,U,ET},
    ch::ConstraintHandler,
    states::DesignVarInfo{D},
    f::F,
    sim_pars::SimPars;
    sparsity_workspace = nothing,
    workspace::AssemblyWorkspace{D} = AssemblyWorkspace{D}(sparsity_workspace)) where {D,U,F<:Function,K,ET<:ElType{K}}

    @timeit to "assembly" k_global,rhs_global, eldata_col = assembly(cv,states,f,sim_pars;workspace)

    @timeit to "apply" apply!(k_global,rhs_global,ch)

    @timeit to "solver" u = solve_lse(k_global,rhs_global,cv,ch)

    return u, k_global, eldata_col
end
