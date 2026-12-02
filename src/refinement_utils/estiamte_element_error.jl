using Ju3VEM

isdefined(@__MODULE__, :PU3DCache) || include("pu_dwr.jl")

function project_states_to_nodes(
    eldata_col::Dict{Int,<:ElData},
    cv::CellValues{D,U},
    states::DesignVarInfo) where {D,U}

    node_sums   = zeros(Float64,length(cv.mesh.topo.nodes))
    node_states = Dict{Int,Float64}()
    e2s = states.el_id_to_state_id
    for (el_id,el_data) in eldata_col
        sid      = e2s[el_id]
        γ_stab   = el_data.γ_stab
        bc       = states.x_vec[sid]
        node_ids = el_data.node_ids
        
        for node_id in node_ids
            weight =  get!(node_states,node_id,0.0)
            node    = cv.mesh.topo.nodes[node_id]
            d       = norm(node.coords - bc)
            weight += γ_stab/d
            node_states[node_id] = weight
            node_sums[node_id] += 1/d
        end
    end
    for node_id in keys(node_states)
        node_states[node_id] /= node_sums[node_id]
    end

    return node_states
end

function estimate_element_error(
    u::AbstractVector{Float64},
    states::DesignVarInfo,
    cv::CellValues{D,U},
    eldata_col::Dict{Int,<:ElData}
    ) where {D,U}

    element_error = Dict{Int,Float64}()

    node_states = project_states_to_nodes(eldata_col,cv,states)

    for (el_id,el_data) in eldata_col

        # dofs = el_data.dofs
        node_ids = el_data.node_ids
        error = @no_escape begin 
            node_ids = el_data.node_ids 
            dofs = @alloc(Int,length(node_ids)*U)
            get_dofs!(dofs,cv.dh,node_ids)
            uel  = @view u[dofs]
            proj = stretch(el_data.proj,Val(3))
            node_ids = el_data.node_ids 
            hvol     = el_data.hvol
            error = 0.0 
            for i in axes(proj,1)
                du = 0.0 
                for j in axes(proj,2)
                    du += proj[i,j] * uel[j]
                end  
                du -= uel[i]
                n_count = ceil(Int,i/U)
                error += du^2 * node_states[node_ids[n_count]] * hvol
            end
            error 
        end
        element_error[el_id] = error
    end


    return element_error
end





"""Coarsening guard: keep a family refined whose children differ in a cell field.

A family that is marked for coarsening stays refined when the values of one of `fields`
(cell fields indexed by state: the physical density and the design) differ by more than
`tolerance` among its children. Averaging such a family puts the parent out of balance:
its density changes in the next update, the activity marks it for refinement, the children
relax and are coarsened again. `tolerance = Inf` disables the guard. It only removes
coarsening marks. Returns the number of families kept refined. Same rule as the 2D code.
"""
function guard_coarsening!(coarse_marker,volumes,e2s,fields,tolerance)
    isfinite(tolerance) || return 0
    kept = 0
    for id in eachindex(coarse_marker)
        element = volumes[id]
        is_root(element) && continue
        children = element.childs
        all(child -> coarse_marker[child],children) || continue
        for field in fields
            lower,upper = extrema(field[e2s[child]] for child in children)
            if upper-lower > tolerance
                coarse_marker[children] .= false
                kept += 1
                break
            end
        end
    end
    return kept
end

"""
Mixed marking, the rule of the 2D code. With the mean indicator `m`, a cell is refined if
its density is active (`density_marking`) or its indicator exceeds `c1*m`, and marked for
coarsening if its indicator is below `c2*m` with

    c2 = c1/n_c^(1+2/D),

`n_c` the number of children of its family (8 on hexahedra: c2 = c1/32 in 3D). Only complete
families are coarsened, and only if the densities of their children agree within
`coarsen_density_tolerance` (`guard_coarsening!`, `Inf` = no guard).
"""
function mark_elements_for_adaption(
    cv::CellValues{D,U},
    element_error::Union{Dict{Int,Float64},AbstractVector{<:Real}},
    states       ::DesignVarInfo,
    state_changed::AbstractVector{<:Real},
    max_ref_level::Int,
    no_coarsening_marker::AbstractVector{Bool},
    density_marking::Bool,
    c1::Float64 = 2.0;
    coarsen_density_tolerance::Float64 = 0.01
    ) where {D,U}

    topo = cv.mesh.topo
    volumes = get_volumes(topo)
    e2s = states.el_id_to_state_id

    ref_marker    = zeros(Bool,length(volumes))
    coarse_marker = copy(ref_marker)

    m_error = mean(values(element_error))

    for (el_id,state_id) in e2s
        error  = element_error isa AbstractVector ? element_error[state_id] : element_error[el_id]
        element = volumes[el_id]
        has_parent = element.parent_id != 0

        # Cached activity includes physical changes from filtering/projection.
        density_active = density_marking && !iszero(state_changed[state_id])
        if density_active || error > m_error * c1
            ref_marker[el_id] = element.refinement_level < max_ref_level
        elseif has_parent
            n_children = length(volumes[element.parent_id].childs)
            error < m_error * c1/n_children^(1+2/D) || continue
            (el_id <= length(no_coarsening_marker) && no_coarsening_marker[el_id]) && continue
            coarse_marker[el_id] = true
        end
    end

    # remove coarse marker from children, if not all childs are marked for coarseing
    for el_id in eachindex(coarse_marker)
        element = volumes[el_id]
        is_root(element) && continue

        child_ids = element.childs
        if any(id -> !coarse_marker[id], child_ids)
            coarse_marker[child_ids] .= false
        end
    end

    guard_coarsening!(coarse_marker,volumes,e2s,(states.χ_vec,states.design_vec),
        coarsen_density_tolerance)

    return ref_marker, coarse_marker
end


using Ju3VEM.VEMGeo: _refine!,_coarsen!


function resize_with_default!(vec::Vector{T}, n::Int, default::T) where T
    current_length = length(vec)
    resize!(vec, n)
    for i in current_length+1:n
        vec[i] = default
    end
    return vec
end

function recycle_mesh!(mesh::Mesh{D,ET}) where {D,ET<:ElType{1}}
    int_coords_connect = mesh.int_coords_connect
    n_edges = length(get_edges(mesh.topo)) 
    n_areas = length(get_areas(mesh.topo))
    n_volumes = length(get_volumes(mesh.topo))
    resize_with_default!(int_coords_connect[2], n_edges, Int[])
    resize_with_default!(int_coords_connect[3], n_areas, Int[])
    resize_with_default!(int_coords_connect[4], n_volumes, Int[])
    empty!(mesh.node_sets)
    empty!(mesh.edge_sets)
    empty!(mesh.face_sets)
    empty!(mesh.volume_sets)
    return mesh
end


function adapt_mesh(cv::CellValues{D,U},
    coarse_marker::AbstractVector{Bool},
    ref_marker::AbstractVector{Bool}) where {D,U}

    topo = cv.mesh.topo
    for element in RootIterator{4}(topo)
        if coarse_marker[element.id]
            _coarsen!(element,topo)
        elseif ref_marker[element.id]
            _refine!(element,topo)
        end
    end

    return CellValues{U}(recycle_mesh!(cv.mesh))
    # return CellValues{U}(Mesh(topo,StandardEl{1}()))
end
