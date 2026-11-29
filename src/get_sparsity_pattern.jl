using SparseArrays
using Ju3VEM 
isdefined(@__MODULE__,:index_chunks) || include("utils/threading.jl")


function create_dense_node_id_map(mesh::Mesh{D}) where {D}
    node_id_map = FixedSizeVector{Int32}(undef,length(mesh.nodes))
    dense_node_id = 1
    for node in mesh.nodes
        is_active(node) || continue
        node_id_map[node.id] = dense_node_id
        dense_node_id += 1
    end
    return node_id_map
end

"""
Reusable index and value storage of the global stiffness matrix. A matrix built with
a workspace aliases these vectors: the next `get_sparsity_pattern` call with the same
workspace overwrites it, so use one only where the previous matrix is no longer needed
(the optimization loop). Without a workspace every call allocates a fresh matrix.
"""
struct SparsityWorkspace
    colptr::Vector{Int}
    rowvals::Vector{Int}
    values::Vector{Float64}
end
SparsityWorkspace() = SparsityWorkspace(Int[], Int[], Float64[])

"""
Expand each stored scalar entry to a dense block of structural zeros.

This has the same CSC structure as `kron(pattern, sparse(ones(Bool, U, U)))`,
but writes the final Float64 matrix directly instead of allocating and then
discarding a full vector of integer connectivity counts.
"""
function _expand_sparsity_blocks(pattern::SparseMatrixCSC, U::Int,
        workspace::Union{Nothing,SparsityWorkspace} = nothing)
    U > 0 || throw(ArgumentError("The number of components must be positive"))
    nrows, ncols = size(pattern) .* U
    if workspace === nothing
        colptr = Vector{Int}(undef, ncols + 1)
        rowvals = Vector{Int}(undef, nnz(pattern) * U * U)
        values = zeros(Float64, length(rowvals))
    else
        colptr = resize!(workspace.colptr, ncols + 1)
        rowvals = resize!(workspace.rowvals, nnz(pattern) * U * U)
        values = fill!(resize!(workspace.values, length(rowvals)), 0.0)
    end

    position = 1
    @inbounds for column in axes(pattern, 2), component in 1:U
        colptr[(column - 1) * U + component] = position
        for entry in nzrange(pattern, column), row_component in 1:U
            rowvals[position] = (pattern.rowval[entry] - 1) * U + row_component
            position += 1
        end
    end
    colptr[end] = position
    return SparseMatrixCSC(nrows, ncols, colptr, rowvals, values)
end

function get_sparsity_pattern(
    cv::CellValues{D,U};
    workspace::Union{Nothing,SparsityWorkspace} = nothing
    ) where {D,U}


    node_id_map = create_dense_node_id_map(cv.mesh)

 
    rowvals = Int32[]
    colptr  = Int32[]

    el_node_ids = Set{Int32}()

    colptr_counter = Ref(1)
    for element in RootIterator{4}(cv.mesh.topo)
        push!(colptr,colptr_counter[])
        
        empty!(el_node_ids)
        Ju3VEM.VEMGeo.iterate_volume_areas(
            cv.facedata_col,cv.mesh.topo,element.id) do _,fd,_ 
                node_ids = fd.face_node_ids 
                for node_id in node_ids
                    node_id in el_node_ids && continue
                    push!(el_node_ids,node_id)
                    dense_node_id = node_id_map[node_id]
                    push!(rowvals,dense_node_id)
                    colptr_counter[] += 1
  
                end
            end

        moment_ids = cv.mesh.int_coords_connect[4][element.id]
        for moment_id in moment_ids
            dense_moment_id = node_id_map[moment_id]

            push!(rowvals,dense_moment_id)
            colptr_counter[] += 1
        end
    end
    push!(colptr,colptr_counter[])

    n_active_nodes   = length(keys(cv.dh.dof_mapping))

    node2el_id = SparseMatrixCSC(n_active_nodes,length(colptr)-1,colptr,rowvals,ones(Bool,length(rowvals)))

    small_sparse_pattern = node2el_id * node2el_id' 

    return _expand_sparsity_blocks(small_sparse_pattern, U, workspace)
end


"""
    sparsity_pattern(node_lists, n_nodes, U; workspace=nothing)

The pattern of `get_sparsity_pattern`, built from the node list of every element
(`node_lists[e]`, node numbers 1..n_nodes): two nodes are coupled if they share an
element, and every coupling is a dense U×U block. For each node the nodes of its
elements are gathered, sorted and made unique; the nodes are independent, so this
runs on all threads, once to size the columns and once to fill them.
"""
function sparsity_pattern(node_lists::AbstractVector{<:AbstractVector{<:Integer}},
        n_nodes::Int, U::Int; workspace::Union{Nothing,SparsityWorkspace} = nothing)
    # elements of every node (CSR)
    element_ptr = zeros(Int, n_nodes + 1)
    for nodes in node_lists, node in nodes
        element_ptr[node + 1] += 1
    end
    element_ptr[1] = 1
    for node in 1:n_nodes
        element_ptr[node + 1] += element_ptr[node]
    end
    elements = Vector{Int}(undef, element_ptr[end] - 1)
    next = copy(element_ptr)
    for (element, nodes) in enumerate(node_lists), node in nodes
        elements[next[node]] = element
        next[node] += 1
    end

    # sorted neighbours of `node` in `scratch`
    function neighbours!(scratch, node)
        empty!(scratch)
        for k in element_ptr[node]:element_ptr[node + 1] - 1
            append!(scratch, node_lists[elements[k]])
        end
        return unique!(sort!(scratch; alg = QuickSort)) # in place, unlike the default
    end

    chunks = index_chunks(1:n_nodes)
    n_neighbours = Vector{Int}(undef, n_nodes)
    Threads.@threads for chunk in chunks
        scratch = Int[]
        for node in chunk
            n_neighbours[node] = length(neighbours!(scratch, node))
        end
    end

    n = n_nodes * U
    colptr = workspace === nothing ? Vector{Int}(undef, n + 1) : resize!(workspace.colptr, n + 1)
    colptr[1] = 1
    for node in 1:n_nodes, component in 1:U
        column = (node - 1) * U + component
        colptr[column + 1] = colptr[column] + n_neighbours[node] * U
    end
    n_entries = colptr[end] - 1
    rowvals = workspace === nothing ? Vector{Int}(undef, n_entries) : resize!(workspace.rowvals, n_entries)
    values = workspace === nothing ? Vector{Float64}(undef, n_entries) : resize!(workspace.values, n_entries)

    Threads.@threads for chunk in chunks
        scratch = Int[]
        for node in chunk
            neighbours!(scratch, node)
            for component in 1:U
                position = colptr[(node - 1) * U + component]
                @inbounds for neighbour in scratch, row_component in 1:U
                    rowvals[position] = (neighbour - 1) * U + row_component
                    values[position] = 0.0
                    position += 1
                end
            end
        end
    end
    return SparseMatrixCSC(n, n, colptr, rowvals, values)
end



# function get_sparsity_pattern(
#     cv::CellValues{D,U}
#     ) where {D,U}


#     # node_id_map = create_dense_node_id_map(cv.mesh)

 
#     rowvals = Int32[]
#     colptr  = Int32[]

#     el_node_ids = Set{Int32}()

#     colptr_counter = Ref(1)
#     for element in RootIterator{4}(cv.mesh.topo)
#         push!(colptr,colptr_counter[])
        
#         empty!(el_node_ids)
#         Ju3VEM.VEMGeo.iterate_volume_areas(
#             cv.facedata_col,cv.mesh.topo,element.id) do _,fd,_ 
#                 node_ids = fd.face_node_ids 
#                 for node_id in node_ids
#                     node_id in el_node_ids && continue
#                     push!(el_node_ids,node_id)

#                     dofs = get_dofs(cv.dh,node_id)
#                     for u in 1:U
#                         # dense_node_id = node_id_map[node_id]
#                         dof = dofs[u]
#                         push!(rowvals,dof)
#                         colptr_counter[] += 1
#                     end
#                 end
#             end

#         moment_ids = cv.mesh.int_coords_connect[4][element.id]
#         for moment_id in moment_ids
#             # dense_moment_id = node_id_map[moment_id]

#             dofs = get_dofs(cv.dh,moment_id)
#             for u in 1:U
#                 dof = dofs[u]
#                 push!(rowvals,dof)
#                 colptr_counter[] += 1
#             end
#         end
#     end
#     push!(colptr,colptr_counter[])

#     n_active_nodes = length(keys(cv.dh.dof_mapping))

#     dof2_el_id = SparseMatrixCSC(n_active_nodes*U,length(colptr)-1,colptr,rowvals,ones(Bool,length(rowvals)))

#     sp         = dof2_el_id * dof2_el_id'
#     # small_sparse_pattern = node2el_id * node2el_id' 

    
#     # b = ones(Bool,U,U) |> sparse

#     # sp = kron(small_sparse_pattern,b)
#     k_global = SparseMatrixCSC(
#         sp.m,sp.n,sp.colptr,sp.rowval,zeros(Float64,length(sp.nzval))
#     )
#     return k_global
# end
