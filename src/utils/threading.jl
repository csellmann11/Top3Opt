"""Contiguous index ranges, one per thread."""
function index_chunks(indices::AbstractUnitRange,n::Int=Threads.nthreads())
    len = cld(max(length(indices),1),n)
    return [indices[i:min(i+len-1,end)] for i in 1:len:length(indices)]
end

function threaded_fill!(values::Vector,x)
    Threads.@threads for chunk in index_chunks(eachindex(values))
        fill!(view(values,chunk),x)
    end
    return values
end
