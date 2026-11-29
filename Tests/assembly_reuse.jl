# julia --project=. --startup-file=no --threads=4 Tests/assembly_reuse.jl
# The threaded assembly with persistent element data must give exactly the matrix of
# the serial assembly, also after the densities and the mesh change.
isdefined(@__MODULE__, :run_optimization) || include("regularization_benchmark.jl")

function assembly_fixture()
    mesh = create_rectangular_mesh(6,2,3,3.,0.5,1.,StandardEl{1})
    cv = CellValues{3}(mesh)
    states = DesignVarInfo{3}(cv,0.3)
    lam,mu = E_ν_to_lame(210.e3,0.33)
    pars = SimPars(Helmholtz{3,3}(Ψlin_totopt,(lam,mu,1.)),lam,mu,1e-3,15.,1.,0.3)
    return cv,states,pars
end

function set_density!(states,shift)
    for (i,x) in enumerate(states.x_vec)
        states.χ_vec[i] = 0.5+0.4sin(3x[1]+shift)*cos(2x[3])
    end
end

function check_against_serial(cv,states,pars,workspace)
    K,rhs,eldata = assembly(cv,states,ZeroBodyForce(),pars;workspace)
    Kref,rhsref,edref = assembly_with_body_load(cv,states,ZeroBodyForce(),pars)
    @test K.colptr == Kref.colptr
    @test K.rowval == Kref.rowval
    @test K.nzval == Kref.nzval
    @test rhs == rhsref
    @test keys(eldata) == keys(edref)
    @test all(eldata[id].proj == data.proj && eldata[id].proj_s == data.proj_s &&
        eldata[id].node_ids == data.node_ids && eldata[id].γ_stab === data.γ_stab &&
        eldata[id].hvol === data.hvol && eldata[id].volume === data.volume &&
        eldata[id].bc === data.bc for (id,data) in edref)
    # States filled with reused geometry equal freshly computed ones.
    fresh = DesignVarInfo{3}(cv,0.3)
    @test states.x_vec == fresh.x_vec
    @test states.area_vec == fresh.area_vec
    @test states.h_vec == fresh.h_vec
    return eldata
end

@testset "Threaded assembly with reused element data" begin
    cv,states,pars = assembly_fixture()
    workspace = AssemblyWorkspace{3}()
    transfer = DensityTransferWorkspace()
    set_density!(states,0.0)
    check_against_serial(cv,states,pars,workspace)

    # Same mesh, new densities: element data and pattern are reused.
    set_density!(states,1.0)
    projectors = Dict(id => data.proj for (id,data) in workspace.eldata)
    eldata = check_against_serial(cv,states,pars,workspace)
    @test all(eldata[id].proj === proj for (id,proj) in projectors)

    # Refine one cell: only the cells around it are rebuilt.
    ref = falses(length(get_volumes(cv.mesh.topo)))
    coarse = copy(ref)
    parent = get_el_id(states,1)
    ref[parent] = true
    cv = adapt_mesh(cv,coarse,ref;workspace)
    update_states_after_mesh_adaption!(states,cv,ref,coarse;workspace=transfer,
        changed_faces=workspace.changed_faces)
    set_density!(states,2.0)
    eldata = check_against_serial(cv,states,pars,workspace)
    kept = count(haskey(projectors,id) && eldata[id].proj === projectors[id] for id in keys(eldata))
    @test 0 < kept < length(projectors)
    @test !haskey(eldata,parent)

    # Coarsen back.
    ref = falses(length(get_volumes(cv.mesh.topo)))
    coarse = copy(ref)
    for id in get_volumes(cv.mesh.topo)[parent].childs
        coarse[id] = true
    end
    clear_up_topo!(cv.mesh.topo)
    cv = adapt_mesh(cv,coarse,ref;workspace)
    update_states_after_mesh_adaption!(states,cv,ref,coarse;workspace=transfer,
        changed_faces=workspace.changed_faces)
    set_density!(states,3.0)
    eldata = check_against_serial(cv,states,pars,workspace)
    @test length(eldata) == length(projectors)

    # Without a report the mesh counts as unchanged; an unreported change of the
    # densities alone is always picked up.
    set_density!(states,4.0)
    check_against_serial(cv,states,pars,workspace)
end
