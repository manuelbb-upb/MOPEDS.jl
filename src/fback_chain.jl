#=
@concrete struct GreedyBridger <: AbstractBridgingExecutor
    bridges
end
=#
#=
node = (implementor, routine)
path = (node, bridge, (p1, p2, ..., pN))
N >= 0, pi ∈ {node, path}

path = (
    node0, bridge0, (
        (
            node01, bridge01, (
                node001, bridge001, (...)
            ),
        )
    ),
)
=#

@concrete struct TmpExecutor <: AbstractBridgingExecutor
    inddict
    preps
end

@concrete struct GreedyBridger <: AbstractBridgingExecutor
    bridges
end

@nospecialize
function prep(
    gb::GreedyBridger, implementor, routine
)
    p = dfs_path(gb.bridges, implementor, routine)
    return _tup_prep(p)
end

function prep(
    te::TmpExecutor, implementor, routine
)
    i = te.inddict[(implementor, routine)]
    return te.preps[i]
end

function _tup_prep(::Nothing)
    return UnsuccessfulPrep()
end
function _tup_prep(((implementor, routine), bridge, deps))
    return __tup_prep(implementor, routine, bridge, deps)
end

function __tup_prep(implementor, routine, ::Nothing, ::Tuple{})
    return SuccessfulPrep(implementor, routine)
end

function __tup_prep(implementor, routine, bridge, deps)
    nodes = ()
    preps = ()
    for d in deps
        nodes = push!!(nodes, first(d))
        p = _tup_prep(d)
        preps = push!!(preps, p)
    end
    inddict = IdDict(n => i for (i, n) = enumerate(nodes))
    te = TmpExecutor(inddict, preps)
    return prep(bridge, te, implementor, routine)
end

function dfs_path(bridges, implementor, routine)
    visited = ()
    return _dfs_path(visited, bridges, implementor, routine)
end

function _dfs_path(visited, bridges, implementor, routine)
    node = (implementor, routine)
    ## if node in visited
    if node in visited
        return nothing
    end
    
    if is_implemented(implementor, routine) isa IsImplemented
        return (node, nothing, ())
    end
   
    visited = push!!(visited, node)

    b_and_children = __dfs_path(visited, bridges, bridges, implementor, routine)
    isnothing(b_and_children) && return nothing
    b, children = b_and_children
    return (node, b, children)
end
#=
function _contains(tups, tup)
    if tups isa Tuple{} || !(tups isa Tuple)
        return Val{false}()
    end
       
    t, tups = popfirst!!(tups)

    if _is_same(t, tup) isa Val{true}
        return Val{true}()
    end

    return _contains(tups, tup)
end

_is_same(::T, ::T) where T = Val{true}()
_is_same(a, b) = Val{false}()   # TODO document this internal API and consequences
=#
function __dfs_path(visited, _bridges, bridges, implementor, routine)
    if isempty(_bridges)
        return nothing
    end
    _bridges, b = popfirst!!(_bridges)
    b_good = is_implemented(b, implementor, routine) === IsImplemented()

    if b_good
        children = ()
        for (_implementor, _routine) = required_fallbacks(b, implementor, routine)
            p = _dfs_path(visited, bridges, _implementor, _routine)
            if isnothing(p)
                b_good = false
                break
            end
            children = push!!(children, p)
        end
    end

    if b_good
        return (b, children)
    else
        return __dfs_path(visited, _bridges, bridges, implementor, routine)
    end
end
@specialize