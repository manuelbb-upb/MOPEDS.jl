# # Hypergraph Types

# The actual graph structure does not depend on the types of nodes and arguments and
# is defined in `graph.jl`. 

# ## Action Implementation Trait
@nospecialize
function perform_action(
    implementor, action, args...
)
    error("`perform_action` not specialized.")
end
@specialize

# Whether or not a suitable method exists is indicated with a trait:
abstract type AbstractImplementedTrait end
struct IsImplemented <: AbstractImplementedTrait end
struct NotImplemented <: AbstractImplementedTrait end
struct MaybeImplemented <: AbstractImplementedTrait end

# The trait is queried with `is_implemented`.
# This trait function can be specialized:
@nospecialize
function is_implemented(
    implementor, action, args...
) 
    return NotImplemented()
end
@specialize

# ## Bridges
# Every bridge has to subtype `AbstractBridge`:
abstract type AbstractBridge end

# For the shortest-path computation(s) in the bridging hyper-graph, the following
# methods should be implemented.
@nospecialize
function is_implemented(
    bridge::AbstractBridge, implementor, action, args...
)
    return NotImplemented()
end
@specialize

# ## Preparation and Computation

abstract type AbstractBridgingExecutor end
abstract type AbstractPreparation end

@concrete struct UnuccessfulPrep <: AbstractPreparation
    action
end

@concrete struct PassthroughPrep <: AbstractPreparation
    action
end

@nospecialize
function compute(
    prep::AbstractPreparation,
    implementor, args...
)
    error("`compute` not specialized.")
end

function compute(
    prep::UnuccessfulPrep, 
    implementor, args...
)
    @unpack action  = p
    error("`UnuccessfulPrep` for action $(action) and implementor $(implementor).")
end

function compute(
    prep::PassthroughPrep, 
    implementor, args...
)
    @unpack action = prep
    return perform_action(implementor, action, args...)
end
@specialize

@nospecialize
function prepare!(
    executor::AbstractBridgingExecutor, 
    implementor, 
    action,
    args...
)
    if is_implemented(implementor, action, args...) === IsImplemented()
        return PassthroughPrep(action)
    end
    return UnuccessfulPrep(action)
end

function prepare_bridge!(
    executor::AbstractBridgingExecutor, 
    bridge::AbstractBridge, 
    implementor, 
    action,
    args...
)
    return UnuccessfulPrep(action), Inf
end

function finalize_preparation(
    executor::AbstractBridgingExecutor,
    prep::AbstractPreparation,
    implementor, action, args...
)
    return prep
end
@specialize

# ## BridgedWrapper

@kwdef struct BridgedWrapper{
    bridges_Type
} <: AbstractBridgingExecutor
    bridges :: bridges_Type = ()
    graph :: Graph = Graph()
    node_dict :: IdDict{Tuple, Node} = IdDict{Tuple, Node}()

    #src #TODO store `implementor` as field?
    #src #TODO have a (type-instable) cache dict?
    #src       idea: have `required_actions` return data 
    #src       for `prep(executor, implementor, action)`
    #src       to simplify writing bridges
end

Base.@kwdef @concrete struct PrepWithMeta <: AbstractPreparation
    node :: Node
    prep <: AbstractPreparation
    bridge_index :: Int = 0
    dist :: Float64 = 0.0
end

@nospecialize
function compute(
    nprep::PrepWithMeta, args...
)
    @unpack prep = nprep
    return compute(prep, args...)
end

function finalize_preparation(
    executor::AbstractBridgingExecutor,
    prep::PrepWithMeta,
    implementor, action, args...
)
    @unpack node, bridge_index, dist = prep
    _prep = prep.prep
    return PrepWithMeta(;
        node, bridge_index, dist,
        prep = finalize_preparation(executor, _prep, implementor, action, args...)
    )
end
@specialize

# More compact printing:
function Base.show(io::IO, executor::BridgedWrapper)
    println(io, "BridgedWrapper(:bridges($(length(executor.bridges))), :graph, :node_dict)")
end

# Helper for resetting a wrapper.
# (We don't really support dynamically adding bridges as of yet.)
function reset!(executor::BridgedWrapper)
    empty!(executor.graph)
    empty!(executor.node_dict)

    return executor
end

@nospecialize
function prepare!(
    executor::BridgedWrapper, 
    implementor, 
    action,
    args...
)
    if is_implemented(implementor, action, args...) === IsImplemented()
        return PrepWithMeta(;
            node = Node(0),
            prep = PassthroughPrep(action)
        )
    end
    return add_node_and_prepare!(executor, implementor, action, args...) :: PrepWithMeta
end
@specialize

# `NotImplemented`, actually add a node to the graph:
function add_node_and_prepare!(
    executor::BridgedWrapper, 
    @nospecialize(implementor),
    @nospecialize(action),
    @nospecialize(args...)
)
    @unpack node_dict = executor
    ## is node already in graph?
    node_key = (implementor, action, typeof(args))
    nd = get(node_dict, node_key, nothing)
    return _add_node_and_prepare!(
        executor, nd, node_key, implementor, action, args...
    )
end

function _add_node_and_prepare!(
    executor::BridgedWrapper, 
    nd::Node, 
    @nospecialize(node_key),
    @nospecialize(implementor),
    @nospecialize(action),
    @nospecialize(args...)
)
    if nd.index == 0
        return PrepWithMeta(;
            node = nd,
            prep = PassthroughPrep(action)
        )
    end
    bi = executor.graph.best[nd.index]
    brdg = executor.bridges[bi]
    bprep, bc = prepare_bridge!(executor, brdg, implementor, action, args...)
    prep = finalize_preparation(executor, bprep, implementor, action, args...)
    return PrepWithMeta(; node = nd, prep, bridge_index = bi, dist = executor.graph.dist[nd.index])
end

function _add_node_and_prepare!(
    executor::BridgedWrapper, 
    nd::Nothing, 
    @nospecialize(node_key),
    @nospecialize(implementor),
    @nospecialize(action),
    @nospecialize(args...)
)
    @unpack bridges, graph, node_dict = executor

    ## create new node
    nd = add_node!(graph)
    ## store in dict
    node_dict[node_key] = nd

    ## check if it is supported by any bridges:

    graph.marked[nd.index] = false
    graph.visiting[nd.index] = true

    prep = UnuccessfulPrep(action)
    bi_opt = 0
    dist_opt = Inf
    for (bi, bridge) = enumerate(bridges)
        prep = _maybe_use_bridge!(
            executor, nd, bi, bridge, prep, implementor, action, args
        )

        #=
        bprep = _maybe_add_bridge!(
            executor, cache, cache_key, nd, bi, bridge, implementor, action, args...
        )
        _dfs_dists!(graph)
        _bi = executor.graph.best[nd.index]
        if bi == _bi
            prep = bprep
            best_bi = bi
        end
        =#
    end
    @show prep

    graph.visiting[nd.index] = false
    graph.marked[nd.index] = true
   
    prep = finalize_preparation(executor, prep, implementor, action, args...)
    return PrepWithMeta(;
        node = nd,
        prep,
        bridge_index = bi_opt,
        dist = dist_opt
    )
end

@nospecialize
function _maybe_use_bridge!(
    executor, nd, bi, bridge, prep, implementor, action, args...
)
    return __maybe_use_bridge!(
        is_implemented(bridge, implementor, action, args...),
        executor, nd, bi, bridge, prep, implementor, action, args

    )
end

function __maybe_use_bridge!(
    ::NotImplemented,
    executor, nd, bi, bridge, prep, implementor, action, args...
)
    return prep
end

function __maybe_use_bridge!(
    bridge_implements_action,
    executor, nd, bi, bridge, prep, implementor, action, args...
)    
    edge = Edge(bi, Node[], Ref(Inf))
    graph.predecessor[] = nd.index
    bprep, bc = prepare_bridge!(executor, bridge, implementor, action, args...)
    if isinf(bc)
        return prep
    end

    dist = edge.cost_ref[] = bc

    for tnode in edge.added_nodes
        dist += _node_dist!(graph, tnode)
        isinf(dist) && break
    end

    if dist < graph.dist[nd.index]
        graph.dist[nd.index] = dist
        graph.best[nd.index] = bi
        return bprep
    end
    return prep 
end
@specialize
#=
# Otherwise, invalidate bridge and try again:
function _prep_node(
    @nospecialize(p), 
    executor::BridgedWrapper, 
    n::Node, 
    @nospecialize(implementor),
    @nospecialize(action),
)
    ni = n.index
    bi = executor.graph.best[n.index]
    @unpack graph = executor
    es = graph.edges[ni]
    @debug "Invalidating bridge $bi for node with index $ni."
    for (i, e) in enumerate(es)
        if e.bridge_index == bi
            _e = @set e.cost = Inf
            deleteat!(es, i)
            insert!(es, i, _e)
            #scr TODO modifying an array during iteration is dangerous
            #scr      alternative: make `Edge` mutable?
        end
    end
    graph.dist[ni] = Inf
    graph.last_correct_ref[] = ni - 1
    return prep(executor, implementor, action)
end

#include("fback_chain.jl")
=#