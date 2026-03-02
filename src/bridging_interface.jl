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
    if is_generally_implemented(implementor, action) === IsImplemented()
        return IsImplemented()
    end
    return is_implemented_for_args(implementor, action, args...)
end

function is_generally_implemented(
    implementor, action
)
    return MaybeImplemented()
end

function is_implemented_for_args(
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

const DEFAULT_BRIDGING_COST = 1.0
function bridging_cost(
    bridge::AbstractBridge, implementor, action, args...
)
    return DEFAULT_BRIDGING_COST
end
@specialize

# ## Preparation and Computation

abstract type AbstractBridgingExecutor end
abstract type AbstractPreparation end

abstract type AbstractPreparationSuccessTrait end
struct PreparationSuccessful <: AbstractPreparationSuccessTrait end
struct PreparationInsuccessful <: AbstractPreparationSuccessTrait end

_preparation_success(::AbstractPreparation) = PreparationSuccessful()

@concrete struct UnsuccessfulPrep <: AbstractPreparation
    action
end
_preparation_success(::UnsuccessfulPrep) = PreparationInsuccessful()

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
    prep::UnsuccessfulPrep, 
    implementor, args...
)
    @unpack action = prep
    error("`UnsuccessfulPrep` for action $(action) and implementor $(implementor).")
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
    return UnsuccessfulPrep(action)
end

function prepare_bridge!(
    executor::AbstractBridgingExecutor, 
    bridge::AbstractBridge, 
    implementor, 
    action,
    args...
)
    return UnsuccessfulPrep(action)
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
function _preparation_success(prep::PrepWithMeta)
    return _preparation_success(prep.prep)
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
    return check_node_and_prepare!(executor, implementor, action, args...)
end
@specialize

# `NotImplemented`, actually add a node to the graph:
function check_node_and_prepare!(
    executor::BridgedWrapper, 
    @nospecialize(implementor),
    @nospecialize(action),
    @nospecialize(args...)
)
    @unpack node_dict = executor
    ## is node already in graph?
    node_key = (implementor, action, typeof(args))
    nd = get(node_dict, node_key, nothing)
    prep = _check_node_and_prepare!(
        executor, nd, node_key, implementor, action, args...
    )
    return _test_final_prep(
        _preparation_success(prep), prep, executor, implementor, action, args
    )
end
function _test_final_prep(
    _successful_prep_trait,
    mprep::PrepWithMeta,
    executor::BridgedWrapper, 
    @nospecialize(implementor),
    @nospecialize(action),
    @nospecialize(args...)
)
    return mprep
end
function _test_final_prep(
    ::PreparationInsuccessful,
    mprep::PrepWithMeta,
    executor::BridgedWrapper, 
    @nospecialize(implementor),
    @nospecialize(action),
    @nospecialize(args...)
)

    ## NOTE: with Julia v1.11.4, the type annotations actually help with inference

    nd = mprep.node :: Node
    @unpack graph::Graph = executor
    edges = graph.edges[nd.index] :: Vector{Edge}

    if !isempty(edges)
        old_best_edge :: Edge = popfirst!(edges)
        old_best_edge.cum_sum_ref[] = NaN
        push!(edges, old_best_edge)
        graph.best[nd.index] = 0
        graph.dist[nd.index] = NaN
    end

    if length(edges) > 2
        @inbounds next_best_edge :: Edge = first(edges)
        next_best_dist = next_best_edge.cum_cost_ref[]
        if !isinf(next_best_dist) && !isnan(next_best_dist)
            graph.dist[nd.index] = next_best_dist
            graph.best[nd.index] = next_best_edge.bridge_index
            return prepare!(executor, implementor, action, args...)
        end
    end

    @reset mprep.bridge_index = graph.best[nd.index]
    @reset mprep.dist = graph.dist[nd.index]

    return mprep
end

function _check_node_and_prepare!(
    executor::BridgedWrapper, 
    nd::Node, 
    @nospecialize(node_key),
    @nospecialize(implementor),
    @nospecialize(action),
    @nospecialize(args...)
)
    if nd.index == 0
        prep = executor.graph.best[]
        return PrepWithMeta(;
            node = nd,
            prep = PassthroughPrep(action)
        )
    end
    bi = executor.graph.best[nd.index]
    dist = executor.graph.dist[nd.index]
    if bi <= 0
        return PrepWithMeta(;
            node = nd,
            prep = UnsuccessfulPrep(action),
            bridge_index = bi,
            dist
        )
    end
    brdg = executor.bridges[bi]
    bprep = prepare_bridge!(executor, brdg, implementor, action, args...)
    prep = finalize_preparation(executor, bprep, implementor, action, args...)
    return PrepWithMeta(; 
        node = nd, 
        prep, 
        bridge_index = bi, 
        dist
    )
end

function _check_node_and_prepare!(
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

    prep = UnsuccessfulPrep(action)

    valid_bridge_indices = filter(
        bi -> is_implemented(bridges[bi], implementor, action, args...) !== NotImplemented(),
        eachindex(bridges)
    )

    costs = Float64[
        bridging_cost(bridges[bi], implementor, action, args...)
            for bi in valid_bridge_indices
    ]

    sorting_index = sortperm(costs)
    costs = costs[sorting_index]
    valid_bridge_indices = valid_bridge_indices[sorting_index]

    bi_opt = 0
    dist_opt = Inf
    for bi in valid_bridge_indices
        @inbounds bridge = bridges[bi]
        @inbounds bc = costs[bi]
        prep = _add_bridge_edge!(
            executor, nd, bi, bc, bridge, prep, implementor, action, args...
        )
    end
    graph.visiting[nd.index] = false
    graph.marked[nd.index] = true

    edges = graph.edges[nd.index]
    sort!(edges; by = edge -> edge.cum_cost_ref[])
   
    prep = finalize_preparation(executor, prep, implementor, action, args...)
    return PrepWithMeta(;
        node = nd,
        prep,
        bridge_index = bi_opt,
        dist = dist_opt
    )
end

@nospecialize
function _add_bridge_edge!(
    executor, nd, bi, bc, bridge, prep, implementor, action, args...
)    
    isinf(bc) && return prep

    @unpack graph = executor
    edge = Edge(bi, Node[], bc, Ref(bc))
    graph.predecessor[] = nd.index
    add_edge!(graph, nd, edge)
    bprep = prepare_bridge!(executor, bridge, implementor, action, args...)
    
    dist = edge.cost

    for new_node in edge.added_nodes
        dist_new_node = _node_dist!(graph, new_node)
        if isinf(dist_new_node)
            dist = Inf
            break
        end
        dist += dist_new_node
    end

    edge.cum_cost_ref[] = dist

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