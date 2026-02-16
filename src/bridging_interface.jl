# # Hypergraph Types
#
# ## Introduction
# This contains an interface to enable bridging of computation requests inspired 
# by the bridging mechanism in `MathOptInterface`.
# The interface enables the construction of a computation hypergraph,
# with computation nodes and fallbacks.
# A computation node is defined by a `funcType`-`args_Type`-tuple.
# Hyperedges represent bridges, i.e., fallback transformations.
# When a shortest path has been computed, arguments `args...` are propagated along the path
# to evaluate the starting node.
#
# The actual graph structure does not depend on the types of nodes and arguments and
# is defined in `graph.jl`. 

# ## Method Implementation Trait
# Whether or not a suitable method exists is indicated with a trait:
abstract type AbstractImplementedTrait end
struct IsImplemented <: AbstractImplementedTrait end
struct NotImplemented <: AbstractImplementedTrait end

# The trait is queried with `is_implemented`.
# This trait function can be specialized:
@nospecialize
function is_implemented(
    implementor, action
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
    bridge::AbstractBridge, implementor, action
)
    return NotImplemented()
end

function required_actions(
    bridge::AbstractBridge, implementor, action
)
    return ()
end
@specialize

# Optionally, define a bridging cost:
@nospecialize
function bridging_cost(
    bridge::AbstractBridge, implementor, action
)
    return 1.0
end
@specialize

# ## Preparation and Computation

abstract type AbstractBridgingExecutor end

@nospecialize
# We can derive a compact helper:
function bridged_compute!(
    executor::AbstractBridgingExecutor, 
    implementor,
    action,
    args...
)
    p = prep(executor, implementor, action)
    return compute!(p, implementor, args...)
end

function prep(
    executor::AbstractBridgingExecutor, 
    implementor, 
    action
)
    throw(MissingMethodError(prep, (implementor, action)))
end
@specialize

# When everything is set up, there is a two-stage execution procedure to
# actually perform a queried function call.
# First, some `AbstractPreparation` is instantiated.
# This object is then used to execute the function calls -- with varying argument values
# (but not varying types or sizes).
# This is very similar to how `DifferentiationInterface` works.
# Note also that `prep` resembles `concrete_bridge_type` in `MathOptInterface`.
abstract type AbstractPreparation end

# For a bridge to work, `prep` has to be specialized and return some `AbstractPreparation`
# object.
# The argument `executor` is needed to prepare successor calls/bridges with `prep` or to use
# `bridged_compute!`, e.g., in virtual nodes:
@nospecialize
function prep(
    bridge::AbstractBridge, 
    executor::AbstractBridgingExecutor, 
    implementor, 
    action
)
    #throw(MissingMethodError(prep, (bridge, executor, implementor, action)))
    return nothing
end
@specialize

# Then, `compute!` has to be specialized to return the value for `args...`:
@nospecialize
function compute!(prep::AbstractPreparation, implementor, args...)
    throw(MissingMethodError(compute!, (implementor, args...)))
end
@specialize

# ### Default Preparation Objects

# When there is no path in the hyper-graph, an `UnsuccessfulPrep` is returned:
@concrete struct UnsuccessfulPrep <: AbstractPreparation
    action
end

@nospecialize
# It just errors:
function compute!(p::UnsuccessfulPrep, implementor, args...)
    @unpack action  = p
    error("UnsuccessfulPrep for action $(action) and implementor $(implementor).")
end
@specialize

# If a function call is supported, then we just wrap the function:
@concrete struct SuccessfulPrep <: AbstractPreparation 
    action
end

@nospecialize
# This enables us to specialize `compute!` based on dispatch:
function compute!(prep::SuccessfulPrep, implementor, args...)
    @unpack action = prep
    return perform_action(action, implementor, args...)
end
#=
@generated function _compute_succ(
    func, first_arg, args...
)
    invoke_args_Type = Tuple{first_arg, args...}
    return :(invoke(func, $(invoke_args_Type), first_arg, args...))
end
=#
function perform_action(action, implementor, args...)
    throw(MissingMethodError(perform_action, (action, implementor, args...)))
end
@specialize

# ## BridgedWrapper

# This then enables us to build a minimal wrapper storing all the bridges,
# a type-stable graph, and a dict for quick retrieval of nodes for specific
# function calls (based on the call signature).
# `BridgedWrapper` is loosely inspired by the `LazyBridgeOptimizer` in `MathOptInterface`.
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

# ### Adding Nodes to Wrapped Graph
# A node is only added for unimplemented function call signatures.
function node(
    executor::BridgedWrapper, 
    @nospecialize(implementor),
    @nospecialize(action), 
)
    return _node(
        is_implemented(implementor, action), 
        executor, implementor, action
    )
end

# `IsImplemented`, return trivial node:
function _node(
    ::IsImplemented, 
    executor::BridgedWrapper, 
    @nospecialize(implementor),
    @nospecialize(action)
)
    return Node(0)
end

# `NotImplemented`, actually add a node to the graph:
function _node(
    ::NotImplemented, 
    executor::BridgedWrapper, 
    @nospecialize(implementor),
    @nospecialize(action)
)
    @unpack bridges, graph, node_dict = executor
    ## is node already in graph?
    node_key = (implementor, action) 
    nd = get(node_dict, node_key, nothing)    
    !isnothing(nd) && return nd
    
    nd = _get_super(node_dict, node_key, nothing)
    !isnothing(nd) && return nd

    ## create new node
    nd = add_node!(graph)
    ## store in dict
    node_dict[node_key] = nd

    ## check if it is supported by any bridges:
    for (i, bridge) = enumerate(bridges)
        _maybe_add_bridge!(
            executor, nd, implementor, action, i, bridge
        )
    end
    return nd
end

function _get_super(
    node_dict, 
    @nospecialize(node_key), 
    def_val::D
) where D
    nd = def_val
    implementor, action = node_key
    aT = _args_Type(action)
    @unpack func = action
    for ((_implementor, _action), _nd) in pairs(node_dict)
        implementor != _implementor && continue
        _func = _action.func
        _func !== func && continue
        _aT = _args_Type(_action)
        if aT <: _aT 
            ## this could/should certainly be optimized
            ## also, we implicitly assume concrete type parameters in action
            nd = _nd
            break
        end
    end
    return nd::Union{Node, D}
end

# Like with nodes, bridges/edges are only added if they support a certain function call.
function _maybe_add_bridge!(
    executor, nd, 
    @nospecialize(implementor), 
    @nospecialize(action),
    i, 
    @nospecialize(bridge)
)
    return __maybe_add_bridge!(
        is_implemented(bridge, implementor, action), 
        executor, nd, implementor, action, i, bridge
    )
end

# `NotImplemented`, do nothing:
@nospecialize
function __maybe_add_bridge!(
    bridge_impls::NotImplemented, 
    executor, nd, 
    implementor,
    action,
    i, 
    bridge
)
    return executor
end
@specialize

# `IsImplemented`, add hyper-edge to wrapped graph:
function __maybe_add_bridge!(
    bridge_impls::IsImplemented, 
    executor, nd, 
    @nospecialize(implementor), 
    @nospecialize(action), 
    i, 
    @nospecialize(bridge)
)
    e = _edge(executor, implementor, action, i, bridge)
    add_edge!(executor.graph, nd, e)
    return executor
end

# Helper to also add successor nodes; 
# this is where recursion becomes obvious:
function _edge(
    executor, 
    @nospecialize(implementor),
    @nospecialize(action),
    i, 
    @nospecialize(bridge)
)
    new_nodes = Node[
        node(executor, implementor, _action) 
            for _action = required_actions(
                bridge, implementor, action)
    ]
    bc = bridging_cost(bridge, implementor, action)
    edge = Edge(i, new_nodes, bc)
    return edge
end

# ## Graph-Backed Preparation

# For a function call, a node is added (lazily), the shortest path is calculated (lazily),
# and a corresponding `AbstractPreparation` object is returned: 
@nospecialize
function prep(
    executor::BridgedWrapper, implementor, action
)
    n = node(executor, implementor, action)
    if iszero(n.index)
        return SuccessfulPrep(action)
    end
    _bellman_ford!(executor.graph)
    @show n.index, executor.graph.dist[n.index]
    if isinf(executor.graph.dist[n.index])
        return UnsuccessfulPrep(action)
    end
    return prep_node(executor, n, implementor, action)
end
@specialize

# `prep_node` is just a helper around `prep` for the best bridge (currently):
function prep_node(
    executor::BridgedWrapper, 
    n::Node, 
    @nospecialize(implementor),
    @nospecialize(action)
)
    bi = executor.graph.best[n.index]
    b = executor.bridges[bi]
    p = prep(b, executor, implementor, action)
    return _prep_node(p, executor, n, implementor, action)
end
# If preparation was successful, return `p`:
@nospecialize
function _prep_node(
    p::AbstractPreparation, 
    executor::BridgedWrapper, 
    n::Node,
    implementor, 
    action
)
    return p
end
@specialize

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
            ## TODO modifying an array during iteration is dangerous
            ##      alternative: make `Edge` mutable?
        end
    end
    graph.dist[ni] = Inf
    graph.last_correct_ref[] = ni - 1
    return prep(executor, implementor, action)
end

#include("fback_chain.jl")