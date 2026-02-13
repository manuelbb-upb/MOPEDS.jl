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
"""
    $(TYPEDSIGNATURES)

Trait function returning `IsImplemented()` if there is function 
`func` that has a method with signature 
`Tuple{typeof(func), typeof(first_arg), args_Types...}`.
E.g., if `is_implemented(func, mop, (Int, Vector))` 
returns `IsImplemented()`, then the call `func(mop, 1, [2, 3])` 
should be well-defined.
"""
function is_implemented(
    first_arg, msig,func, args_Type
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
"""
    $(TYPEDSIGNATURES)

Trait function that returns `IsImplemented()` if `bridge` enables computation 
of `func(first_arg, args...)`, where `func` is some function and 
`typeof(args) <: args_Type`."""
function is_implemented(
    bridge::AbstractBridge, func, first_arg, args_Type
)
    return NotImplemented()
end

"""
    $(TYPEDSIGNATURES)

Return an indexable iterable of func-args_Type tuples 
that are needed to prepare and execute `bridge`.
Note that `first_arg` is assumed to be shared across fallbacks.
E.g., if `bridge` needs to call `fallback_func(mop, 1, [2, 0])`
in order to compute `func(mop, nothing)`,
then `required_fallbacks(bridge, func, mop, (Nothing,))` 
should return something like
```
(
    ( fallback_func, Tuple{Int, Vector{Int}} )
)
```"""
function required_fallbacks(
    bridge::AbstractBridge, func, first_arg, args_Type
)
    return ()
end
@specialize

# Optionally, define a bridging cost:
@nospecialize
"""
    $(TYPEDSIGNATURES)

(Positive) cost of bridging with `bridge`."""
function bridging_cost(
    bridge::AbstractBridge, func, first_arg, args_Type
)
    return 1.0
end
@specialize

# ## Preparation and Computation

abstract type AbstractBridgingExecutor end

@nospecialize
# We can derive a compact helper:
function bridged_compute!(
    bw::AbstractBridgingExecutor, 
    func,
    first_arg, 
    args...
)
    p = prep(bw, func, first_arg, typeof(args))
    return compute!(p, first_arg, args...)
end

function prep(
    bw::AbstractBridgingExecutor, func, first_arg, args_Type
)
    error("`prep` not implemented for executor.")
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
# The argument `bw` is needed to prepare successor calls/bridges with `prep` or to use
# `bridged_compute!`, e.g., in virtual nodes:
@nospecialize
function prep(
    bridge::AbstractBridge, 
    bw::AbstractBridgingExecutor, 
    func, 
    first_arg,
    args_Type
)
    #error("`prep` not implemented for `$(bridge)` and `$((func, first_arg, args_Types))`.")
    return nothing
end
@specialize

# Then, `compute!` has to be specialized to return the value for `args...`:
@nospecialize
function compute!(prep::AbstractPreparation, first_arg, args...)
    error("`compute!` not implemented for `$(prep)`.")
end
@specialize

# ### Default Preparation Objects

# When there is no path in the hyper-graph, an `UnsuccessfulPrep` is returned:
@kwdef struct UnsuccessfulPrep <: AbstractPreparation
    msg :: Union{Nothing, String} = nothing
end

@nospecialize
function UnsuccessfulPrep(func, first_arg, args_Type)
    UnsuccessfulPrep(; msg="""
        `compute!`: Preparation unsuccessful for 
        `$((func, first_arg, args_Type))`."""
    )
end

# It just errors:
function compute!(p::UnsuccessfulPrep, first_arg, args...)
    _compute_unsucc_prep(p.msg)
end
@specialize

_compute_unsucc_prep(msg::String)=throw(ErrorException(msg))
_compute_unsucc_prep(::Nothing)=error("`compute!` not applicable for `UnsuccessfulPrep`.")

# If a function call is supported, then we just wrap the function:
@concrete struct SuccessfulPrep <: AbstractPreparation 
    func
end

@nospecialize
# This enables us to specialize `compute!` based on dispatch:
function compute!(prep::SuccessfulPrep, first_arg, args...)
    @unpack func = prep
    return _compute_succ(func, first_arg, args...)
end

@generated function _compute_succ(
    func, first_arg, args...
)
    invoke_args_Type = Tuple{first_arg, args...}
    return :(invoke(func, $(invoke_args_Type), first_arg, args...))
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
end

# More compact printing:
function Base.show(io::IO, bw::BridgedWrapper)
    println(io, "BridgedWrapper(:bridges($(length(bw.bridges))), :graph, :node_dict)")
end

# Helper for resetting a wrapper.
# (We don't really support dynamically adding bridges as of yet.)
function reset!(bw::BridgedWrapper)
    empty!(bw.graph)
    empty!(bw.node_dict)
    return bw
end

# ### Adding Nodes to Wrapped Graph
# A node is only added for unimplemented function call signatures.
function node(
    bw::BridgedWrapper, 
    @nospecialize(func),
    @nospecialize(first_arg), 
    @nospecialize(args_Type)
)
    return _node(
        is_implemented(func, first_arg, args_Type), 
        bw, func, first_arg, args_Type
    )
end

# `IsImplemented`, return trivial node:
function _node(
    ::IsImplemented, 
    bw::BridgedWrapper, 
    @nospecialize(func),
    @nospecialize(first_arg), 
    @nospecialize(args_Type)
)
    return Node(0)
end

# `NotImplemented`, actually add a node to the graph:
function _node(
    ::NotImplemented, 
    bw::BridgedWrapper, 
    @nospecialize(func::func_Type),
    @nospecialize(first_arg), 
    @nospecialize(args_Type)
) where func_Type
    @unpack bridges, graph, node_dict = bw
    ## is node already in graph?
    node_key = (func_Type, first_arg, args_Type)
    nd = get(node_dict, node_key, nothing)
    
    !isnothing(nd) && return nd
    
    ## create new node
    nd = add_node!(graph)
    ## store in dict
    node_dict[node_key] = nd

    ## check if it is supported by any bridges:
    for (i, bridge) = enumerate(bridges)
        _maybe_add_bridge!(
            bw, nd, func, first_arg, args_Type, i, bridge
        )
    end
    return nd
end

# Like with nodes, bridges/edges are only added if they support a certain function call.
function _maybe_add_bridge!(
    bw, nd, 
    @nospecialize(func), 
    @nospecialize(first_arg), 
    @nospecialize(args_Type),
    i, 
    @nospecialize(bridge)
)
    return __maybe_add_bridge!(
        is_implemented(bridge, func, first_arg, args_Type), 
        bw, nd, implementor, func, args_Type, i, bridge
    )
end

# `NotImplemented`, do nothing:
function __maybe_add_bridge!(
    bridge_impls_func::NotImplemented, 
    bw, nd, 
    @nospecialize(func), 
    @nospecialize(first_arg), 
    @nospecialize(args_Type),
    i, 
    @nospecialize(bridge)
)
    return bw
end

# `IsImplemented`, add hyper-edge to wrapped graph:
function __maybe_add_bridge!(
    bridge_impls_func::IsImplemented, 
    bw, nd, 
    @nospecialize(func), 
    @nospecialize(first_arg), 
    @nospecialize(args_Type),
    i, 
    @nospecialize(bridge)
)
    e = _edge(bw, func, first_arg, args_Type, i, bridge)
    add_edge!(bw.graph, nd, e)
    return bw
end

# Helper to also add successor nodes; this is where recursion becomes obvious:
function _edge(
    bw, 
    @nospecialize(func),
    @nospecialize(first_arg),
    @nospecialize(args_Type),
    i, 
    @nospecialize(bridge)
)
    new_nodes = Node[
        node(bw, _func, first_arg, _args_Types) 
            for (_func, _args_Types) = required_fallbacks(
                bridge, func, first_arg, args_Type)
    ]
    bc = bridging_cost(bridge, func, first_arg, args_Type)
    edge = Edge(i, new_nodes, bc)
    return edge
end

# ## Graph-Backed Preparation

# For a function call, a node is added (lazily), the shortest path is calculated (lazily),
# and a corresponding `AbstractPreparation` object is returned: 
@nospecialize
function prep(
    bw::BridgedWrapper, func, first_arg, args_Type
)
    n = node(bw, func, first_arg, args_Type)
    if iszero(n.index)
        return SuccessfulPrep(func)
    end
    _bellman_ford!(bw.graph)
    if isinf(bw.graph.dist[n.index])
        return UnsuccessfulPrep(func, first_arg, args_Type)
    end
    return prep_node(bw, n, func, first_arg, args_Type)
end
@specialize

# `prep_node` is just a helper around `prep` for the best bridge (currently):
function prep_node(
    bw::BridgedWrapper, 
    n::Node, 
    @nospecialize(func),
    @nospecialize(first_arg), 
    @nospecialize(args_Type)
)
    bi = bw.graph.best[n.index]
    b = bw.bridges[bi]
    p = prep(b, bw, func, first_arg, args_Type)
    return _prep_node(p, bw, n, func, first_arg, args_Type)
end
# If preparation was successful, return `p`:
@nospecialize
function _prep_node(
    p::AbstractPreparation, 
    bw::BridgedWrapper, 
    n::Node,
    func, 
    first_arg, 
    args_Type
)
    return p
end
@specialize

# Otherwise, invalidate bridge and try again:
function _prep_node(
    @nospecialize(p), 
    bw::BridgedWrapper, 
    n::Node, 
    @nospecialize(func),
    @nospecialize(first_arg),
    @nospecialize(args_Type)
)
    ni = n.index
    bi = bw.graph.best[n.index]
    @unpack graph = bw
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
    return prep(bw, func, first_arg, args_Type)
end

#include("fback_chain.jl")