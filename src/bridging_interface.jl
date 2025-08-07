# # Hypergraph Types
#
# ## Introduction
# This contains an interface to enable bridging of computation requests inspired 
# by the bridging mechanism in `MathOptInterface`.
# The interface enables the construction of a computation hypergraph,
# with computation nodes and fallbacks.
# A computation node is defined by a `provider`-`query`-tuple.
# The `provider` is an object that enables some kind of computation for a payload
# identified by `query`.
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
is_implemented(provider, query)=NotImplemented()
@specialize

# ## Bridges
# Every bridge has to subtype `AbstractBridge`:
abstract type AbstractBridge end

# For the shortest-path computation(s) in the bridging hyper-graph, the following
# methods should be implemented.
@nospecialize
"""
    $(TYPEDSIGNATURES)

Trait function to indicate if a method exists."""
function is_implemented(bridge::AbstractBridge, provider, query)
    return NotImplemented()
end

"""
    $(TYPEDSIGNATURES)

Return an indexable iterable of provider-query tuples that are need for `bridge`.
"""
function required_fallbacks(bridge::AbstractBridge, provider, query)
    return ()
end
@specialize

# Optionally, define a bridging cost:
@nospecialize
"""
    $(TYPEDSIGNATURES)

(Positive) cost of bridging with `bridge`."""
function bridging_cost(bridge::AbstractBridge, provider, query)
    return 1.0
end
@specialize

# !!! note
#     We use `args_Type` instead of `args...` here to enable investigating the graph
#     without allocations.
#     It is certainly more prohibitive because we must be able to infer enough information
#     from types alone. But for now it appears sufficient.

# ## BridgedWrapper

# To enable bridges, implement `all_bridges` to return objects with types that subtype
# `AbstractBridge`:
all_bridges(obj) = ()

# This then enables us to build a minimal wrapper storing all the bridges,
# a type-stable graph, and a dict for quick retrieval of nodes for specific
# function calls (based on the call signature).
# `BridgedWrapper` is loosely inspired by the `LazyBridgeOptimizer` in `MathOptInterface`.
@kwdef struct BridgedWrapper{bridges_Type}
    bridges :: bridges_Type
    graph :: Graph = Graph()
    node_dict :: IdDict{Tuple, Node} = IdDict{Tuple, Node}()
end

"""
    BridgedWrapper(obj)

A wrapper around `obj` with bridges `all_bridges(obj)` enabled.
A `BridgedWrapper` can be used to efficiently query shortest paths."""
BridgedWrapper(obj) = BridgedWrapper(; bridges = all_bridges(obj))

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
    bw::BridgedWrapper, @nospecialize(provider), @nospecialize(query)
)
    return node(is_implemented(provider, query), bw, provider, query)
end

# `IsImplemented`, return trivial node:
function node(
    ::IsImplemented, 
    bw::BridgedWrapper, @nospecialize(provider), @nospecialize(query)
)
    return Node(0)
end

# `NotImplemented`, actually add a node to the graph:
function node(
    ::NotImplemented, 
    bw::BridgedWrapper, @nospecialize(provider), @nospecialize(query)
)
    @unpack bridges, graph, node_dict = bw
    ## is node already in graph?
    nd = get(node_dict, (provider, query), nothing)
    
    !isnothing(nd) && return nd
    
    ## create new node
    nd = add_node!(graph)
    ## store in dict
    node_dict[(provider, query)] = nd

    ## check if it is supported by any bridges:
    for (i, bridge) = enumerate(bridges)
        _maybe_add_bridge!(bw, nd, provider, query, i, bridge)
    end
    return nd
end

# Like with nodes, bridges/edges are only added if they support a certain function call.
function _maybe_add_bridge!(
    bw, nd, @nospecialize(provider), @nospecialize(query), i, bridge
)
    return _maybe_add_bridge!(
        is_implemented(bridge, provider, query), bw, nd, provider, query, i, bridge)
end
# `NotImplemented`, do nothing:
function _maybe_add_bridge!(
    bridge_impls_func::NotImplemented, 
    bw, nd, @nospecialize(provider), @nospecialize(query), i, bridge
)
    return bw
end
# `IsImplemented`, add hyper-edge to wrapped graph:
function _maybe_add_bridge!(
    bridge_impls_func::IsImplemented, 
    bw, nd, @nospecialize(provider), @nospecialize(query), i, bridge
)
    e = _edge(bw, provider, query, i, bridge)
    add_edge!(bw.graph, nd, e)
    return bw
end
# Helper to also add successor nodes; this is where recursion becomes obvious:
function _edge(
    bw, @nospecialize(provider), @nospecialize(query), i, bridge
)
    new_nodes = Node[
        node(bw, _provider, _query) 
            for (_provider, _query) = required_fallbacks(bridge, provider, query)
    ]
    bc = bridging_cost(bridge, provider, query)
    edge = Edge(i, new_nodes, bc)
    return edge
end
 
# ## Preparation and Computation

# When everything is set up, there is a two-stage execution procedure to
# actually perform a queried function call.
# First, some `AbstractPreparation` is instantiated.
# This object is then used to execute the function calls -- with varying argument values
# (but not varying types or sizes).
# This is very similar to how `DifferentiationInterface` works.
# In fact, the fact that `prep` takes `args...` instead of `args_Type` is to enable
# bridges using `DifferentiationInterface`.
# (Otherwise, `prep` would also resemble `concrete_bridge_type` in `MathOptInterface`.)
abstract type AbstractPreparation end

# For a bridge to work, `prep` has to be specialized and return some `AbstractPreparation`
# object.
# The argument `bw` is needed to prepare successor calls/bridges:
@nospecialize
function prep(
    bridge::AbstractBridge, bw::BridgedWrapper, provider, query, args...
)
    error("`prep` not implemented for `$(bridge)` and `$((provider, query))`.")
end
@specialize

# Then, `compute!` has to be specialized to return the value for `args...`:
@nospecialize
function compute!(prep::AbstractPreparation, args...)
    error("`compute!` not implemented for `$(prep)`.")
end
@specialize

# We can derive a compact helper:
function bridged_compute!(
    bw::BridgedWrapper, @nospecialize(provider), @nospecialize(query), args...
)
    p = prep(bw, provider, query, args...)
    return compute!(p, args...)
end

# ### Default Preparation Objects

# When there is no path in the hyper-graph, an `UnsuccessfulPrep` is returned:
@kwdef struct UnsuccessfulPrep <: AbstractPreparation
    msg :: Union{Nothing, String} = nothing
end

@nospecialize
function UnsuccessfulPrep(provider, query)
    UnsuccessfulPrep(; msg=nothing)
end
@specialize

# It just errors:
function compute!(p::UnsuccessfulPrep, @nospecialize(args...))
    _compute_unsucc_prep(p.msg)
end
_compute_unsucc_prep(msg::String)=throw(ErrorException(msg))
_compute_unsucc_prep(::Nothing)=error("`compute!` not applicable for `UnsuccessfulPrep`.")

# If a function call is supported, then we just wrap the function:
@concrete struct SuccessfulPrep <: AbstractPreparation
    provider
    query
end

# This enables us to specialize `compute!` based on dispatch:
function compute!(@nospecialize(prep::SuccessfulPrep), args...)
    @unpack provider, query = prep
    return compute!(provider, query, args...)
end

# ## Graph-Backed Preparation

# For a function call, a node is added (lazily), the shortest path is calculated (lazily),
# and a corresponding `AbstractPreparation` object is returned: 
function prep(
    bw::BridgedWrapper, provider, query, args...
)
    n = node(bw, provider, query)
    if iszero(n.index)
        return SuccessfulPrep(provider, query)
    end
    _bellman_ford!(bw.graph)
    if isinf(bw.graph.dist[n.index])
        return UnsuccessfulPrep(provider, query)
    end
    return prep_node(bw, n, provider, query, args...)
end

# `prep_node` is just a helper around `prep` for the best bridge (currently):
function prep_node(
    bw::BridgedWrapper, n::Node, @nospecialize(provider), @nospecialize(query), args...
)
    bi = bw.graph.best[n.index]
    b = bw.bridges[bi]
    p = prep(b, bw, provider, query, args...)
    return _prep_node(p, bw, n, provider, query, args...)
end
# If preparation was successful, return `p`:
@nospecialize
function _prep_node(
    p::AbstractPreparation, bw::BridgedWrapper, n::Node, provider, query, args...
)
    return p
end
@specialize

# Otherwise, invalidate bridge and try again:
function _prep_node(
    @nospecialize(p), bw::BridgedWrapper, n::Node, @nospecialize(provider), @nospecialize(query), args...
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
    return prep(bw, provider, query, args...)
end