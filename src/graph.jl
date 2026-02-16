# # Hypergraph and Shortest Path

# This file defines data structures for the hypergraph that is built from
# computation nodes and available bridges.
# To be precise, the hypergraph is a F-graph: any hyperedge has one source node, but 
# there can be more successor nodes.
# Fallback bridges are then hyper-edges, starting in a computation node, and 
# pointing to other vertices that enable the fallback calculations.

# !!! note
#     In certain situations, a bridge can itself perform all the necessary operations
#     based on information inferred from the `implementor`-`routine`-tuple.
#     Then the hyper-edge points to "virtual" vertices, which are just assumed to be implemented.

# The hypergraph idea allows us to compute shortest bridging paths.
# But to do so quickly, we don't store the actual implementor-routine tuples 
# or bridges (or bridge types) in the graph structure.
# Instead, we take inspiration from 
# [MathOptInterface](https://github.com/jump-dev/MathOptInterface.jl/blob/master/src/Bridges/graph.jl).

# ## Data Types
# A simple node type just wrapping an index:
"""
    Node(index::Int)
    
Simple node in bridging hypergraph."""
struct Node
    "Integer index. Either `0` or an index into arrays within a `Graph` object."
    index :: Int
end

# The hyper-edge type also stores source information, but also indicates the 
# successor nodes and a cost:
"""
    Edge(bridge_index::Int, added_nodes::Vector{Node}, cost::Float64)

Hyper-edge in bridging hypergraph."""
struct Edge
    "Integer index of bridge inducing this edge in some sorted iterable of bridges."
    bridge_index :: Int
    "Successor nodes this hyper-edge is pointing to."
    added_nodes :: Vector{Node}
    "Briding cost for shortest path calculation"
    cost :: Float64
end

# The graph has only a few fields needed for shortest path computation.
# There is no list of `nodes`, but a dict mapping function calls to respective nodes
# is stored in a `BridgedWrapper`.
# For shortest path algorithm to work, the node information stored in the edges is sufficient.
@kwdef struct Graph
    edges :: Vector{Vector{Edge}} = []
    dist :: Vector{Float64} = []
    last_correct_ref :: Base.RefValue{Int} = Ref(0)
    best :: Vector{Int} = []
end

# ## Construction Functions
# Helper to reset a graph:
function Base.empty!(graph::Graph)
    @unpack edges, dist, best, last_correct_ref = graph
    empty!(edges)
    empty!(dist)
    empty!(best)
    last_correct_ref[] = 0
    return graph
end
# Helper to add a new node and return it:
function add_node!(graph)
    @unpack edges, dist, best = graph
    push!(edges, Edge[])
    push!(best, 0)
    push!(dist, Inf)
    return Node(length(dist))
end

# Helper for pushing an `edge` starting at `node`: 
function add_edge!(graph, node, edge)
    push!(graph.edges[node.index], edge)
    return edge
end

# ## Bellman Ford -- Shortest Path

# The best bridge is available in `graph.best` after shortest path search:
function bridge_index(graph::Graph, n::Node)
    n.index == 0 && return 0
    _bellman_ford!(graph)
    return graph.best[n.index]
end

# The implementation is adapted from `MathOptInterface`:
function _bellman_ford!(graph::Graph)
    @unpack best, last_correct_ref = graph
    lc = last_correct_ref[]
    # Has a distance changed in the last iteration?
    changed = true
    while changed
        changed = false
        for i in (lc+1):length(best)
            dist, best_index = _updated_dist(
                graph,
                graph.dist[i],
                graph.edges[i],
            )
            if !iszero(best_index)
                graph.dist[i] = dist
                graph.best[i] = best_index
                changed = true
            end
        end
    end
    last_correct_ref[] = length(best)
    return graph
end

# Helper to update distance estimate for a node with current distance `current`
# and leaving hyper-edges `edges`:
function _updated_dist(
    graph::Graph,
    current::Float64,
    edges::Vector{Edge},
)
    bridge_index = 0
    for edge in edges
        dist = _dist(graph, edge)
        if isinf(dist)
            continue
        end
        dist += edge.cost
        if dist < current
            current = dist
            bridge_index = edge.bridge_index
        end
    end
    return current, bridge_index
end

# Return cumulative distance for all successor nodes:
function _dist(graph::Graph, edge::Edge)
    return _dist(graph, edge.added_nodes)
end

function _dist(graph::Graph, nodes::Vector{<:Node})
    dist = 0
    for node in nodes
        d = _dist(graph, node)
        if isinf(d)
            return d
        end
        dist += d
    end
    return dist
end

# Distance for a single node:
function _dist(graph::Graph, node::Node)
    ni = node.index
    ## zero-index: implemented function call ⇒ no cost
    return iszero(ni) ? 0 : graph.dist[ni]
end