# # Hypergraph and Shortest Path

# This file defines data structures for the hypergraph that is built from
# computation nodes and available bridges.
# To be precise, the hypergraph is a F-graph: any hyperedge has one source node, but 
# there can be multiple successor nodes.
# Fallback bridges are then hyper-edges, starting in a computation node, and 
# pointing to other vertices that enable the fallback calculations.

# !!! note
#     In certain situations, a bridge can itself perform all the necessary operations
#     based on information inferred from the `implementor`-`action`-tuple.
#     Then the hyper-edge points to "virtual" vertices, which are just assumed to be implemented.

# The hypergraph idea allows us to compute shortest bridging paths.
# But to do so quickly, we don't store the actual implementor-action tuples 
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
    Edge(
        bridge_index::Int, 
        added_nodes::Vector{Node}, 
        cost::Float64
        cum_cost_ref::Base.RefValue{Float64}
    )

Hyper-edge in bridging hypergraph."""
struct Edge
    "Integer index of bridge inducing this edge in some sorted iterable of bridges."
    bridge_index :: Int
    "Successor nodes this hyper-edge is pointing to."
    added_nodes :: Vector{Node}
    "Briding cost for shortest path calculation"
    cost :: Float64

    "Reference to computed total cost of bridge and tailing subgraph."
    cum_cost_ref :: Base.RefValue{Float64}
end

# The graph has only a few fields needed for shortest path computation.
# There is no list of `nodes`, but a dict mapping function calls to respective nodes
# is stored in a `BridgedWrapper`.
# For shortest path algorithm to work, the node information stored in the edges is sufficient.
@kwdef struct Graph
    edges :: Vector{Vector{Edge}} = []
    dist :: Vector{Float64} = []
    #src last_correct_ref :: Base.RefValue{Int} = Ref(0)
    best :: Vector{Int} = []
    
    marked :: Vector{Bool} = []
    visiting :: Vector{Bool} = []
    predecessor :: Base.RefValue{Int} = Ref(0)
end

# ## Construction Functions
# Helper to reset a graph:
function Base.empty!(graph::Graph)
    @unpack edges, dist, best = graph
    empty!(edges)
    empty!(dist)
    empty!(best)
    #src graph.last_correct_ref[] = 0
    
    @unpack marked, visiting, predecessor = graph
    empty!(marked)
    empty!(visiting)
    predecessor[] = 0

    return graph
end

# Helper to add a new node and return it:
function add_node!(graph)
    @unpack edges, dist, best = graph
    push!(edges, Edge[])
    push!(best, 0)
    push!(dist, Inf)

    @unpack marked, visiting, predecessor = graph
    push!(marked, false)
    push!(visiting, false)

    n = Node(length(dist))

    pind = predecessor[]
    if pind > 0
        push!(last(edges[pind]).added_nodes, n)
    end
    return n
end

# Helper for pushing an `edge` starting at `node`: 
function add_edge!(graph, node, edge)
    push!(graph.edges[node.index], edge)
    #src graph.marked[node.index] = false
    #src graph.visiting[node.index] = false
    return edge
end

function _node_dist!(graph, node)
    ni = node.index
    iszero(ni) && return 0.0
    graph.marked[ni] && return graph.dist[ni]
    graph.visiting[ni] && return Inf    # ignore cycles (also zero-weight cycles...)

    error("this should not happen")
end

#src function _dfs_dists!(graph::Graph)
#src     ni = 1
#src     while ni > 0
#src         ni = 0
#src         for (i, m) = enumerate(graph.marked)
#src             if !m
#src                 ni = i
#src                 break
#src             end
#src         end
#src         _dfs_visit!(graph, ni)
#src     end
#src     return graph
#src end
#src 
#src function _dfs_visit!(graph, ni)
#src     iszero(ni) && return 0.0
#src     d = graph.dist[ni]
#src     graph.marked[ni] && return d
#src     
#src     bi = graph.best[ni]
#src     edge_marks = graph.edge_marks[ni]
#src     for (i, edge) in enumerate(graph.edges[ni])
#src         edge_marks[i] && continue
#src         edge_marks[i] = true
#src         di = edge.cost
#src         for m in edge.added_nodes
#src             di += _dfs_visit!(graph, m.index)
#src         end
#src         isinf(di) && continue
#src         if di < d
#src             d = di
#src             bi = edge.bridge_index
#src         end
#src     end
#src     graph.dist[ni] = d
#src     graph.best[ni] = bi
#src     graph.marked[ni] = true
#src     return d
#src end

#src # ## Bellman Ford -- Shortest Path
#src 
#src # The best bridge is available in `graph.best` after shortest path search:
#src function bridge_index(graph::Graph, n::Node)
#src     n.index == 0 && return 0
#src     _bellman_ford!(graph)
#src     return graph.best[n.index]
#src end
#src 
#src # The implementation is adapted from `MathOptInterface`:
#src function _bellman_ford!(graph::Graph)
#src     @unpack best, last_correct_ref = graph
#src     lc = last_correct_ref[]
#src     # Has a distance changed in the last iteration?
#src     changed = true
#src     while changed
#src         changed = false
#src         for i in (lc+1):length(best)
#src             dist, best_index = _updated_dist(
#src                 graph,
#src                 graph.dist[i],
#src                 graph.edges[i],
#src                 graph.edge_marks[i]
#src             )
#src             if !iszero(best_index)
#src                 graph.dist[i] = dist
#src                 graph.best[i] = best_index
#src                 changed = true
#src             end
#src         end
#src     end
#src     last_correct_ref[] = length(best)
#src     return graph
#src end
#src 
#src # Helper to update distance estimate for a node with current distance `current`
#src # and leaving hyper-edges `edges`:
#src function _updated_dist(
#src     graph::Graph,
#src     current::Float64,
#src     edges::Vector{Edge},
#src     edge_marks::Vector{Bool}
#src )
#src     bridge_index = 0
#src     for (i, edge) in enumerate(edges)
#src         edge_marks[i] && continue
#src         edge_marks[i] = true
#src         dist = _dist(graph, edge)
#src         if isinf(dist)
#src             continue
#src         end
#src         dist += edge.cost
#src         if dist < current
#src             current = dist
#src             bridge_index = edge.bridge_index
#src         end
#src     end
#src     return current, bridge_index
#src end
#src 
#src # Return cumulative distance for all successor nodes:
#src function _dist(graph::Graph, edge::Edge)
#src     return _dist(graph, edge.added_nodes)
#src end
#src 
#src function _dist(graph::Graph, nodes::Vector{<:Node})
#src     dist = 0.0
#src     for node in nodes
#src         d = _dist(graph, node)
#src         if isinf(d)
#src             return d
#src         end
#src         dist += d
#src     end
#src     return dist
#src end
#src 
#src # Distance for a single node:
#src function _dist(graph::Graph, node::Node)
#src     ni = node.index
#src     ## zero-index: implemented function call ⇒ no cost
#src     return iszero(ni) ? 0.0 : graph.dist[ni]
#src end