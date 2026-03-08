module MOPEDS

import LinearAlgebra as LA

import ConcreteStructs: @concrete
import UnPack: @unpack
import BangBang: push!!, pushfirst!!, pop!!, popfirst!!, append!!, deleteat!!
import Accessors: @set, @reset

#src import StackViews: StackView

import DifferentiationInterface as DI
import DifferentiationInterface: AbstractADType

import DocStringExtensions: TYPEDSIGNATURES

include("Bridging/Bridging.jl")
import .Bridging
import .Bridging: perform_action
import .Bridging: is_implemented, is_generally_implemented, is_implemented_for_args
import .Bridging: IsImplemented, NotImplemented, MaybeImplemented
import .Bridging: AbstractBridge, AbstractPreparation, AbstractBridgingExecutor
import .Bridging: compute, prepare!, prepare_bridge!, finalize_preparation, bridging_cost
import .Bridging: BridgedWrapper, DEFAULT_BRIDGING_COST
import .Bridging: ad_backend

const ZeroDimArray{F} = Union{AbstractArray{F, 0}, Base.RefValue{F}}

const RRef = ZeroDimArray{<:Real} 
const RVec = AbstractVector{<:Real}
const RMat = AbstractMatrix{<:Real}
const RTensor = AbstractArray{<:Real, 3}

const RRefOrVec = Union{RRef, RVec}
const RVecOrMat = Union{RVec, RMat}
const RMatOrTensor = Union{RMat, RTensor}

const FRef = Union{AbstractArray{<:AbstractFloat, 0}, Base.RefValue{<:AbstractFloat}}
const FVec = AbstractVector{<:AbstractFloat}
const FMat = AbstractMatrix{<:AbstractFloat}
const FTensor = AbstractArray{<:AbstractFloat, 3}

const FRefOrVec = Union{FRef, FVec}
const FVecOrMat = Union{FVec, FMat}
const FMatOrTensor = Union{FMat, FTensor}

_ensure_tuple(t::Tuple) = t
_ensure_tuple(x) = (x,)

function _select_lastdim(arr::AbstractArray{<:Any, N}, i) where N
    return selectdim(arr, N, i)
end

function _undef_array(T::DataType, sz...)
    return Array{T}(undef, sz...)
end

# stacking reducer for tuples of numbers or arrays
tupstack(y) = _stack(y)
tupstack(y::Tuple) = map(_stack, y)

tupstack(a, b)=_stack(a, b)
function tupstack(a::Tuple, b::Tuple)
    return map(_stack, a, b)
end

_stack(y::Number) = cat(y; dims=Val(1))
_stack(y::AbstractArray{T, N}) where {T, N} = cat(y; dims=Val(N+1))
_stack(a::Number, b::Number) = cat(a, b; dims=Val(1))::AbstractVector
function _stack(
    a::AbstractArray{T, N}, b::AbstractArray{F, N}
) where {T, F, N}
    S = Base.promote_type(T, F)
    return cat(a, b; dims=Val(N+1))::AbstractArray{S, N+1}
end
function _stack(a::AbstractVector, b::Number)
    return cat(a, b; dims=Val(1))::AbstractVector
end
function _stack(a::AbstractArray{T, N}, b::AbstractArray{F, M}) where {T, N, F, M}
    @assert M == N-1
    S = Base.promote_type(T, F)
    return cat(a, b; dims=Val(N))::AbstractArray{S, N}
end

@generated function _typed_array_type(
    ::Type{arrT}, ::Type{elT}
) where {elT, N, T, arrT <: AbstractArray{<:T, N}}
    W = Base.typename(arrT).wrapper
    newT = W{elT, N}
    :($newT)
end

@generated function _eltype_ub(
    ::Type{arrT}
) where {arrT <: AbstractArray}
    elT = if arrT isa DataType
        eltype(arrT)
    else
        Base.unwrap_unionall(arrT).parameters[1]    # DataType or TypeVar
    end
    if elT isa TypeVar
        elT = elT.ub
    end
    :($elT)
end

@generated function _eltype_ub_tuple(
    ::Type{args_Type}
) where {args_Type <: Tuple}
    ubs = ()
    for arrT in args_Type.parameters
        eT = if arrT <: AbstractArray
            _eltype_ub(arrT)
        else
            arrT
        end
        ubs = push!!(ubs, eT)
    end
    :($ubs)
end

"""
    _similar_array_type(::Val{N}, ::Type{arrT}) where {N, arrT<:AbstractArray}

Given a wrapped dimension value `N` and some array type `arrT`, 
return a new array type that
1) has the same constraints on element types as `arrT` and
2) has dimension `N`.

This function is `@generated` to make it type stable.
It is meant to reformulate call signatures in bridges.

# Examples

```julia-repl
julia> _similar_array_type(Val(1), Matrix{Float64})
Vector{Float64}
julia> _similar_array_type(Val(2), Vector{<:Real})
Matrix{<:Real}
julia> _similar_array_type(Val(2), AbstractVector{<:Real})
AbstractMatrix{<:Real}
```
"""
@generated function _similar_array_type(
    ::Val{N}, ::Type{arrT}
) where {N, arrT <: AbstractArray}
    elT = if arrT isa DataType
        eltype(arrT)
    else
        Base.unwrap_unionall(arrT).parameters[1]    # DataType or TypeVar
    end
    W = Base.typename(arrT).wrapper
    newT = W{elT, N}
    if elT isa TypeVar
        newT = UnionAll(elT, newT)
    end
    :($newT)
end

_similar_mutable_array_type(
    dim_val, arrT
) = _similar_array_type(dim_val, arrT)

@concrete struct MissingMethodError <: Exception
    func
    args
end

function Base.showerror(
    io::IO, e::MissingMethodError
) 
    args_Type_str = join([typeof(a) for a = e.args], ", ")
    print(io, """
    MissingMethodError: Function `$(e.func)` needs a specialized method 
    with signature more specific than
    `Tuple{$(typeof(e.func)), $(args_Type_str)}`""")
end

include("static_which.jl")

include("problem_interface.jl")
include("problem_actions.jl")
#include("lin_constraints.jl")
include("ProblemFuncBridges/utils.jl")
include("ProblemFuncBridges/bridge_inplace_from_outofplace.jl")
include("ProblemFuncBridges/bridge_outofplace_from_inplace.jl")
include("ProblemFuncBridges/bridge_batched_from_unbatched.jl")
include("ProblemFuncBridges/bridge_unbatched_from_batched.jl")
include("ProblemFuncBridges/bridge_vector_from_scalar.jl")
include("ProblemFuncBridges/bridge_scalar_from_vector.jl")
include("ProblemFuncBridges/ad_bridges.jl")
#include("bridge_diff_ad_backend.jl")

#=
include("static_which.jl")
include("bridges.jl")
include("diff_bridges.jl")

include("bridged_problem.jl")

=#

include("TestProbs/TestProbs.jl")
import .TestProbs

end
