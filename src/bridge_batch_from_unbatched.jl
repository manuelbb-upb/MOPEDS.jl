struct batch_from_unbatched_Bridge <: AbstractBridge end
@concrete struct batch_from_unbatched_Prep <: AbstractPreparation
    action
    inner_prep
end

const BATCHED_ACTION = Union{
    ProblemAction{typeof(calc), <:Tuple{AbstractFunctionQualifier, RMat}},
    ProblemAction{typeof(calc), <:Tuple{AbstractFunctionQualifier, RMat, Integer}},
    ProblemAction{typeof(calc!), <:Tuple{AbstractFunctionQualifier, RMat, RMat}},
    ProblemAction{typeof(calc!), <:Tuple{AbstractFunctionQualifier, RVec, RMat, Integer}},
    ProblemAction{typeof(diff), <:Tuple{AbstractFunctionQualifier, RMat}},
}

@nospecialize
bridging_cost(
    ::batch_from_unbatched_Bridge,
    ::AbstractProblem,
    ::BATCHED_ACTION
) = 2.0
@specialize

function _required_unbatched_action(
    action :: ProblemAction{func_Type, args_Type}
) where {func_Type, args_Type <: Tuple}
    @unpack func = action
    return __required_unbatched_action(
        func, args_Type.parameters...
    )
end

function __required_unbatched_action(
    ::typeof(calc),
    attrT::Type{<:AbstractFunctionQualifier}, 
    XT::Type{<:RMat}, 
)
    eT = _eltype_ub(XT)
    xT = AbstractVector{<:eT}
    #src xT = _similar_array_type(Val(1), XT)
    return ProblemAction(calc, Tuple{attrT, xT})
end

function __required_unbatched_action(
    ::typeof(calc), 
    attrT::Type{<:AbstractFunctionQualifier}, 
    XT::Type{<:RMat}, 
    iT::Type{<:Integer}
)
    eT = _eltype_ub(XT)
    xT = AbstractVector{<:eT}
    #src xT = _similar_array_type(Val(1), XT)
    return ProblemAction(calc, Tuple{attrT, xT, iT})
end

function __required_unbatched_action(
    ::typeof(calc!),
    attrT::Type{<:AbstractFunctionQualifier}, 
    YT::Type{<:RMat},
    XT::Type{<:RMat},
)
    exT = _eltype_ub(XT)
    xT = AbstractVector{<:exT}

    eyT = _eltype_ub(YT)
    yT = AbstractVector{<:eyT}

    return ProblemAction(calc!, Tuple{attrT, yT, xT})
end

function __required_unbatched_action(
    ::typeof(calc!),
    attrT::Type{<:AbstractFunctionQualifier}, 
    YT::Type{<:RMat},
    XT::Type{<:RMat},
    iT::Type{<:Integer}
)
    exT = _eltype_ub(XT)
    xT = AbstractVector{<:exT}

    eyT = _eltype_ub(YT)
    yT = ZeroDimArray{<:eyT}

    return ProblemAction(calc!, Tuple{attrT, yT, xT, iT})
end

function __required_unbatched_action(
    ::typeof(diff),
    attrT::Type{<:AbstractFunctionQualifier}, 
    XT::Type{<:RMat}, 
)
    eT = _eltype_ub(XT)
    xT = AbstractVector{<:eT}
    return ProblemAction(diff, Tuple{attrT, xT})
end

function is_implemented(
    ::batch_from_unbatched_Bridge,
    ::AbstractProblem,
    ::BATCHED_ACTION
)
    return IsImplemented()
end

function required_actions(
    ::batch_from_unbatched_Bridge,
    ::AbstractProblem,
    baction::BATCHED_ACTION
)
    return (
        _required_unbatched_action(baction),
    )
end

function prep(
    ::batch_from_unbatched_Bridge,
    executor::AbstractBridgingExecutor,
    mop::AbstractProblem,
    action::BATCHED_ACTION
)
    inner_prep = prep(executor, mop, _required_unbatched_action(action))
    return batch_from_unbatched_Prep(action, inner_prep)
end

function compute!(
    p::batch_from_unbatched_Prep,
    args...
)
    @unpack action, inner_prep = p
    @unpack func = action
    args_Type = _args_Type(action)
    return _batched_from_unbatched_compute!(func, args_Type, inner_prep, args...)
end

function _batched_from_unbatched_compute!(
    ::typeof(calc),
    ::Type{<:Tuple{attrT, xUB}},
    inner_prep,
    mop,
    attr::attrT,
    X::XT
) where {
    xUB <: RMat,
    XT <: xUB,
    attrT <: AbstractFunctionQualifier
}
    num = size(X, 2)
    y = alloc_primals_batch(mop, attr, num)
    for (j, x) = enumerate(eachcol(X))
        y[:, j] = compute!(inner_prep, mop, attr, x)
    end
    return y
end

function _batched_from_unbatched_compute!(
    ::typeof(calc),
    ::Type{<:Tuple{attrT, xUB, iUB}},
    inner_prep,
    mop,
    attr::attrT,
    X::XT,
    i::iT
) where {
    xUB <: RMat,
    iUB <: Integer,
    XT <: xUB,
    iT <: iUB,
    attrT <: AbstractFunctionQualifier
}
    num = size(X, 2)
    y = alloc_primal_batch(mop, attr, i, num)
    for (j, x) = enumerate(eachcol(X))
        y[:, j] = compute!(inner_prep, mop, attr, x, i)
    end
    return y
end

function _batched_from_unbatched_compute!(
    ::typeof(calc!),
    ::Type{<:Tuple{attrT, yUB, xUB}},
    inner_prep,
    mop,
    attr::attrT,
    Y::YT,
    X::XT,
) where {
    xUB <: RMat,
    yUB <: RMat,
    XT <: xUB,
    YT <: yUB,
    attrT <: AbstractFunctionQualifier
}
    for (j, x) = enumerate(eachcol(X))
        y = @view(Y[:, j])
        compute!(inner_prep, mop, attr, y, x)
    end
    return nothing
end

function _batched_from_unbatched_compute!(
    ::typeof(calc!),
    ::Type{<:Tuple{attrT, yUB, xUB, iUB}},
    inner_prep,
    mop,
    attr::attrT,
    Y::YT,
    X::XT,
    i::iT
) where {
    yUB <: RVec,
    xUB <: RMat,
    iUB <: Integer,
    YT <: yUB,
    XT <: xUB,
    iT <: iUB,
    attrT <: AbstractFunctionQualifier
}
    for (j, x) = enumerate(eachcol(X))
        y = @view(Y[j])    
        compute!(inner_prep, mop, attr, y, x)
    end
    return nothing
end

function _batched_from_unbatched_compute!(
    ::typeof(diff),
    ::Type{<:Tuple{attrT, xUB}},
    inner_prep,
    mop,
    attr::attrT,
    X::XT
) where {
    xUB <: RMat,
    XT <: xUB,
    attrT <: AbstractFunctionQualifier
}
    num = size(X, 2)
    Dy = alloc_gradients_batch(mop, attr, num)
    for (j, x) = enumerate(eachcol(X))
        Dyj = @view(Dy[:, :, j])
        Dyj = compute!(inner_prep, mop, attr, x)
    end
    return Dy
end
#=
tupstack(y) = _stack(y)
tupstack(y::Tuple) = _stack.(y)

tupstack(a, b)=_stack(a, b)
function tupstack(a::Tuple, b::Tuple)
    return _stack.(a, b)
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
=#
