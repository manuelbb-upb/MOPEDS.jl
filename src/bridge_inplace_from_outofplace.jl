struct inplace_from_outofplace_Bridge <: AbstractBridge end
@concrete struct inplace_from_outofplace_Prep <: AbstractPreparation
    ip_action
    inner_prep
end

const INPLACE_ACTION = Union{
    AbstractProblemAction{typeof(calc!), <:Tuple{AbstractFunctionQualifier, RVec, RVec}},
    AbstractProblemAction{typeof(calc!), <:Tuple{AbstractFunctionQualifier, RMat, RMat}},
    AbstractProblemAction{typeof(calc!), <:Tuple{AbstractFunctionQualifier, RRef, RVec, Integer}},
    AbstractProblemAction{typeof(calc!), <:Tuple{AbstractFunctionQualifier, RVec, RMat, Integer}},
}

@nospecialize
bridging_cost(
    ::inplace_from_outofplace_Bridge,
    ::AbstractProblem,
    ::INPLACE_ACTION
) = 0.1
@specialize

function _required_oop_action(
    ip_action :: AbstractProblemAction{func_Type, args_Type}
) where {func_Type, args_Type <: Tuple}
    @unpack func = ip_action
    return __required_oop_action(
        func, args_Type.parameters...
    )
end

function __required_oop_action(
    ::typeof(calc!),
    attrT::Type{<:AbstractFunctionQualifier}, 
    yT::Type{<:RVec}, 
    xT::Type{<:RVec}, 
)
    return ProblemActionTypes(calc, Tuple{attrT, xT})
end

function __required_oop_action(
    ::typeof(calc!),
    attrT::Type{<:AbstractFunctionQualifier}, 
    yT::Type{<:RMat}, 
    xT::Type{<:RMat}, 
)
    return ProblemActionTypes(calc, Tuple{attrT, xT})
end

function __required_oop_action(
    ::typeof(calc!),
    attrT::Type{<:AbstractFunctionQualifier}, 
    yT::Type{<:RRef}, 
    xT::Type{<:RVec}, 
    iT::Type{<:Integer}
)
    return ProblemActionTypes(calc, Tuple{attrT, xT, iT})
end

function __required_oop_action(
    ::typeof(calc!),
    attrT::Type{<:AbstractFunctionQualifier}, 
    yT::Type{<:RVec}, 
    xT::Type{<:RMat}, 
    iT::Type{<:Integer}
)
    return ProblemActionTypes(calc, Tuple{attrT, xT, iT})
end

function is_implemented(
    ::inplace_from_outofplace_Bridge,
    ::AbstractProblem,
    ::INPLACE_ACTION
)
    return IsImplemented()
end

function required_actions(
    ::inplace_from_outofplace_Bridge,
    ::AbstractProblem,
    ip_action::INPLACE_ACTION
)
    return (
        _required_oop_action(ip_action),
    )
end

function prep(
    ::inplace_from_outofplace_Bridge,
    executor::AbstractBridgingExecutor,
    mop::AbstractProblem,
    ip_action::INPLACE_ACTION
)
    oop_action = _required_oop_action(ip_action)
    inner_prep = prep(executor, mop, oop_action)
    return inplace_from_outofplace_Prep(ip_action, inner_prep)
end

function compute!(
    p::inplace_from_outofplace_Prep,
    args...
)
    @unpack ip_action, inner_prep = p
    @unpack func = ip_action
    args_Type = _args_Type(ip_action)
    return _inplace_from_outofplace_compute!(
        func, args_Type, inner_prep, args...)
end

function _inplace_from_outofplace_compute!(
    ::typeof(calc!),
    ip_args_Type::Type{<:Tuple{attrT, yUB, xUB}},
    inner_prep,
    mop,
    attr::attrT,
    y :: yT,
    x :: xT
) where {
    yUB<:RVec, xUB<:RVec,
    attrT <: AbstractFunctionQualifier,
    yT <: yUB,
    xT <: xUB
}
    _y = compute!(inner_prep, mop, attr, x)
    copyto!(y, _y)
    return nothing
end

function _inplace_from_outofplace_compute!(
    ::typeof(calc!),
    ip_args_Type::Type{<:Tuple{attrT, yUB, xUB}},
    inner_prep,
    mop,
    attr::attrT,
    y :: yT,
    x :: xT
) where {
    yUB <: RMat, xUB <: RMat,
    attrT <: AbstractFunctionQualifier,
    yT <: yUB,
    xT <: xUB
}
    _y = compute!(inner_prep, mop, attr, x)
    copyto!(y, _y)
    return nothing
end 

function _inplace_from_outofplace_compute!(
    ::typeof(calc!),
    ip_args_Type::Type{<:Tuple{attrT, yUB, xUB, iUB}},
    inner_prep,
    mop,
    attr::attrT,
    y :: yT,
    x :: xT,
    i :: iT
) where {
    yUB<:RRef, xUB<:RVec, iUB<:Integer,
    attrT <: AbstractFunctionQualifier,
    yT <: yUB,
    xT <: xUB,
    iT <: iUB
}
    _y = compute!(inner_prep, mop, attr, x, i)
    y[] = _y   
    return nothing
end

function _inplace_from_outofplace_compute!(
    ::typeof(calc!),
    ip_args_Type::Type{<:Tuple{attrT, yUB, xUB, iUB}},
    inner_prep,
    mop,
    attr::attrT,
    y :: yT,
    x :: xT,
    i :: iT
) where {
    yUB<:RVec, xUB<:RMat, iUB<:Integer,
    attrT <: AbstractFunctionQualifier,
    yT <: yUB,
    xT <: xUB,
    iT <: iUB
}
    _y = compute!(inner_prep, mop, attr, x, i)
    copyto!(y, _y)
    return nothing
end