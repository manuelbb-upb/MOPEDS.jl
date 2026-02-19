abstract type AbstractDiffAdBridge <: AbstractBridge end

struct bridge_diff_ad_calc_oop_Bridge <: AbstractDiffAdBridge end
@concrete struct bridge_diff_ad_Prep <: AbstractPreparation
    bridge
    diff_action
    inner_closure
    ad_prep
end

@concrete struct adClosure <: Function
    inner_prep
    mop
    attr
end

function (cls::adClosure)(x, i::Integer...)
    @unpack inner_prep, mop, attr = cls
    return compute!(inner_prep, mop, attr, x, i...)
end

function (cls::adClosure)(y, x, i::Integer...)
    @unpack inner_prep, mop, attr = cls
    return compute!(inner_prep, mop, attr, y, x, i...)
end

const DIFF_ACTION = Union{
    AbstractProblemAction{typeof(diff), <:Tuple{AbstractFunctionQualifier, RVec}},
}

@nospecialize
bridging_cost(
    ::AbstractDiffAdBridge,
    ::AbstractProblem,
    ::DIFF_ACTION
) = 100.0
@specialize

function is_implemented(
    ::AbstractDiffAdBridge,
    mop::AbstractProblem,
    ::DIFF_ACTION
)
    if !isa(ad_backend(mop), AbstractADType)
        return NotImplemented()
    end
    return IsImplemented()
end

function _required_primal_action(
    ::bridge_diff_ad_calc_oop_Bridge,
    ::AbstractProblemAction{typeof(diff), Tuple{attrT, xT}},
) where {
    attrT <: AbstractFunctionQualifier,
    xT <: RVec
}
    ## we want `x::RVec` instead of `x::xT` so that backends like 
    ## AutoForwardDiff() work, as they might pass dual numbers 
    return ProblemActionTypes(calc, Tuple{attrT, RVec})
end

function required_actions(
    bridge::AbstractDiffAdBridge,
    ::AbstractProblem,
    diff_action::DIFF_ACTION
)
    return (
        _required_primal_action(bridge, diff_action),
    )
end

function prep(
    bridge::AbstractDiffAdBridge,
    executor::AbstractBridgingExecutor,
    mop::AbstractProblem,
    diff_action::DIFF_ACTION
)
    inner_prep = prep(
        executor, mop, _required_primal_action(bridge, diff_action)
    )
    attr = _attr_from_type(_firstArg_Type(diff_action))
    inner_closure = adClosure(
        inner_prep, mop, attr
    )
    ad_prep = _prepare_ad_backend(
        bridge, 
        diff_action,
        inner_closure,
    )
    return bridge_diff_ad_Prep(bridge, diff_action, inner_closure, ad_prep)
end
#=
function _ad_compute(
    x,
    mop, 
    attr,
    inner_prep,
    args...
)
    return compute!(inner_prep, mop, attr, x, args...)
end
=#

function _prepare_ad_backend(
    ::bridge_diff_ad_calc_oop_Bridge,
    ::ProblemActionTypes{typeof(diff), Tuple{attrT, xT}},
    inner_closure
) where {attrT<:AbstractFunctionQualifier, xT<:RVec}
    !isconcretetype(xT) && return nothing
    
    @unpack mop = inner_closure
    bcknd = ad_backend(mop)
    n_in = dim(mop, Variables())
    x = xT(undef, n_in)

    return DI.prepare_jacobian(
        inner_closure, bcknd, x
    )
end

function _prepare_ad_backend(
    ::bridge_diff_ad_calc_oop_Bridge,
    diff_action ::ProblemActionArgs{typeof(diff), Tuple{attrT, xT}},
    inner_closure
) where {attrT<:AbstractFunctionQualifier, xT<:RVec}
    attr, x = diff_action.args
    @unpack mop = inner_closure
    bcknd = ad_backend(mop)
    return DI.prepare_jacobian(
        inner_closure, bcknd, x
    )
end

function compute!(
    p::bridge_diff_ad_Prep,
    args...
)
    @unpack bridge, diff_action, inner_closure, ad_prep = p
    
    return _diff_ad_compute!(bridge, diff_action, ad_prep, inner_closure, args...)
end

function _diff_ad_compute!(
    ::bridge_diff_ad_calc_oop_Bridge,
    ::AbstractProblemAction{typeof(diff), Tuple{attrT, xUB}},
    ad_prep::DI.Prep,
    inner_closure,
    mop::AbstractProblem,
    attr::attrT,
    x::xT
) where {
    attrT <: AbstractFunctionQualifier,
    xUB <: RVec,
    xT <: xUB
}
    bcknd = ad_backend(mop)
    x = convert(xUB, x)

    return DI.jacobian(
        inner_closure, ad_prep, bcknd, x
    ) |> transpose
end

function _diff_ad_compute!(
    ::bridge_diff_ad_calc_oop_Bridge,
    ::AbstractProblemAction{typeof(diff), Tuple{attrT, xUB}},
    ad_prep::Nothing,
    inner_closure,
    mop::AbstractProblem,
    attr::attrT,
    x::xT
) where {
    attrT <: AbstractFunctionQualifier,
    xUB <: RVec,
    xT <: xUB
}
    bcknd = ad_backend(mop)
    return DI.jacobian(
        inner_closure, bcknd, x
    ) |> transpose
end