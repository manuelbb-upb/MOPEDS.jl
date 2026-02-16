abstract type AbstractDiffAdBridge <: AbstractBridge end

struct bridge_diff_ad_calc_oop_Bridge <: AbstractDiffAdBridge end
@concrete struct bridge_diff_ad_Prep <: AbstractPreparation
    bridge
    diff_action
    inner_prep
    ad_prep
end

_diff_bridge_prep_Type(::bridge_diff_ad_calc_oop_Bridge                                                             )

const DIFF_ACTION = Union{
    ProblemAction{typeof(diff), <:Tuple{AbstractFunctionQualifier, RVec}},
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
    ::AbstractProblem,
    ::DIFF_ACTION
)
    if !isa(ad_backend(mop), AbstractADType)
        return NotImplemented()
    end
    return IsImplemented()
end

function _required_primal_action(
    ::bridge_diff_ad_calc_oop_Bridge,
    ::ProblemAction{typeof(diff), Tuple{attrT, xT}},
) where {
    attrT <: AbstractFunctionQualifier,
    xT <: RVec
}
    ## we want `x::RVec` instead of `x::xT` so that backends like 
    ## AutoForwardDiff() work, as they might pass dual numbers 
    return ProblemAction(calc, Tuple{attrT, RVec})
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
    ad_prep = _prepare_ad_backend(
        mop,
        bridge, 
        diff_action,
        inner_prep
    )
    return bridge_diff_ad_Prep(bridge, diff_action, inner_prep, ad_prep)
end

function _ad_compute(
    x,
    mop, 
    attr,
    inner_prep,
    args...
)
    return compute!(inner_prep, mop, attr, x, args...)
end

function _prepare_ad_backend(
    mop::AbstractProblem,
    ::bridge_diff_ad_calc_oop_Bridge,
    ::ProblemAction{typeof(diff), Tuple{attrT, xT}},
    inner_prep
) where {attrT<:AbstractFunctionQualifier, xT<:RVec}
    !isconcretetype(xT) && return nothing

    bcknd = ad_backend(mop)
    n_in = dim(mop, Variables())
    attr = _attr_from_type(attrT)
    x = xT(undef, n_in)
    return DI.prepare_jacobian(
        _ad_compute, bcknd, x, DI.Constant(mop), DI.Constant(attr), DI.Cache(inner_prep)
    )
end

function compute!(
    p::bridge_diff_ad_Prep,
    args...
)
    @unpack bridge, diff_action, inner_prep, ad_prep = p
    
    return _diff_ad_compute!(bridge, diff_action, inner_prep, args...)
end

function _diff_ad_compute!(
    ::bridge_diff_ad_calc_oop_Bridge,
    ::ProblemAction{typeof(diff), Tuple{attrT, xUB}},
    inner_prep,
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

end