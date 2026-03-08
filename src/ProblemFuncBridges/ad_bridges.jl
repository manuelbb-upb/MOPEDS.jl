abstract type AbstractADBridge <: AbstractBridge end

@concrete struct ADPreparation <: AbstractPreparation
    daction
    paction
    bcknd
    cls
    prep_DI
end

_diff_action_supported(::AbstractADBridge, daction) = NotImplemented()
_ad_src_action(::AbstractADBridge, daction) = nothing :: ProblemFunctionAction

@nospecialize
function bridging_cost(
    bridge::AbstractADBridge,
    ::AbstractProblem,
    ::ProblemFunctionAction,
    args...
)
    return bridge.cost
end
@specialize

const DEFAULT_AD_COST = 1e6

@concrete struct ADClosure <: Function
    mop
    prep
end

function (cls::ADClosure)(args...)
    @unpack prep, mop = cls
    return compute(prep, mop, args...)
end

#=
const PRIMALS_SPEC = typeof(_spec(primals))
const PRIMALS_ACTION = ProblemFunctionAction{
    <:AbstractFunctionQualifier,
    PRIMALS_SPEC
}

const PRIMALS!_SPEC = typeof(_spec(primals!))
const PRIMALS!_ACTION = ProblemFunctionAction{
    <:AbstractFunctionQualifier,
    PRIMALS!_SPEC
}
=#

for (_diff_fn, _di_op, di_prep) in (
    (:gradient, :gradient, :prepare_gradient),
    (:jacobian, :jacobian, :prepare_jacobian),
    (:primal_and_gradient, :value_and_gradient, :prepare_gradient),
    (:primals_and_jacobian, :value_and_jacobian, :prepare_jacobian),
)
    for diff_ip = (false, true)

        diff_fn = diff_ip ? Symbol(_diff_fn, :!) : _diff_fn
        di_op = diff_ip ? Symbol(_di_op, :!) : _di_op
        
        const_spec = Symbol("$(uppercase(string(diff_fn)))_SPEC")
        const_action = Symbol("$(uppercase(string(diff_fn)))_ACTION")

        di_opfunc = getfield(DI, di_op)
        di_prepfunc = getfield(DI, di_prep)

        @eval const $(const_spec) = typeof(_spec($(diff_fn)))
        @eval const $(const_action) = ProblemFunctionAction{
            <:AbstractFunctionQualifier,
            $(const_spec)
        }

        @eval _di_op(::$(const_spec)) = $(di_opfunc)
        @eval _di_op(::$(const_action)) = $(di_opfunc)
        @eval _di_prep(::$(const_spec)) = $(di_prepfunc)
        @eval _di_prep(::$(const_action)) = $(di_prepfunc)
        #@eval _di_src_spec(::$(const_spec)) = $(di_src_spec)
        #@eval _di_src_spec(::$(const_action)) = $(di_src_spec)
        #=@eval function _di_src_action(
            daction :: $(const_action)
        )
            return _action(_di_src_spec(daction); attr = _attr(daction))
        end
        =#
    end
end

const DIFF_ACTION = Union{
    GRADIENT_ACTION,
    JACOBIAN_ACTION,
    PRIMAL_AND_GRADIENT_ACTION,
    PRIMALS_AND_JACOBIAN_ACTION,
    GRADIENT!_ACTION,
    JACOBIAN!_ACTION,
    PRIMAL_AND_GRADIENT!_ACTION,
    PRIMALS_AND_JACOBIAN!_ACTION
}
#=
function _ad_possible(
    daction::DIFF_ACTION, saction::ProblemFunctionAction
)
    ## `saction` corresponds to `primals`, `primal`, `primals!`
    _attr(daction) !== _attr(saction) && return NotImplemented()

    if _mutation(saction) === FuncOutOfPlace()
        ## all operators can be computed from `primals`/`primal`
        return IsImplemented()
    end
    if _covalence(daction) === FuncVector()
        ## vector derivatives can be computed from `primals!`
        return IsImplemented()
    end
    return NotImplemented()
end
=#

@nospecialize
function is_implemented(
    executor::AbstractBridgingExecutor,
    bridge::AbstractADBridge,
    mop::AbstractProblem,
    daction::DIFF_ACTION,
    args...
)
    bcknd = ad_backend(executor)
    !(bcknd isa AbstractADType) && return NotImplemented()
    impls = _diff_action_supported(bridge, bcknd, daction)
    impls === NotImplemented() && return impls
    #=
    src_action = _ad_src_action(bridge, daction)
    return _ad_possible(daction, src_action)
    =#
    return IsImplemented()
end

Bridging._preparation_success(
    p::ADPreparation
) = isnothing(p.cls) ? Bridging.PreparationInsuccessful() : Bridging.PreparationSuccessful()
@specialize

function prepare_bridge!(
    executor::AbstractBridgingExecutor,
    bridge::AbstractADBridge,
    mop::AbstractProblem,
    daction::DIFF_ACTION,
    args...
)
    paction = _ad_src_action(bridge, daction)
    pargs_m, dargs_m, args_i = __prepare_ad_args(daction, paction, args...)
    x, i... = args_i
    pprep = prepare!(executor, mop, paction, pargs_m..., x, i...)
    if Bridging._preparation_success(pprep) === Bridging.PreparationSuccessful()
        bcknd = ad_backend(executor)
        pcls = ADClosure(mop, pprep)
        ctx = DI.Constant.(i)
        DIprepfunc = _di_prep(daction)
        prep_DI = if _mutation(paction) === FuncOutOfPlace()
        DIprepfunc(
                pcls, bcknd, x, ctx...
            )        else
            DIprepfunc(
                pcls, dargs_m..., bcknd, x, ctx...
            )
        end
    else
        prep_DI = pcls = nothing
    end
    return ADPreparation(daction, paction, bcknd, pcls, prep_DI)
end

function compute(
    p :: ADPreparation,
    mop :: AbstractProblem,
    args...
)
    @unpack daction, paction, bcknd, cls, prep_DI = p
    pargs_m, dargs_m, args_i = __prepare_ad_args(daction, paction, args...)
    x, i... = args_i
 
    DIop = _di_op(daction)
    ctx = DI.Constant.(i)
    return DIop(cls, dargs_m..., prep_DI, bcknd, x, ctx...)
end

function __prepare_ad_args(
    daction, paction, args...
)
    lm = _lenval_mutArgs(daction)
    dargs_m, args_i = Base.IteratorsMD.split(args, lm)

    if _mutation(paction) === FuncInPlace()
        if lm === Val(1)
            x = first(args_i)
            y = similar(x, dim(mop, _attr(daction)))
            pargs_m = (y,)
            dargs_m = pushfirst!!(dargs_m, y)
        else
            pargs_m = Base.split(dargs_m, Val(1)) |> first
        end
    else
        pargs_m = ()
    end
    return pargs_m, dargs_m, args_i
end

@kwdef struct ad_diff_from_oop_Bridge <: AbstractADBridge
    cost :: Float64 = DEFAULT_AD_COST
end

function _diff_action_supported(
    ::ad_diff_from_oop_Bridge,
    bcknd,
    daction :: DIFF_ACTION
)
    return IsImplemented()
end

function _ad_src_action(
    ::ad_diff_from_oop_Bridge, 
    daction :: DIFF_ACTION
)
    pspec = ProblemFunctionSpec(
        FuncOutOfPlace(),
        FuncPrimals(),
        FuncUnbatched(),
        _covalence(daction)
    )
    return _action(pspec; attr = _attr(daction))
end

@kwdef struct ad_diff_vec_from_ip_Bridge <: AbstractADBridge
    cost :: Float64 = DEFAULT_AD_COST
end

function _diff_action_supported(
    ::ad_diff_vec_from_ip_Bridge,
    bcknd,
    daction :: DIFF_ACTION
)
    if _covalence(daction) === FuncVector()
        if DI.inplace_support(bcknd) === DI.InPlaceSupported()
            return IsImplemented()
        end
    end
    return NotImplemented()
end

function _ad_src_action(
    ::ad_diff_vec_from_ip_Bridge, 
    daction :: DIFF_ACTION
)
    pspec = ProblemFunctionSpec(
        FuncInPlace(),
        FuncPrimals(),
        FuncUnbatched(),
        FuncVector()
    )
    return _action(pspec; attr = _attr(daction))
end

#=
@kwdef struct jacobian_from_primals_Bridge <: AbstractADBridge
    cost ::Float64 = DEFAULT_AD_COST
end
@concrete struct jacobian_from_primals_Prep <: AbstractADPreparation 
    cls
    prep_DI
end

@nospecialize
function is_implemented(
    ::jacobian_from_primals_Bridge,
    mop::AbstractProblem,
    ::JACOBIAN_ACTION,
    x::RVec
)
    return _ad_implemented(mop)
end

Bridging._preparation_success(
    p::jacobian_from_primals_Prep
) = isnothing(p.cls) ? Bridging.PreparationInsuccessful() : Bridging.PreparationSuccessful()

function _ad_implemented(mop)
    (ad_backend(mop) isa AbstractADType) && return IsImplemented()
    return NotImplemented()
end
@specialize

function prepare_bridge!(
    executor::AbstractBridgingExecutor,
    ::jacobian_from_primals_Bridge,
    mop::AbstractProblem,
    jaction::JACOBIAN_ACTION,
    x::RVec
)
    paction = _action(_spec(PRIMALS_SPEC); attr = _attr(jaction))
    pprep = prepare!(executor, mop, paction, x)
    bcknd = ad_backend(mop)
    if Bridging._preparation_success(pprep) === Bridging.PreparationSuccessful()
        pcls = _ad_closure(; mop, prep = pprep, i = nothing )
        prep_DI = DI.prepare_jacobian(
            pcls, bcknd, x
        )
    else
        prep_DI = pcls = nothing
    end
    return jacobian_from_primals_Prep(pcls, prep_DI)
end

function compute(
    p :: jacobian_from_primals_Prep,
    mop :: AbstractProblem,
    x :: RVec
)
    @unpack cls, prep_DI = p
    bcknd = ad_backend(mop)
    return DI.jacobian(cls, prep_DI, bcknd, x)
end
=#
#=
struct bridge_diff_ad_calc_oop_Bridge <: AbstractDiffAdBridge end
@concrete struct bridge_diff_ad_Prep <: AbstractPreparation
    bridge
    diff_action
    inner_closure
    ad_prep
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
    attr = _attr(_firstArg_Type(diff_action))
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
=#