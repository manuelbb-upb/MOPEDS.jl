import BangBang: push!!
struct outofplace_from_inplace_Bridge <: AbstractBridge end
@concrete struct outofplace_from_inplace_Prep <: AbstractPreparation
    oop_action
    inner_prep
end

const OUTOFPLACE_ACTION = AbstractProblemFuncAction{
    <:AbstractFunctionQualifier,
    <:ProblemFunctionSpec{
        FuncOutOfPlace, 
        <:AbstractFunctionOrderTrait, 
        <:AbstractBatchedTrait, 
        <:AbstractCovalenceTrait
    },
    <:Tuple, <:Tuple, <:Tuple
}

@nospecialize
function bridging_cost(
    ::outofplace_from_inplace_Bridge,
    ::AbstractProblem,
    ::OUTOFPLACE_ACTION
)
    #src #TODO: make depend on float type and dimensions?
    return 1.0
end

function is_implemented(
    ::outofplace_from_inplace_Bridge,
    ::AbstractProblem,
    ::OUTOFPLACE_ACTION
)
    return IsImplemented()
end

function required_actions(
    ::outofplace_from_inplace_Bridge,
    ::AbstractProblem,
    oop_action::OUTOFPLACE_ACTION
)
    return (
        _required_ip_action(oop_action),
    )
end
@specialize

function _required_ip_action(
    oop_action :: AbstractProblemFuncAction{
        attr_Type, spec_Type, outArgs_Type, mutArgs_Type, inArgs_Type}
) where {attr_Type, spec_Type, outArgs_Type, mutArgs_Type, inArgs_Type}
    #src #TODO this could be `@generated` because all the information is in the types
    attr = _attr(oop_action)
    oop_spec = _spec(oop_action)
    ip_spec = ProblemFunctionSpec(
        FuncInPlace(), _order(oop_spec), _batched(oop_spec), _covalence(oop_spec)
    )

    ## in simple cases, the out-of-place outArgs match in-place mutArgs,
    ## e.g., `primals(mop, attr, x)` ↔ `primals!(mop, attr, y, x)`
    ## but some in-place functions also have return values,
    ## `yi, dy = primal_and_grandient(mop, attr, x, i)`
    ## `yi = primal_and_grandient!(mop, attr, dy, x, i)`
    ## hence, the oop outArgs have the ip outArgs and then the ip mutArgs
    oop_outArgs_types = outArgs_Type.parameters

    num_ip_outArgs = _num_outArgs(ip_spec)
    @assert num_ip_outArgs + _num_mutArgs(ip_spec) == _num_outArgs(oop_spec)

    ip_outArgs_Type = Tuple{oop_outArgs_types[1:num_ip_outArgs]...}
    ip_mutArgs_Type = Tuple{oop_outArgs_types[num_ip_outArgs+1:end]...}

    return ProblemFuncActionTypes(attr, ip_spec;
        inArgs_Type, 
        mutArgs_Type = ip_mutArgs_Type,
        outArgs_Type = ip_outArgs_Type
    )
end 

function prep(
    ::outofplace_from_inplace_Bridge,
    executor::AbstractBridgingExecutor,
    mop::AbstractProblem,
    oop_action::OUTOFPLACE_ACTION
)
    ip_action = _required_ip_action(oop_action)
    inner_prep = prep(executor, mop, ip_action)
    return outofplace_from_inplace_Prep(oop_action, inner_prep)
end

function compute!(
    p::outofplace_from_inplace_Prep,
    mop::AbstractProblem,
    args...
)
    @unpack oop_action, inner_prep = p
   
    ni = _num_inArgs(oop_action)
    @assert length(args) == ni "Argument length ($(length(args))) mismatch. Besides `mop`, there should $(ni) other input arguments."
    @assert _num_mutArgs(oop_action) == 0 "Exepected zero mutable args for out of place action."

    args_m = _ip_alloc(oop_action, mop, args...)
    res = compute!(inner_prep, mop, args_m..., args...)

    if isnothing(res)
        if lenval(args_m) === Val(1)
            return only(args_m)
        end
        return args_m
    end
    
    if !isa(res, Tuple)
        res = (res,)
    end
    return append!!(res, args_m)
end