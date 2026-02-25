struct inplace_from_outofplace_Bridge <: AbstractBridge end
@concrete struct inplace_from_outofplace_Prep <: AbstractPreparation
    ip_action
    inner_prep
end

const INPLACE_ACTION = AbstractProblemFuncAction{
    <:AbstractFunctionQualifier,
    <:ProblemFunctionSpec{
        FuncInPlace, 
        <:AbstractFunctionOrderTrait, 
        <:AbstractBatchedTrait, 
        <:AbstractCovalenceTrait
    },
    <:Tuple, <:Tuple, <:Tuple
}
#=Union{
    AbstractProblemAction{typeof(calc!), <:Tuple{AbstractFunctionQualifier, RVec, RVec}},
    AbstractProblemAction{typeof(calc!), <:Tuple{AbstractFunctionQualifier, RMat, RMat}},
    AbstractProblemAction{typeof(calc!), <:Tuple{AbstractFunctionQualifier, RRef, RVec, Integer}},
    AbstractProblemAction{typeof(calc!), <:Tuple{AbstractFunctionQualifier, RVec, RMat, Integer}},
}=#

@nospecialize
bridging_cost(
    ::inplace_from_outofplace_Bridge,
    ::AbstractProblem,
    ::INPLACE_ACTION
) = 0.1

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
@specialize

function _required_oop_action(
    ip_action :: AbstractProblemFuncAction{
        attr_Type, spec_Type, outArgs_Type, mutArgs_Type, inArgs_Type}
) where {attr_Type, spec_Type, outArgs_Type, mutArgs_Type, inArgs_Type}
    attr = _attr(ip_action)
    ip_spec = _spec(ip_action)
    oop_spec = ProblemFunctionSpec(
        FuncOutOfPlace(), _order(ip_spec), _batched(ip_spec), _covalence(ip_spec)
    )
    oop_outArgs_Type = if outArgs_Type !== Tuple{}
        ## if in-place action returns something, the out-of-place action should too
        Tuple{outArgs_Type.parameters..., mutArgs_Type.parameters...}
    else
        ## otherwise, out-of-place action should return what is mutated by inplace-action
        mutArgs_Type
    end
    return ProblemFuncActionTypes(attr, oop_spec;
        inArgs_Type, mutArgs_Type = Tuple{}, outArgs_Type = oop_outArgs_Type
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
    mop::AbstractProblem,
    args...
)
    @unpack ip_action, inner_prep = p
   
    ni = _num_inArgs(ip_action)
    nm = _num_mutArgs(ip_action)
    no = _num_outArgs(ip_action)
    @assert length(args) == nm + ni "Argument length ($(length(args))) mismatch. Besides `mop`, there should be $(nm) mutable and $(ni) other input arguments."

    lm = _lenval_mutArgs(ip_action)
    args_m, args_i = Base.IteratorsMD.split(args, lm)
    res = compute!(inner_prep, mop, args_i...)
    
    lo = _lenval_outArgs(ip_action)

    if lo === Val(0)
        if lm === Val(1)
            copyto!(only(args_m), res)
        else
            for i = 1 : nm
                copyto!(args_m[i], res[i])
            end
        end
        return nothing
    end

    if !isa(res, Tuple)
        res = (res,)
    end

    ret, res = Base.IteratorsMD.split(res, lo)
 
    for i = 1 : nm
        copyto!(args_m[i], res[i])
    end
    if lo === Val(1)
        return only(ret)
    end
    return ret
end