struct inplace_from_outofplace_Bridge <: AbstractBridge end
@concrete struct inplace_from_outofplace_Prep <: AbstractPreparation
    ip_action
    oop_prep
end

@nospecialize
function finalize_preparation(
    executor::AbstractBridgingExecutor,
    prep::inplace_from_outofplace_Prep,
    implementor, action, args...
)
    return inplace_from_outofplace_Prep(
        prep.ip_action,
        finalize_preparation(executor, prep.oop_prep, implementor, action, args...)
    )
end
@specialize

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
function is_implemented(
    ::inplace_from_outofplace_Bridge,
    ::AbstractProblem,
    ::INPLACE_ACTION,
    args...
)
    return IsImplemented()
end

function bridging_cost(
    ::inplace_from_outofplace_Bridge,
    ::AbstractProblem,
    ::INPLACE_ACTION,
    args...
)
    return 1e-5 * DEFAULT_BRIDGING_COST
end

function prepare_bridge!(
    executor::AbstractBridgingExecutor,
    ::inplace_from_outofplace_Bridge,
    mop::AbstractProblem,
    action::INPLACE_ACTION,
    #attr::AbstractFunctionQualifier, 
    args...
)
    ip_spec = action.spec
    oop_spec = (@set ip_spec.mutation = FuncOutOfPlace())
    oop_action = ProblemFuncActionTypes(_attr(action), oop_spec)

    ## the desired inplace action has mutable arguments 
    ## and other non-mutable inputs; 
    ## split, and only pass non-mutable inputs to out-of-place action:
    lm = _lenval_mutArgs(ip_spec)
    _args = Base.IteratorsMD.split(args, lm)
    oop_prep = prepare!(executor, mop, oop_action, _args[2]...)
    return inplace_from_outofplace_Prep(action, oop_prep)
end
@specialize

function compute(
    p::inplace_from_outofplace_Prep,
    mop::AbstractProblem,
    #attr::AbstractFunctionQualifier,
    args...
)
    @unpack ip_action, oop_prep = p
   
    ni = _num_inArgs(ip_action)
    nm = _num_mutArgs(ip_action)
    no = _num_outArgs(ip_action)
    @assert length(args) == nm + ni "Argument length ($(length(args))) mismatch. Besides `mop`, there should be $(nm) mutable and $(ni) other input arguments."

    lm = _lenval_mutArgs(ip_action)
    args_m, args_i = Base.IteratorsMD.split(args, lm)
    res = compute(oop_prep, mop, args_i...)
    
    lo = _lenval_outArgs(ip_action)

    if lo === Val(0)
        ## in operator has no return value
        if lm === Val(1)
            ## only one mutable argument, copy oop result
            copyto!(only(args_m), res)
        else
            ## copy all oop result values into mutable arguments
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