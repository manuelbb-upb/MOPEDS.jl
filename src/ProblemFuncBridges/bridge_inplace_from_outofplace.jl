struct inplace_from_outofplace_Bridge <: AbstractBridge end
@concrete struct inplace_from_outofplace_Prep <: AbstractPreparation
    ip_action
    oop_action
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
        prep.oop_action,
        finalize_preparation(executor, prep.oop_prep, implementor, action, args...)
    )
end
@specialize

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
    bridge::inplace_from_outofplace_Bridge,
    mop::AbstractProblem,
    ip_action::INPLACE_ACTION,
    args...
)
    return _bridging_cost(bridge, mop, ip_action, args...)   
end

function _bridging_cost(
    bridge::inplace_from_outofplace_Bridge,
    ip_action, mop, ip_args...
)
    return 1e-5 * DEFAULT_BRIDGING_COST
end

function _ip_action_to_oop_action(
    ip_action
)
    ip_spec = _spec(ip_action)
    oop_spec = @set (ip_spec.mutation = FuncOutOfPlace())
    return _action(oop_spec; attr = _attr(ip_action))
end
@specialize

function prepare_bridge!(
    executor::AbstractBridgingExecutor,
    ::inplace_from_outofplace_Bridge,
    mop::AbstractProblem,
    ip_action::INPLACE_ACTION,
    args...
)
    ## create corresponding out-of-place action by toggling trait in in-place spec
    oop_action = _ip_action_to_oop_action(ip_action)

    ## extract only input arguments and prepare out-of-place action
    args_m, args_i = _preprocess_args_inplace_from_outofplace(ip_action, oop_action, mop, args...)
    oop_prep = prepare!(executor, mop, oop_action, args_i...)
    return inplace_from_outofplace_Prep(ip_action, oop_action, oop_prep)
end

function compute(
    p::inplace_from_outofplace_Prep,
    mop::AbstractProblem,
    args...
)
    @unpack ip_action, oop_action, oop_prep = p

    #src ## check input length
    #src ni = _num_inArgs(ip_action)
    #src nm = _num_mutArgs(ip_action)
    #src @assert length(args) == nm + ni "Argument length ($(length(args))) mismatch. Besides `mop`, there should be $(nm) mutable and $(ni) other input arguments."

    ## split of immutable input args and compute out-of-place values from `oop_prep`
    args_m, args_i = _preprocess_args_inplace_from_outofplace(ip_action, oop_action, mop, args...)
    res = compute(oop_prep, mop, args_i...)
    
    lo = _lenval_outArgs(ip_action)

    return _make_inplace_from_outofplace_results(lo, args_m, res)
end

function _preprocess_args_inplace_from_outofplace(
    ip_action, oop_action, mop, args...
)
    ## the desired inplace action has mutable arguments and other non-mutable inputs; 
    ## split to only pass non-mutable inputs towards out-of-place action:
    lm = _lenval_mutArgs(ip_action)
    args_m, args_i = Base.IteratorsMD.split(args, lm)
    return args_m, args_i
end

function _make_inplace_from_outofplace_results(
    :: Val{0}, 
    args_m :: NTuple{1, AbstractArray{<:Real, D}}, 
    res :: AbstractArray{<:Real, D}
) where D
    copyto!(only(args_m), res)
    return nothing
end

function _make_inplace_from_outofplace_results(
    :: Val{0}, 
    args_m :: Tuple{Vararg{AbstractArray{<:Real}, N}},
    res :: Tuple{Vararg{AbstractArray{<:Real}, N}},
) where N
    for (trgt, src) in zip(args_m, res)
        copyto!(trgt, src)
    end
    return nothing
end

function _make_inplace_from_outofplace_results(
    lo :: Val,
    args_m :: Tuple,
    res
)
    return _make_inplace_from_outofplace_results(
        lo, args_m, (res,)
    )
end

function _make_inplace_from_outofplace_results(
    lo :: Val,
    args_m :: Tuple,
    res :: Tuple
)
    ret, res = Base.IteratorsMD.split(res, lo)
 
    _make_inplace_from_outofplace_results(Val(0), args_m, res)
    
    if lo === Val(1)
        return only(ret)
    end
    return ret
end