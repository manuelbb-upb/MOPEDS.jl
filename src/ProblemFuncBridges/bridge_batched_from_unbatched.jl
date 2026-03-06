struct batched_from_unbatched_Bridge <: AbstractBridge end
@concrete struct batched_from_unbatched_Prep <: AbstractPreparation
    baction
    uaction
    u_prep
end

@nospecialize
function finalize_preparation(
    executor::AbstractBridgingExecutor,
    prep::batched_from_unbatched_Prep,
    implementor, action, args...
)
    return batched_from_unbatched_Prep(
        prep.baction,
        prep.uaction,
        finalize_preparation(executor, prep.u_prep, implementor, action, args...)
    )
end
@specialize

@nospecialize
function is_implemented(
    ::batched_from_unbatched_Bridge,
    ::AbstractProblem,
    ::BATCHED_ACTION,
    args...
)
    return IsImplemented()
end

function bridging_cost(
    bridge::batched_from_unbatched_Bridge,
    mop::AbstractProblem,
    baction::BATCHED_ACTION,
    args...
)
    return _bridging_cost(bridge, mop, baction, args...)
end

function _bridging_cost(
    ::batched_from_unbatched_Bridge,
    mop, baction, bargs...
)

    if _mutation(baction) === FuncInPlace()
        return 1e-4 * DEFAULT_BRIDGING_COST
    end

    ## baction is out-of-place …
    ## if there is a batched inplace action, prefer using that instead;
    ## cost of that bridge is usually high, so double it here
    ## TODO make this more sophisticated/elegant
    cost = bridging_cost(
        outofplace_from_inplace_Bridge(),
        mop, baction, bargs...
    )
    return 2 * cost
end

function _batched_action_to_unbatched_action(
    baction
)
    bspec = _spec(baction)
    uspec = @set (bspec.batched = FuncUnbatched())
    
    return _action(uspec; attr = _attr(baction))
end
@specialize


function prepare_bridge!(
    executor::AbstractBridgingExecutor,
    ::batched_from_unbatched_Bridge,
    mop::AbstractProblem,
    baction::BATCHED_ACTION,
    args...
)
    uaction = _batched_action_to_unbatched_action(baction)
    args_o, args_m, args_i = _preprocess_args_batched_from_unbatched(baction, uaction, mop, args...)
    xs, i... = args_i
    x = _select_lastdim(xs, 1)
    args_m = _select_lastdim.(args_m, 1)
    u_prep = prepare!(executor, mop, uaction, args_m..., x, i...)
    return batched_from_unbatched_Prep(baction, uaction, u_prep)
end

function compute(
    p::batched_from_unbatched_Prep,
    mop::AbstractProblem,
    args...
)
    @unpack baction = p
    return _batched_from_unbatched_compute(_mutation(baction), p, mop, args...)
end

function _batched_from_unbatched_compute(
    ::FuncOutOfPlace, p, mop, xs, i...
)
    @unpack uaction, u_prep = p
    x1 = _select_lastdim(xs, 1)
    res1 = compute(u_prep, mop, x1, i...)
    init = tupstack(res1)
    ## TODO is this fast? pre-allocate results?
    return mapreduce(
        x -> compute(u_prep, mop, x, i...),
        tupstack,
        Iterators.drop(eachcol(xs), 1);
        init
    )
end

function _batched_from_unbatched_compute(
    ::FuncInPlace, p, mop, args...
)
    @unpack baction, uaction, u_prep = p
    args_o, args_m, args_i = _preprocess_args_batched_from_unbatched(baction, uaction, mop, args...)
    
    xs, i... = args_i
    for (k, x) = enumerate(eachcol(xs))
        z = _select_lastdim.(args_m, k)
        out = compute(u_prep, mop, z..., x, i...)
        isnothing(out) && continue

        for (arg_out, v) in zip(args_o, out)
            _select_lastdim(arg_out, k) .= v
        end
    end

    
    lo = _lenval_outArgs(baction)
    #src ret, _ = Base.IteratorsMD.split(_args_m, lo)
    ret, _ = Base.IteratorsMD.split(args_o, lo)

    if ret isa Tuple{}
        return nothing
    end
    #=
    if ret isa Tuple{Vararg{<:Any, 1}}
        return only(ret)
    end
    =#
    if length(ret) == 1
        return only(ret)
    end
    return ret
end

function _preprocess_args_batched_from_unbatched(
    baction, uaction, mop, args...
)
    if _mutation(baction) === FuncOutOfPlace()
        args_o = args_m = ()
        args_i = args
    else
        lm = _lenval_mutArgs(baction)
        ## the unbatched action will always have more output arguments:
        ## batched: primal_and_gradient_batch!(..., ys, dys, xs, i)
        ## unbatched: y = primal_and_gradient!(..., dy, x, i)
        _args_m, args_i = Base.IteratorsMD.split(args, lm)
        lo = _lenval_outArgs(uaction)
        args_o, args_m = Base.IteratorsMD.split(_args_m, lo)
    end
    return args_o, args_m, args_i
end