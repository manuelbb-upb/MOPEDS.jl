struct unbatched_from_batched_Bridge <: AbstractBridge end
@concrete struct unbatched_from_batched_Prep <: AbstractPreparation
    uaction
    baction
    b_prep
end

@nospecialize
function finalize_preparation(
    executor::AbstractBridgingExecutor,
    prep::unbatched_from_batched_Prep,
    implementor, action, args...
)
    return unbatched_from_batched_Prep(
        prep.uaction,
        prep.baction,
        finalize_preparation(executor, prep.b_prep, implementor, action, args...)
    )
end
@specialize

@nospecialize
function is_implemented(
    ::unbatched_from_batched_Bridge,
    ::AbstractProblem,
    ::UNBATCHED_ACTION,
    args...
)
    return IsImplemented()
end

function bridging_cost(
    bridge::unbatched_from_batched_Bridge,
    mop::AbstractProblem,
    uaction::UNBATCHED_ACTION,
    args...
)
    return _bridging_cost(bridge, mop, uaction, args...)
end

function _bridging_cost(
    ::unbatched_from_batched_Bridge,
    mop, uaction, bargs...
)
    return 1e-4 * DEFAULT_BRIDGING_COST
    ## TODO consider allocations for inplace actions
end

function _unbatched_action_to_batched_action(
    uaction
)
    uspec = _spec(uaction)
    bspec = @set (uspec.batched = FuncBatched())
    return _action(bspec; attr = _attr(uaction))
end
@specialize

function prepare_bridge!(
    executor::AbstractBridgingExecutor,
    ::unbatched_from_batched_Bridge,
    mop::AbstractProblem,
    uaction::UNBATCHED_ACTION,
    args...
)
    baction = _unbatched_action_to_batched_action(uaction)
    args_m, args_i = _preprocess_args_unbatched_from_batched(uaction, baction, mop, args...) 
    b_prep = prepare!(executor, mop, baction, args_m..., args_i...)
    return unbatched_from_batched_Prep(uaction, baction, b_prep)
end

function compute(
    p::unbatched_from_batched_Prep,
    mop::AbstractProblem,
    args...
)
    @unpack uaction, baction, b_prep = p
    args_m, args_i = _preprocess_args_unbatched_from_batched(uaction, baction, mop, args...)
    res = compute(b_prep, mop, args_m..., args_i...)
    #src _diminish_dim.(args_m)     # not necessary, I think, because we modified views
    if isnothing(res)
        lo = _lenval_outArgs(uaction)
        if lo === Val(0)
            return res
        else
            res, _ = Base.IteratorsMD.split(args_m, lo)
        end
    end
    if isa(res, AbstractArray)
        return _diminish_dim(res)
    end
    if isa(res, Tuple{Vararg{<:Any, 1}})
        return _diminish_dim(only(res))
    end
    return _diminish_dim.(res)
end

function _preprocess_args_unbatched_from_batched(
    uaction, baction, mop, args...
)
    if _mutation(uaction) === FuncOutOfPlace()
        args_m = ()
        args_i = __preprocess_input_args_unbatched_from_batched(args...)
    else
        lm = _lenval_mutArgs(uaction)
        @assert lm === _lenval_mutArgs(baction) || _lenval_outArgs(uaction) !== Val(0)
        ## normally, number (not dimensions!) of mutable args matches
        ## but we also support these pairs:
        ##
        ## unbatched:   y = primal!(..., x, i)
        ## batched:     primal_batch!(..., ys, xs, i)
        ##
        ## unbatched:   y = primal_and_gradient!(..., dy, x, i)
        ## batched:     primal_and_gradient_batch!(..., ys, dys, xs, i)
        _args_m, args_i = Base.IteratorsMD.split(args, lm)
        args_i = __preprocess_input_args_unbatched_from_batched(args_i...)

        lo = _lenval_outArgs(uaction)
        ξ, i... = args_i
        args_m = _ip_alloc(baction, mop, ξ, i...; ET = eltype(ξ), arg_index = (Val(0), lo))
        for arr in _args_m
            args_m = push!!(args_m, _augment_dim(arr))
        end
    end
    return args_m, args_i
end

function __preprocess_input_args_unbatched_from_batched(ξ, i...)
    return (_augment_dim(ξ), i...)
end

function _augment_dim(arr::AbstractArray)
    return reshape(arr, size(arr)..., 1)
end

function _diminish_dim(arr::AbstractVector)
    return only(arr)
end

function _diminish_dim(arr::AbstractArray)
    sz = size(arr)
    @assert last(sz) == 1
    return reshape(arr, sz[1:end-1]...)
end