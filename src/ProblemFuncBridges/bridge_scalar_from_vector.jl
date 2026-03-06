struct scalar_from_vector_Bridge <: AbstractBridge end
@concrete struct scalar_from_vector_Prep <: AbstractPreparation
    saction
    vaction
    vprep
end

@nospecialize
function finalize_preparation(
    executor::AbstractBridgingExecutor,
    prep::scalar_from_vector_Prep,
    implementor, action, args...
)
    return scalar_from_vector_Prep(
        prep.saction,
        prep.vaction,
        finalize_preparation(executor, prep.vprep, implementor, action, args...)
    )
end
@specialize

@nospecialize
function is_implemented(
    ::scalar_from_vector_Bridge,
    ::AbstractProblem,
    ::SCALAR_ACTION,
    args...
)
    return IsImplemented()
end

function bridging_cost(
    bridge::scalar_from_vector_Bridge,
    mop::AbstractProblem,
    saction::SCALAR_ACTION,
    args...
)
    return _bridging_cost(bridge, mop, saction, args...)
end

function _bridging_cost(
    ::scalar_from_vector_Bridge,
    mop, saction, bargs...
)
    return DEFAULT_BRIDGING_COST
    ## TODO consider allocations
end

function _scalar_action_to_vector_action(
    saction
)
    vspec = _spec(saction)
    sspec = @set (vspec.covalence = FuncVector())
    
    return _action(sspec; attr = _attr(saction))
end
@specialize


function prepare_bridge!(
    executor::AbstractBridgingExecutor,
    ::scalar_from_vector_Bridge,
    mop::AbstractProblem,
    saction::SCALAR_ACTION,
    args...
)
    vaction = _scalar_action_to_vector_action(saction)
    args_m, args_i = _preprocess_args_scalar_from_vector(saction, vaction, mop, args...)
    
    vprep = prepare!(executor, mop, vaction, args_m..., args_i...)
    return scalar_from_vector_Prep(saction, vaction, vprep)
end

function compute(
    p::scalar_from_vector_Prep,
    mop::AbstractProblem,
    args...
)
    @unpack saction, vaction, vprep = p
    args_m, args_i = _preprocess_args_scalar_from_vector(saction, vaction, mop, args...)
    ξ, i = args_i
    res = compute(vprep, mop, args_m..., ξ)
    if isnothing(res)
        ## vector computation has returned nothing (it was an inplace action)
        lo = _lenval_outArgs(saction)
        if lo === Val(0)
            ## if the scalar action also should return nothing, do so
            ## (computation results all set in the mutable arguments)
            return res
        else
            ## otherwise, take first few elements of mutable args to return
            res, _ = Base.IteratorsMD.split(args_m, lo)
        end
    end
    ## if our result is an array, return correct subarray
    if isa(res, AbstractArray)
        return _diminish_firstdim(res, i)
    end
    if length(res) == 1
        return _diminish_firstdim(only(res), i)
    end
    return _diminish_firstdim.(res, i)
end

function _preprocess_args_scalar_from_vector(
    saction, vaction, mop, args...
)
    ## Examples:

    ## y = primals(..., x)
    ## yi = primal(..., x, i)
    ## y[i] = yi    ∀ i

    ## primals!(..., y, x)
    ## yi = primal!(..., x, i)
    ## y[i] = yi    ∀ i
    
    ## y, Dy = primals_and_jacobian(..., x)
    ## yi, dyi = primal_and_gradient(..., x, i)
    ## y[i] = yi        ∀ i
    ## Dy[i, :] .= dyi  ∀ i

    ## primals_and_jacobian!(..., y, Dy, x)
    ## yi = primal_and_gradient!(..., dyi, x, i)
    ## y[i] = yi        ∀ i
    ## Dy[i, :] .= dyi  ∀ i

    ## ys = primals_batch(..., xs)
    ## yis = primals_batch(..., xs, i)
    ## ys[i, :] .= yis  ∀ i

    ## primals_batch!(..., ys, xs)
    ## primal_batch!(..., yis, xs, i)
    ## ys[i, :] .= yis  ∀ i

    ## primals_and_jacobian_batch!(..., ys, Dys, xs)
    ## primal_and_gradient_batch!(..., yis, dyis, xs, i)
    ## ys[i, :] .= yis          ∀ i
    ## Dys[i, :, :] .= dyis     ∀ i
    ##      Dys[i, :, :] is dim_in × btchsz
    ##      dyis is dim_in × btchsz

    if _mutation(saction) === FuncOutOfPlace()
        ## oop (arguments) easy: no mutable arguments 
        ## and same number of output arguments
        args_i = args
        args_m = ()
    else
        ## ip (arguments) more difficult:
        ## scalar action can have fewer mutable arguments (given in `_args_m`)
        ## than needed for vector action (will be `args_m`)
        lm = _lenval_mutArgs(saction)
        _args_m, args_i = Base.IteratorsMD.split(args, lm)
        ## allocate missing inplace arguments for vector action
        lo = _lenval_outArgs(saction)
        nout = dim(mop, _attr(vaction))
        ξ, i = args_i
        args_m = _ip_alloc(vaction, mop, ξ; ET = eltype(ξ), arg_index = (Val(0), lo))
        #args_m = append!!(args_m, _augment_firstdim.(_args_m, i, nout))
        args_m = (args_m..., (_augment_firstdim.(_args_m, i, nout))...)
    end
    return args_m, args_i
end

function _augment_firstdim(
    arr::arrType, i::Integer, nout::Integer
) where {X, N, arrType <: AbstractArray}
    padding = () -> similar(arr)
    ## NOTE allocating for each output index, because otherwise we might 
    ## mess with vector action internals...
    _arr = StackView(
        ( padding() for _ = 1 : i - 1 )...,
        arr, 
        ( padding() for _ = (i + 1) : nout )...
    ; dims = Val(1)) :: AbstractArray{X, N+1}

    return _arr
end

function _diminish_firstdim(arr::AbstractVector, i)
    return arr[i]   # non-mutable!
end
function _diminish_firstdim(arr::AbstractArray, i)
    return _select_firstdim(arr, i)
end