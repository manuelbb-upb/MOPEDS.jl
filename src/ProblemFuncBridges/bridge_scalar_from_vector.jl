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
    sargs_m, vargs_m, sargs_i = _preprocess_args_scalar_from_vector(saction, vaction, mop, args...)
    ξ = first(sargs_i)
    vprep = prepare!(executor, mop, vaction, vargs_m..., ξ)
    return scalar_from_vector_Prep(saction, vaction, vprep)
end

function compute(
    p::scalar_from_vector_Prep,
    mop::AbstractProblem,
    args...
)
    @unpack saction, vaction, vprep = p
    sargs_m, vargs_m, sargs_i = _preprocess_args_scalar_from_vector(saction, vaction, mop, args...)
    ξ, i = sargs_i
    res = compute(vprep, mop, vargs_m..., ξ)
    
    ## sync scalar mutable args with slices of vector mutable args
    ## scalar action has fewer mutable args: `length(sargs_m) <= length(vargs_m)`
    ## we have to copy slices from trailing arrays in `vargs_m` to `sargs_m`
    lo = _lenval_outArgs(saction)
    vargs_o, vargs_m = Base.IteratorsMD.split(vargs_m, lo)
    @assert length(sargs_m) == length(vargs_m)
    for (trgt, src) = zip(sargs_m, vargs_m)
        trgt .= _select_firstdim(src, i)
    end

    if isnothing(res)
        ## vector computation has returned nothing (it was an inplace action)
        if lo === Val(0)
            ## if the scalar action also should return nothing, do so
            ## (computation results all set in the mutable arguments)
            return res
        else
            ## otherwise, take first few elements of mutable args to return
            res = vargs_o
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
        sargs_i = args
        vargs_m = sargs_m = ()
    else
        ## ip (arguments) more difficult:
        ## scalar action can have fewer mutable arguments (given in `sargs_m`)
        ## than needed for vector action (will be `vargs_m`)

        ## extract input arguments
        lm = _lenval_mutArgs(saction)
        sargs_m, sargs_i = Base.IteratorsMD.split(args, lm)
        ## allocate missing inplace arguments for vector action
        ξ, i = sargs_i
        vargs_m = _ip_alloc(vaction, mop, ξ; ET = eltype(ξ))
    end
    return sargs_m, vargs_m, sargs_i
end

#scr `_augment_firstdim` is type-unstable:
#src    if `arr` has a special structur, `similar(arr)` must not necessarily have the same type,
#src    so we can't simply assert a homogenous input tuple type for `StackView`.
#src    we *could* if instead of integers `i` and `nout` we had `Val`s.
#src 
#src function _augment_firstdim(
#src     arr::arrType, i::Integer, nout::Integer
#src ) where {X, N, arrType <: AbstractArray{X, N}}
#src     padding = () -> similar(arr)
#src     ## NOTE allocating for each output index, because otherwise we might 
#src     ## mess with vector action internals...
#src     _arr = StackView(
#src         ( padding() for _ = 1 : i - 1 )...,
#src         arr, 
#src         ( padding() for _ = (i + 1) : nout )...
#src     ; dims = Val(1)) :: AbstractArray{X, N+1}
#src 
#src     return _arr
#src end

function _diminish_firstdim(arr::AbstractVector, i)
    return arr[i]   # non-mutable!
end
function _diminish_firstdim(arr::AbstractArray, i)
    return _select_firstdim(arr, i)
end