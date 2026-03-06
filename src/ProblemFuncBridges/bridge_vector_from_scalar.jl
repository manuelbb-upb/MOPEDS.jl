struct vector_from_scalar_Bridge <: AbstractBridge end
@concrete struct vector_from_scalar_Prep <: AbstractPreparation
    vaction
    saction
    sprep
end

@nospecialize
function finalize_preparation(
    executor::AbstractBridgingExecutor,
    prep::vector_from_scalar_Prep,
    implementor, action, args...
)
    return vector_from_scalar_Prep(
        prep.vaction,
        prep.saction,
        finalize_preparation(executor, prep.sprep, implementor, action, args...)
    )
end
@specialize

@nospecialize
function is_implemented(
    ::vector_from_scalar_Bridge,
    ::AbstractProblem,
    ::VECTOR_ACTION,
    args...
)
    return IsImplemented()
end

function bridging_cost(
    bridge::vector_from_scalar_Bridge,
    mop::AbstractProblem,
    vaction::VECTOR_ACTION,
    args...
)
    return _bridging_cost(bridge, mop, vaction, args...)
end

function _bridging_cost(
    ::vector_from_scalar_Bridge,
    mop, vaction, bargs...
)

    if _mutation(vaction) === FuncInPlace()
        return 1e-4 * DEFAULT_BRIDGING_COST
    end

    ## TODO make this more sophisticated/elegant
    return DEFAULT_BRIDGING_COST
end

function _vector_action_to_scalar_action(
    vaction
)
    vspec = _spec(vaction)
    sspec = @set (vspec.covalence = FuncScalar())
    
    return _action(sspec; attr = _attr(vaction))
end
@specialize


function prepare_bridge!(
    executor::AbstractBridgingExecutor,
    ::vector_from_scalar_Bridge,
    mop::AbstractProblem,
    vaction::VECTOR_ACTION,
    args...
)
    saction = _vector_action_to_scalar_action(vaction)
    args_o, args_m, args_i = _preprocess_args_vector_from_scalar(vaction, saction, mop, args...)
    
    args_m = _select_firstdim.(args_m, 1)
    sprep = prepare!(executor, mop, saction, args_m..., args_i...)
    return vector_from_scalar_Prep(vaction, saction, sprep)
end

function compute(
    p::vector_from_scalar_Prep,
    mop::AbstractProblem,
    args...
)
    @unpack vaction = p
    return _vector_from_scalar_compute(_mutation(vaction), p, mop, args...)
end

function _vector_from_scalar_compute(
    ::FuncOutOfPlace, p, mop, ξ
)
    @unpack saction, sprep = p
    attr = _attr(saction)
    nout = dim(mop, attr)
    
    res1 = compute(sprep, mop, ξ, 1)
    @assert !isnothing(res1)
    res1 = _ensure_tuple(res1)
    res = __prealloc_vec_res.(res1, nout)
    for (arr, _arr) in zip(res1, res)
        _select_firstdim(_arr, 1) .= arr
    end
    for i = 2:nout
        resi = compute(sprep, mop, ξ, i) |> _ensure_tuple
        for (_arr, arr) in zip(res, resi)
            _select_firstdim(_arr, i) .= arr
        end
    end
    #=
    if res isa Tuple{Vararg{<:Any, 1}}
        return only(res)
    end
    =#
    if length(res) == 1
        return only(res)
    end
    return res
end

function __prealloc_vec_res(x::X, nout::Integer) where {X<:Number,}
    return _undef_array(X, nout) :: AbstractVector{X}
end

function __prealloc_vec_res(arr::AbstractArray{X, N}, nout::Integer) where {X, N}
    return similar(arr, nout, size(arr)...) :: AbstractArray{X, N+1}
end

function _vector_from_scalar_compute(
    ::FuncInPlace, p, mop, args...
)
    @unpack vaction, saction, sprep = p
    attr = _attr(saction)
    nout = dim(mop, attr)

    args_o, args_m, args_i = _preprocess_args_vector_from_scalar(vaction, saction, mop, args...)
    ξ = only(args_i)

    for i=1:nout
        υ = _select_firstdim.(args_m, i)
        res = compute(sprep, mop, υ..., ξ, i)
        isnothing(res) && continue

        for (arg_out, v) in zip(args_o, res)
            _select_firstdim(arg_out, i) .= v
        end
    end

    lo = _lenval_outArgs(vaction)
    lo === Val(0) && return nothing
    ret, _ = Base.IteratorsMD.split(args_o, lo)
    #=if ret isa Tuple{Vararg{<:Any, 1}}
        return only(ret)
    end=#
    if length(ret) == 1
        return only(ret)
    end
    return ret
end

function _preprocess_args_vector_from_scalar(
    vaction, saction, mop, args...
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

    if _mutation(vaction) === FuncOutOfPlace()
        ## oop (arguments) easy: no mutable arguments 
        ## and same number of output arguments
        args_i = args
        args_o = args_m = ()
    else
        ## ip (arguments) more difficult:
        ## scalar action can have fewer mutable arguments
        lm = _lenval_mutArgs(vaction)
        _args_m, args_i = Base.IteratorsMD.split(args, lm)
        lo = _lenval_outArgs(saction)
        args_o, args_m = Base.IteratorsMD.split(_args_m, lo)
    end
    return args_o, args_m, args_i
end

function _select_firstdim(arr::AbstractArray, k)
    return selectdim(arr, 1, k)
end