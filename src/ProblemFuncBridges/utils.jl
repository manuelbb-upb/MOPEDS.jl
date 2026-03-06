_batchsize(x::RVec) = 0
_batchsize(xs::RMat) = size(xs, 2)

function _mutarg_indices(
    action :: ProblemFunctionAction,
    ::Nothing
)
    return _all_mutarg_indices(action)
end

@generated function _mutarg_indices(
    action_ :: ProblemFunctionAction,
    ::Val{N}
) where N
    nm = _num_mutArgs(action_)
    i = max(min(nm, N), 0)
    v = Val(i)
    return :($v)
end

function _mutarg_indices(
    action :: ProblemFunctionAction,
    (vm, vM)::Tuple{Val, Val}
)
    ## TODO safeguard wrapped values?
    return _indval_tuple(vm, vM)
end

function _all_mutarg_indices(
    action :: ProblemFunctionAction,
)
    return _indval_tuple(Val(0), _lenval_mutArgs(action))
end

@generated function _indval_tuple(::Val{m}, ::Val{M}) where {m, M}
    inds = (Val(m),)
    for i = m+1 : M
        inds = push!!(inds, Val(i))
    end
    return :($(inds))
end

function _ip_alloc(
    action :: ProblemFunctionAction,
    mop :: AbstractProblem,
    ξ :: RVecOrMat,
    i :: Integer = 0;
    ET :: DataType = float_type(mop),
    arg_index :: Union{Nothing, Val, Tuple{Val, Val}} = nothing,
)
    btchsz = _batchsize(ξ)

    mut = _mutation(action)
    ord = _order(action)
    bat = _batched(action)
    cov = _covalence(action)

    attr = _attr(action)

    indvals = _mutarg_indices(action, arg_index)
    #args_m = ()
    args_m = map(
        v -> __ip_alloc(mut, ord, bat, cov, v, ET, mop, attr, i, btchsz),
        indvals
    )
    #=
    for v in indvals
        arg = __ip_alloc(
            mut, ord, bat, cov, v,
            ET, mop, attr, i, btchsz
        )
        ##isnothing(arg) && continue
        args_m = push!!(args_m, arg)
    end
    =#
    args_m = filter(!isnothing, args_m)
    return args_m
end

function __ip_alloc(
    mut, ord, bat, cov, v,
    ET, mop, attr, i, btchsz
)
    return nothing
end

function _ip_bytesize(
    action::ProblemFunctionAction,
    mop::AbstractProblem,
    ξ::RVecOrMat, 
    i::Integer=0;
    ET :: DataType = float_type(mop), 
    arg_index :: Union{Nothing, Val, Tuple{Val, Val}} = nothing,
)
    btchsz = _batchsize(ξ)

    mut = _mutation(action)
    ord = _order(action)
    bat = _batched(action)
    cov = _covalence(action)

    attr = _attr(action)

    indvals = _mutarg_indices(action, arg_index)
    btsz = 0
    for v in indvals
        btsz += __ip_bytesize(
            mut, ord, bat, cov, v,
            ET, mop, attr, i, btchsz
        )
    end
    return btsz
end

function __ip_bytesize(
    mut, ord, bat, cov, v,
    ET, mop, attr, i, btchsz
)
    return 0
end

for prefix in (:alloc, :bytesize)
    fn = Symbol("__ip_$(prefix)")
    subfn = symb -> Symbol("$(prefix)_$(symb)")

    postprocess = if prefix === :alloc
        :_ensure_tuple
    else
        :identity
    end

    @eval begin
    ## primals!
    function $(fn)(
        ::FuncInPlace, ::FuncPrimals, ::FuncUnbatched, ::FuncVector, ::Val{1},
        ET, mop, attr, i, btchsz
    )
        return $(subfn(:primals))(mop, attr, ET)
    end

    ## primals_batch!
    function $(fn)(
        ::FuncInPlace, ::FuncPrimals, ::FuncBatched, ::FuncVector, ::Val{1},
        ET, mop, attr, i, btchsz
    )
        return $(subfn(:primals_batch))(mop, attr, btchsz, ET)
    end

    ## primal_batch!
    function $(fn)(
        ::FuncInPlace, ::FuncPrimals, ::FuncBatched, ::FuncScalar, ::Val{1},
        ET, mop, attr, i, btchsz
    )
        return $(subfn(:primal_batch))(mop, attr, i, btchsz, ET)
    end

    ## jacobian!
    function $(fn)(
        ::FuncInPlace, ::FuncFirstOrder, ::FuncUnbatched, ::FuncVector, ::Val{1},
        ET, mop, attr, i, btchsz
    )
        return $(subfn(:jacobian))(mop, attr, ET)
    end

    ## jacobian_batch!
    function $(fn)(
        ::FuncInPlace, ::FuncFirstOrder, ::FuncBatched, ::FuncVector, ::Val{1},
        ET, mop, attr, i, btchsz
    )
        return $(subfn(:jacobian_batch))(mop, attr, btchsz, ET)
    end

    ## gradient!
    function $(fn)(
        ::FuncInPlace, ::FuncFirstOrder, ::FuncUnbatched, ::FuncScalar, ::Val{1},
        ET, mop, attr, i, btchsz
    )
        return $(subfn(:gradient))(mop, attr, i, ET)
    end

    ## gradient_batch!
    function $(fn)(
        ::FuncInPlace, ::FuncFirstOrder, ::FuncBatched, ::FuncScalar, ::Val{1},
        ET, mop, attr, i, btchsz
    )
        return $(subfn(:gradient_batch))(mop, attr, i, btchsz, ET)
    end

    ## primal_and_gradient!
    function $(fn)(
        mutation::FuncInPlace, ::FuncPrimalsFirstOrder, batched::FuncUnbatched, covalence::FuncScalar, ::Val{1},
        ET, mop, attr, i, btchsz
    )
        return $(fn)(
            mutation, FuncFirstOrder(), batched, covalence, Val(1),
            ET, mop, attr, i, btchsz
        )
    end

    ## primal_and_gradient_batch!
    ## primals_and_jacobian!
    ## primals_and_jacobian_batch!
    function $(fn)(
        mutation::FuncInPlace, ::FuncPrimalsFirstOrder, batched, covalence, ::Val{1},
        ET, mop, attr, i, btchsz
    )
        return $(fn)(
            mutation, FuncPrimals(), batched, covalence, Val(1),
            ET, mop, attr, i, btchsz
        )
    end
    function $(fn)(
        mutation::FuncInPlace, ::FuncPrimalsFirstOrder, batched, covalence, ::Val{2},
        ET, mop, attr, i, btchsz
    )
        return $(fn)(
            mutation, FuncFirstOrder(), batched, covalence, Val(1),
            ET, mop, attr, i, btchsz
        )
    end

    end#eval
end
