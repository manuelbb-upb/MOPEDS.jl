import BangBang: push!!
struct outofplace_from_inplace_Bridge <: AbstractBridge end
@concrete struct outofplace_from_inplace_Prep <: AbstractPreparation
    oop_action
    ip_action
    ip_prep
end

@nospecialize
function finalize_preparation(
    executor::AbstractBridgingExecutor,
    prep::outofplace_from_inplace_Prep,
    implementor, action, args...
)
    return outofplace_from_inplace_Prep(
        prep.oop_action,
        prep.ip_action,
        finalize_preparation(executor, prep.ip_prep, implementor, action, args...)
    )
end
@specialize

@nospecialize
function is_implemented(
    ::outofplace_from_inplace_Bridge,
    ::AbstractProblem,
    ::OUTOFPLACE_ACTION,
    args...
)
    return IsImplemented()
end

function bridging_cost(
    bridge::outofplace_from_inplace_Bridge,
    mop::AbstractProblem,
    oop_action::OUTOFPLACE_ACTION,
    args...
)
    return _bridging_cost(bridge, mop, oop_action, args...)
end

function _bridging_cost(
    bridge::outofplace_from_inplace_Bridge,
    mop, oop_action, ξ, i...
)
    ip_action = _oop_action_to_ip_action(oop_action)
    ET = eltype(ξ)
    btsz = _ip_bytesize(ip_action, mop, ξ, i...; ET)
    return DEFAULT_BRIDGING_COST + btsz
end

function _oop_action_to_ip_action(
    oop_action
)
    oop_spec = _spec(oop_action)
    ip_spec = @set (oop_spec.mutation = FuncInPlace())
    return _action(ip_spec; attr = _attr(oop_action))
end
@specialize

function prepare_bridge!(
    executor::AbstractBridgingExecutor,
    ::outofplace_from_inplace_Bridge,
    mop::AbstractProblem,
    oop_action::OUTOFPLACE_ACTION,
    x, i...
)
    ip_action = _oop_action_to_ip_action(oop_action)
    args_m = _ip_alloc(ip_action, mop, x, i...; ET = eltype(x))
    ip_prep = prepare!(executor, mop, ip_action, args_m..., x, i...)
    ## NOTE we do not reuse `args_m` in `compute`:
    ## for batched operations, the mutable arrays could change size in-between calls;

    return outofplace_from_inplace_Prep(oop_action, ip_action, ip_prep)
end

function compute(
    p::outofplace_from_inplace_Prep,
    mop::AbstractProblem,
    x, i...
)
    @unpack oop_action, ip_action, ip_prep = p
    args = (x, i...)
    ni = _num_inArgs(oop_action)
    @assert length(args) == ni "Argument length ($(length(args))) mismatch. Besides `mop`, there should $(ni) other input arguments."
    @assert _num_mutArgs(oop_action) == 0 "Exepected zero mutable args for out of place action."

    args_m = _ip_alloc(ip_action, mop, x, i...; ET = eltype(x))
    res = compute(ip_prep, mop, args_m..., x, i...)

    if isnothing(res)
        if lenval(args_m) === Val(1)
            return only(args_m)
        end
        return args_m
    end
    
    if !isa(res, Tuple)
        res = (res,)
    end
    res = append!!(res, args_m)
    if res isa Tuple{Vararg{<:Any, 1}}
        return only(res)
    end
    return res
end

function _ip_alloc(
    action_::PFACTION_OR_TYPE,
    mop::AbstractProblem,
    x::RVecOrMat, 
    i::Integer...;
    ET::DataType = float_type(mop)
)

    mut = _mutation(action_)
    ord = _order(action_)
    bat = _batched(action_)
    cov = _covalence(action_)

    attr = _attr(action_)

    num = if x isa RVec
        0     # value does not matter, only for dispatch
    else
        size(x, 2)
    end
    i = if isempty(i)
        0   # value does not matter, only for dispatch
    else
        only(i)
    end

    return __ip_alloc(
        mut, ord, bat, cov,
        ET, mop, attr, x, i, num
    )
end

function __ip_alloc(
    mut, ord, bat, cov,
    ET, mop, attr, x, i, num
)
    spec = ProblemFunctionSpec(mut, ord, bat, cov)
    pfunc = _func(spec)
    error("Preallocation not defined for $(pfunc).")
end

function __ip_alloc(
    ::FuncOutOfPlace, ord, bat, cov,
    ET, mop, attr, x, i, num
)   
    return ()
end

## primal!
function __ip_alloc(
    ::FuncInPlace, ::FuncPrimals, ::FuncUnbatched, ::FuncScalar,
    ET, mop, attr, x, i, num
)   
    return ()
end

function _ip_bytesize(
    action_::PFACTION_OR_TYPE,
    mop::AbstractProblem,
    x::RVecOrMat, 
    i::Integer...;
    ET::DataType = float_type(mop)
)

    mut = _mutation(action_)
    ord = _order(action_)
    bat = _batched(action_)
    cov = _covalence(action_)

    attr = _attr(action_)

    num = if x isa RVec
        0     # value does not matter, only for dispatch
    else
        size(x, 2)
    end
    i = if isempty(i)
        0   # value does not matter, only for dispatch
    else
        only(i)
    end

    return __ip_bytesize(
        mut, ord, bat, cov,
        ET, mop, attr, x, i, num
    )
end

function __ip_bytesize(
    mut, ord, bat, cov,
    ET, mop, attr, x, i, num
)
    spec = ProblemFunctionSpec(mut, ord, bat, cov)
    pfunc = _func(spec)
    error("Preallocation not defined for $(pfunc).")
end

function __ip_bytesize(
    ::FuncOutOfPlace, ord, bat, cov,
    ET, mop, attr, x, i, num
)   
    return 0
end

## primal!
function __ip_bytesize(
    ::FuncInPlace, ::FuncPrimals, ::FuncUnbatched, ::FuncScalar,
    ET, mop, attr, x, i, num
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
        ::FuncInPlace, ::FuncPrimals, ::FuncUnbatched, ::FuncVector,
        ET, mop, attr, x, i, num
    )
        return $(postprocess)(
            $(subfn(:primals))(mop, attr, ET),
        )
    end

    ## primals_batch!
    function $(fn)(
        ::FuncInPlace, ::FuncPrimals, ::FuncBatched, ::FuncVector,
        ET, mop, attr, x, i, num
    )
        return $(postprocess)(
            $(subfn(:primals_batch))(mop, attr, num, ET),
        )
    end

    ## primal_batch!
    function $(fn)(
        ::FuncInPlace, ::FuncPrimals, ::FuncBatched, ::FuncScalar,
        ET, mop, attr, x, i, num
    )
        return $(postprocess)(
            $(subfn(:primal_batch))(mop, attr, i, num, ET),
        )
    end

    ## jacobian!
    function $(fn)(
        ::FuncInPlace, ::FuncFirstOrder, ::FuncUnbatched, ::FuncVector,
        ET, mop, attr, x, i, num
    )
        return $(postprocess)(
            $(subfn(:jacobian))(mop, attr, ET),
        )
    end

    ## jacobian_batch!
    function $(fn)(
        ::FuncInPlace, ::FuncFirstOrder, ::FuncBatched, ::FuncVector,
        ET, mop, attr, x, i, num
    )
        return $(postprocess)(
            $(subfn(:jacobian_batch))(mop, attr, num, ET),
        )
    end

    ## gradient!
    function $(fn)(
        ::FuncInPlace, ::FuncFirstOrder, ::FuncUnbatched, ::FuncScalar,
        ET, mop, attr, x, i, num
    )
        return $(postprocess)(
            $(subfn(:gradient))(mop, attr, i, ET),
        )
    end

    ## gradient_batch!
    function $(fn)(
        ::FuncInPlace, ::FuncFirstOrder, ::FuncBatched, ::FuncScalar,
        ET, mop, attr, x, i, num
    )
        return $(postprocess)(
            $(subfn(:gradient_batch))(mop, attr, i, num, ET),
        )
    end

    ## primal_and_gradient!
    ## primal_and_gradient_batch!
    ## primals_and_jacobian!
    ## primals_and_jacobian_batch!
    function $(fn)(
        mutation::FuncInPlace, ::FuncPrimalsFirstOrder, batched, covalence,
        ET, mop, attr, x, i, num
    )
        return _combine(
            $(fn)(mutation, FuncPrimals(), batched, covalence, 
                ET, mop, attr, x, i, num),
            $(fn)(mutation, FuncFirstOrder(), batched, covalence, 
                ET, mop, attr, x, i, num),
        )
    end

#src     function $(fn)(
#src         mutation::FuncInPlace, ::FuncPrimalsFirstOrder, batched::FuncUnbatched, covalence::FuncScalar,
#src         ET, mop, attr, x, i, num
#src     )
#src         return $(fn)(
#src             mutation, FuncFirstOrder(), batched, covalence, 
#src             ET, mop, attr, x, i, num
#src         )
#src     end
    end#eval
end

_combine(a, b) = append!!(a, b)
_combine(a::Number, b::Number) = a + b

_ensure_tuple(t::Tuple) = t
_ensure_tuple(x) = (x,)