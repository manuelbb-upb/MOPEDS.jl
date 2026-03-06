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
    args...
)
    ip_action = _oop_action_to_ip_action(oop_action)

    args_m, args_i = _preprocess_args_outofplace_from_inplace(oop_action, ip_action, mop, args...)
    
    ip_prep = prepare!(executor, mop, ip_action, args_m..., args_i...)
    ## NOTE we do not reuse `args_m` in `compute`:
    ## for batched operations, the mutable arrays could change size in-between calls;

    return outofplace_from_inplace_Prep(oop_action, ip_action, ip_prep)
end

function compute(
    p::outofplace_from_inplace_Prep,
    mop::AbstractProblem,
    args...
)
    @unpack oop_action, ip_action, ip_prep = p
    args_m, args_i = _preprocess_args_outofplace_from_inplace(oop_action, ip_action, mop, args...)

#src     ni = _num_inArgs(oop_action)
#src     @assert length(args_i) == ni "Argument length ($(length(args))) mismatch. Besides `mop`, there should $(ni) other input arguments."
#src     @assert _num_mutArgs(oop_action) == 0 "Exepected zero mutable args for out of place action."

    res = compute(ip_prep, mop, args_m..., args_i...)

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

function _preprocess_args_outofplace_from_inplace(
    oop_action, ip_action, mop, args...
)
    args_i = args
    ξ = first(args_i)
    args_m = _ip_alloc(ip_action, mop, args_i...; ET = eltype(ξ))
    return args_m, args_i
end