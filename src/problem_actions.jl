import BangBang: deleteat!!, append!!

abstract type AbstractProblemFunctionTrait end

_trait_str(traitT::Type{<:AbstractProblemFunctionTrait}) = repr(traitT)
_trait_str(trait::AbstractProblemFunctionTrait) = _trait_str(typeof(trait))

abstract type AbstractMutationTrait <: AbstractProblemFunctionTrait end
struct FuncInPlace <: AbstractMutationTrait end
struct FuncOutOfPlace <: AbstractMutationTrait end

_trait_str(::Type{FuncInPlace}) = "ip"
_trait_str(::Type{FuncOutOfPlace}) = "oop"

abstract type AbstractFunctionOrderTrait <: AbstractProblemFunctionTrait end
struct FuncPrimals <: AbstractFunctionOrderTrait end
struct FuncFirstOrder <: AbstractFunctionOrderTrait end
struct FuncPrimalsFirstOrder <: AbstractFunctionOrderTrait end
#struct FuncHessians <: AbstractFunctionOrderTrait end
struct FuncPushforward <: AbstractFunctionOrderTrait end

_trait_str(::Type{FuncPrimals}) = "dₓ⁰"
_trait_str(::Type{FuncFirstOrder}) = "dₓ¹"
_trait_str(::Type{FuncPrimalsFirstOrder}) = "(dₓ⁰,dₓ¹)"
_trait_str(::Type{FuncPushforward}) = "jvp"

abstract type AbstractBatchedTrait <: AbstractProblemFunctionTrait end
struct FuncBatched <: AbstractBatchedTrait end
struct FuncUnbatched <: AbstractBatchedTrait end

_trait_str(::Type{FuncBatched}) = "xs"
_trait_str(::Type{FuncUnbatched}) = "x"

abstract type AbstractCovalenceTrait <: AbstractProblemFunctionTrait end
struct FuncVector <: AbstractCovalenceTrait end
struct FuncScalar <: AbstractCovalenceTrait end

_trait_str(::Type{FuncVector}) = "f[:]"
_trait_str(::Type{FuncScalar}) = "f[i]"

Base.@kwdef @concrete struct ProblemFunctionSpec
    mutation <: AbstractMutationTrait
    order <: AbstractFunctionOrderTrait
    batched <: AbstractBatchedTrait
    covalence <: AbstractCovalenceTrait
end

function _spec_str(::Type{<:ProblemFunctionSpec{mT, oT, bT, cT}}) where {mT, oT, bT, cT}
    _trait_str(mT) * ": " * _trait_str(bT) * " -> " * _trait_str(oT) * " " * _trait_str(cT)
end

_mutation(spec::ProblemFunctionSpec)=spec.mutation
_order(spec::ProblemFunctionSpec)=spec.order
_batched(spec::ProblemFunctionSpec)=spec.batched
_covalence(spec::ProblemFunctionSpec)=spec.covalence

function _spec_from_type(
    ::Type{<:ProblemFunctionSpec{m, o, b, c}}
) where {m, o, b, c}
    return ProblemFunctionSpec(m(), o(), b(), c())
end

_is_valid_spec(::ProblemFunctionSpec) = Val{false}()
for (func, spec_traits) in (
    ## zeroth-order, oop
    (:primals, (FuncOutOfPlace(), FuncPrimals(), FuncUnbatched(), FuncVector())),
    (:primal, (FuncOutOfPlace(), FuncPrimals(), FuncUnbatched(), FuncScalar())),
    (:primals_batch, (FuncOutOfPlace(), FuncPrimals(), FuncBatched(), FuncVector())),
    (:primal_batch, (FuncOutOfPlace(), FuncPrimals(), FuncBatched(), FuncScalar())),
    ## zeroth-order, ip
    (:primals!, (FuncInPlace(), FuncPrimals(), FuncUnbatched(), FuncVector())),
    #src (:primal, (FuncInPlace(), FuncPrimals(), FuncUnbatched(), FuncScalar())),
    (:primals_batch!, (FuncInPlace(), FuncPrimals(), FuncBatched(), FuncVector())),
    (:primal_batch!, (FuncInPlace(), FuncPrimals(), FuncBatched(), FuncScalar())),
    ## first-order, oop
    (:jacobian, (FuncOutOfPlace(), FuncFirstOrder(), FuncUnbatched(), FuncVector())),
    (:gradient, (FuncOutOfPlace(), FuncFirstOrder(), FuncUnbatched(), FuncScalar())),
    (:jacobian_batch, (FuncOutOfPlace(), FuncFirstOrder(), FuncBatched(), FuncVector())),
    (:gradient_batch, (FuncOutOfPlace(), FuncFirstOrder(), FuncBatched(), FuncScalar())),
    ## first-order, ip
    (:jacobian!, (FuncInPlace(), FuncFirstOrder(), FuncUnbatched(), FuncVector())),
    (:gradient!, (FuncInPlace(), FuncFirstOrder(), FuncUnbatched(), FuncScalar())),
    (:jacobian_batch!, (FuncInPlace(), FuncFirstOrder(), FuncBatched(), FuncVector())),
    (:gradient_batch!, (FuncInPlace(), FuncFirstOrder(), FuncBatched(), FuncScalar())),
    ## zeroth- and first-order, oop
    (:primals_and_jacobian, (FuncOutOfPlace(), FuncPrimalsFirstOrder(), FuncUnbatched(), FuncVector())),
    (:primal_and_gradient, (FuncOutOfPlace(), FuncPrimalsFirstOrder(), FuncUnbatched(), FuncScalar())),
    (:primals_and_jacobian_batch, (FuncOutOfPlace(), FuncPrimalsFirstOrder(), FuncBatched(), FuncVector())),
    (:primal_and_gradient_batch, (FuncOutOfPlace(), FuncPrimalsFirstOrder(), FuncBatched(), FuncScalar())),
    ## zeroth- and first-order, ip
    (:primals_and_jacobian!, (FuncInPlace(), FuncPrimalsFirstOrder(), FuncUnbatched(), FuncVector())),
    (:primal_and_gradient!, (FuncInPlace(), FuncPrimalsFirstOrder(), FuncUnbatched(), FuncScalar())),
    (:primals_and_jacobian_batch!, (FuncInPlace(), FuncPrimalsFirstOrder(), FuncBatched(), FuncVector())),
    (:primal_and_gradient_batch!, (FuncInPlace(), FuncPrimalsFirstOrder(), FuncBatched(), FuncScalar())),
)
    spec = ProblemFunctionSpec(spec_traits...)
    @eval _func_to_spec(::typeof($(func))) = $(spec)
    @eval _spec_to_func(::typeof($(spec))) = $(func)
    @eval _is_valid_spec(::typeof($(spec))) = Val{true}()
end

_num_inArgs(spec::ProblemFunctionSpec) = length(_input_args_type_tuple(spec))
_num_outArgs(spec::ProblemFunctionSpec) = length(_output_args_type_tuple(spec))
_num_mutArgs(spec::ProblemFunctionSpec) = length(_mutable_args_type_tuple(spec))

_lenval_inArgs(spec::ProblemFunctionSpec) = lenval(_input_args_type_tuple(spec))
_lenval_outArgs(spec::ProblemFunctionSpec) = lenval(_output_args_type_tuple(spec))
_lenval_mutArgs(spec::ProblemFunctionSpec) = lenval(_mutable_args_type_tuple(spec))

lenval(::Tuple{Vararg{T, N} where T}) where {N} = Val{N}()

_input_args_Type(spec::ProblemFunctionSpec) = Tuple{_input_args_type_tuple(spec)...}
_input_args_type_tuple(spec::ProblemFunctionSpec) = _input_args_type_tuple(
    _mutation(spec), _order(spec), _batched(spec), _covalence(spec)
)
_input_args_type_tuple(mutation, order, ::FuncUnbatched, ::FuncVector) = (RVec,)
_input_args_type_tuple(mutation, order, ::FuncBatched, ::FuncVector) = (RMat,)
_input_args_type_tuple(mutation, order, ::FuncUnbatched, ::FuncScalar) = (RVec, Integer)
_input_args_type_tuple(mutation, order, ::FuncBatched, ::FuncScalar) = (RMat, Integer)

_output_args_Type(spec::ProblemFunctionSpec) = Tuple{_output_args_type_tuple(spec)...}
_output_args_type_tuple(spec::ProblemFunctionSpec) = _output_args_type_tuple(
    _mutation(spec), _order(spec), _batched(spec), _covalence(spec)
)
_output_args_type_tuple(::FuncInPlace, order, batched, covalence) = ()
function _output_args_type_tuple(
    ::FuncOutOfPlace, order, batched, covalence
)   
    return __values_type_tuple(order, batched, covalence)
end
function _output_args_type_tuple(
    ::FuncInPlace, order::FuncPrimalsFirstOrder, batched::FuncUnbatched, covalence::FuncScalar
)
    return (first(__values_type_tuple(order, batched, covalence)),)
end

_mutable_args_Type(spec::ProblemFunctionSpec) = Tuple{_mutable_args_type_tuple(spec)...}
_mutable_args_type_tuple(spec::ProblemFunctionSpec) = _mutable_args_type_tuple(
    _mutation(spec), _order(spec), _batched(spec), _covalence(spec)
)
_mutable_args_type_tuple(::FuncOutOfPlace, order, batched, covalence) = ()
function _mutable_args_type_tuple(::FuncInPlace, order, batched, covalence)
    return __values_type_tuple(order, batched, covalence)
end
function _mutable_args_type_tuple(
    ::FuncInPlace, order::FuncPrimalsFirstOrder, batched::FuncUnbatched, covalence::FuncScalar)
    return deleteat!!(__values_type_tuple(order, batched, covalence), 1)
end

__values_type_tuple(::FuncPrimals, ::FuncUnbatched, ::FuncVector) = (RVec,)
__values_type_tuple(::FuncPrimals, ::FuncUnbatched, ::FuncScalar) = (Real,)
__values_type_tuple(::FuncPrimals, ::FuncBatched, ::FuncVector) = (RMat,)
__values_type_tuple(::FuncPrimals, ::FuncBatched, ::FuncScalar) = (RVec,)

__values_type_tuple(::FuncFirstOrder, ::FuncUnbatched, ::FuncVector) = (RMat,)   # jacobian
__values_type_tuple(::FuncFirstOrder, ::FuncUnbatched, ::FuncScalar) = (RVec,)   # gradient
__values_type_tuple(::FuncFirstOrder, ::FuncBatched, ::FuncVector) = (RTensor,)  # jacobian batch
__values_type_tuple(::FuncFirstOrder, ::FuncBatched, ::FuncScalar) = (RMat,)     # gradient batch

__values_type_tuple(::FuncPrimalsFirstOrder, batched, covalence) = append!!(
    __values_type_tuple(FuncPrimals(), batched, covalence),
    __values_type_tuple(FuncFirstOrder(), batched, covalence), 
)

abstract type AbstractProblemAction end

abstract type AbstractProblemFuncAction{
    attr_Type <: AbstractFunctionQualifier, 
    spec_Type <: ProblemFunctionSpec,
    outArgs_Type <: Tuple,
    mutArgs_Type <: Tuple,
    inArgs_Type <: Tuple,
} <: AbstractProblemAction end

function Base.show(
    io::IO, action::AbstractProblemFuncAction{aT, sT, oT, mT, iT}
) where {aT, sT, oT, mT, iT}
    println(io, "$(Base.typename(typeof(action)).wrapper)")
    println(io, "  attr_Type = $(aT)")
    println(io, "  spec      = $(_spec_str(sT))")
    println(io, "  output    = $(oT)")
    println(io, "  mutable   = $(mT)")
    println(io, "  input     = $(iT)")
end

@nospecialize
function _attr(
    ::AbstractProblemFuncAction{aT, sT, oT, mT, iT}
) where {aT, sT, oT, mT, iT}
    return _attr_from_type(aT)
end

function _spec(
    ::AbstractProblemFuncAction{aT, sT, oT, mT, iT}
) where {aT, sT, oT, mT, iT}
    return _spec_from_type(sT)
end

function _call_args_Type(
    ::AbstractProblemFuncAction{aT, sT, oT, mT, iT}
) where {aT, sT, oT, mT, iT}
    return Tuple{aT, mT.parameters..., iT.parameters...}
end

function _eval_args_Type(
    ::AbstractProblemFuncAction{aT, sT, oT, mT, iT}
) where {aT, sT, oT, mT, iT}
    return Tuple{mT.parameters..., iT.parameters...}
end

function _output_args_Type(
    ::AbstractProblemFuncAction{aT, sT, oT, mT, iT}
) where {aT, sT, oT, mT, iT}
    return oT 
end
function _mutable_args_Type(
    ::AbstractProblemFuncAction{aT, sT, oT, mT, iT}
) where {aT, sT, oT, mT, iT}
    return mT
end
function _input_args_Type(
    ::AbstractProblemFuncAction{aT, sT, oT, mT, iT}
) where {aT, sT, oT, mT, iT}
    return iT
end

_func(action::AbstractProblemFuncAction) = _spec_to_func(_spec(action))

_num_inArgs(action::AbstractProblemFuncAction) = _num_inArgs(_spec(action))
_num_outArgs(action::AbstractProblemFuncAction) = _num_outArgs(_spec(action))
_num_mutArgs(action::AbstractProblemFuncAction) = _num_mutArgs(_spec(action))

_lenval_inArgs(action::AbstractProblemFuncAction) = _lenval_inArgs(_spec(action))
_lenval_outArgs(action::AbstractProblemFuncAction) = _lenval_outArgs(_spec(action))
_lenval_mutArgs(action::AbstractProblemFuncAction) = _lenval_mutArgs(_spec(action))

@specialize

struct ProblemFuncActionTypes{
    attr_Type, 
    spec_Type,
    outArgs_Type,
    mutArgs_Type,
    inArgs_Type,
} <: AbstractProblemFuncAction{
    attr_Type, spec_Type, outArgs_Type, mutArgs_Type, inArgs_Type
}
    attr::attr_Type
    spec::spec_Type
    _outArgs_Type::Type{outArgs_Type}
    _mutArgs_Type::Type{mutArgs_Type}
    _inArgs_Type::Type{inArgs_Type}
end
_attr(action::AbstractProblemFuncAction) = action.attr
_spec(action::AbstractProblemFuncAction) = action.spec

function ProblemFuncActionTypes(
    func::Function, attr::AbstractFunctionQualifier; kwargs...
)
    return ProblemFuncActionTypes(
        attr, _func_to_spec(func); kwargs...
    )
end

function ProblemFuncActionTypes(
    attr::AbstractFunctionQualifier,
    spec::ProblemFunctionSpec;
    outArgs_Type = nothing,
    mutArgs_Type = nothing,
    inArgs_Type = nothing
)
    if _is_valid_spec(spec) !== Val(true)
        error("`spec = $(spec)` is not valid.")
    end
    _outArgs_Type = _action_outArgs_Type(spec, outArgs_Type)
    _mutArgs_Type = _action_mutArgs_Type(spec, mutArgs_Type)
    _inArgs_Type = _action_inArgs_Type(spec, inArgs_Type)
    return ProblemFuncActionTypes(
        attr, spec, _outArgs_Type, _mutArgs_Type, _inArgs_Type
    )
end

function ProblemFuncActionTypes(
    action::ProblemFuncActionTypes;
    attr::AbstractFunctionQualifier = action.attr,
    spec::ProblemFunctionSpec = action.spec,
    outArgs_Type = action._outArgs_Type,
    mutArgs_Type = action._mutArgs_Type,
    inArgs_Type = action._inArgs_Type,   
)
    return ProblemFuncActionTypes(
        attr, spec; outArgs_Type, mutArgs_Type, inArgs_Type
    )
end

_action_args_Type(::Val{:out}, spec) = _output_args_Type(spec)
_action_args_Type(::Val{:in}, spec) = _input_args_Type(spec)
_action_args_Type(::Val{:mut}, spec) = _mutable_args_Type(spec)

_action_outArgs_Type(spec, aT) = __action_args_Type(Val(:out), spec, aT)
_action_inArgs_Type(spec, aT) = __action_args_Type(Val(:in), spec, aT)
_action_mutArgs_Type(spec, aT) = __action_args_Type(Val(:mut), spec, aT)

function __action_args_Type(whichval, spec, ::Nothing)
    return _action_args_Type(whichval, spec)
end

function __action_args_Type(
    whichval, spec, args_Types::Type
)
    return __action_args_Type(whichval, spec, Tuple{args_Types})
end

function __action_args_Type(
    whichval, spec, args_Types::Tuple{Vararg{Type}}
)
    return __action_args_Type(whichval, spec, Tuple{args_Types...})
end
function __action_args_Type(
    whichval, spec, args_Type::Type{<:Tuple}
)
    super_args_Type = _action_args_Type(whichval, spec)
    return _sub_args_Type_or_generic(args_Type, super_args_Type)
end

@nospecialize
function _sub_args_Type_or_generic(
    ::Type{subT}, ::Type{superT}
) where {superT<:Tuple, subT <: superT}
    return subT
end
function _sub_args_Type_or_generic(
    ::Type{subT}, ::Type{superT}
) where {superT<:Tuple, subT <: Tuple}
    @debug "type `$(subT)` not subtype of `$(superT)` (used as fallback)."
    return superT
end
@specialize


@nospecialize
function is_implemented(
    mop::AbstractProblem,
    action::AbstractProblemFuncAction
)
    func = _func(action)
    args_Type = _call_args_Type(action)
    return is_supported(mop, func, args_Type)
end
function is_supported(
    mop::AbstractProblem,
    func, 
    args_Type :: Type{<:Tuple}
)
    return _exists_problem_method(func, mop, args_Type)
end

function _action_enabled_by_other(
    sub::AbstractProblemFuncAction,
    super::AbstractProblemFuncAction
) :: Bool 
    _func(sub) !== _func(super) && return false
    return _call_args_Type(sub) <: _call_args_Type(super)
end
@specialize

function (action::AbstractProblemFuncAction)(mop, args...)
    return _eval_problem_action(action, mop, args)
end

function _eval_problem_action(
    action::AbstractProblemFuncAction, mop, args
)
    func = _func(action)
    args_Type = _eval_args_Type(action)
    attr = _attr(action)
    return __eval_problem_action(func, mop, attr, args, args_Type)
end

function __eval_problem_action(
    func, mop, attr, args::aT, ::Type{args_Type}
) where {
    args_Type <: Tuple, aT <: args_Type
}
    return func(mop, attr, args...)
end

function __eval_problem_action(
    func, mop, attr, args, args_Type
)
    error("`$(func)`: argument types `$(typeof(args))` don't match action definition `$(args_Type)`.")
end

function perform_action(
    action::AbstractProblemAction,
    mop::AbstractProblem,
    args...
)
    return action(mop, args...)
end

function _ip_alloc(
    action::AbstractProblemFuncAction{aT, sT, oT, mT, iT},
    mop::AbstractProblem,
    args...;
) where {aT, sT, oT, mT, iT}
    attr = _attr_from_type(aT)
    spec = _spec(action)

    return _ip_alloc(
        _mutation(spec), _order(spec), _batched(spec), _covalence(spec), mop, attr, args...
    )
end

_ip_alloc(::FuncOutOfPlace, o, b, c, mop, attr, args...) = ()

function _ip_alloc(
    ::FuncInPlace, o, b, c, mop, attr, x, i...;
)
    F = eltype(x)
    return __ip_alloc(F, o, b, c, mop, attr, x, i...)
end

function __ip_alloc(F, o, b, c, mop, attr, args...)
    error("preallocation not defined, $((o, b, c)), $(attr), $(args...).")
end

function __ip_alloc(
    F, ::FuncPrimals, ::FuncUnbatched, ::FuncVector, mop, attr, x::RVec
)
    return (alloc_primals(mop, attr; F),)
end
function __ip_alloc(
    F, ::FuncPrimals, ::FuncBatched, ::FuncVector, mop, attr, xs::RMat
)
    num = size(xs, 2)
    return (alloc_primals_batch(mop, attr, num; F),)
end

function __ip_alloc(
    F, ::FuncPrimals, ::FuncUnbatched, ::FuncScalar, mop, attr, x::RVec, i::Integer
)
    return error("Debug error, this should not happen.")
end

function __ip_alloc(
    F, ::FuncPrimals, ::FuncBatched, ::FuncScalar, mop, attr, xs::RMat, i::Integer
)
    num = size(xs, 2)
    return (alloc_primal_batch(mop, attr, i, num; F),)
end

function __ip_alloc(
    F, ::FuncFirstOrder, ::FuncUnbatched, ::FuncVector, mop, attr, args...
)
    return (alloc_jacobian(mop, attr; F),)
end
function __ip_alloc(
    F, ::FuncFirstOrder, ::FuncBatched, ::FuncVector, mop, attr, xs::RMat
)
    num = size(xs, 2)
    return (alloc_jacobian_batch(mop, attr, num; F),)
end

function __ip_alloc(
    F, ::FuncFirstOrder, ::FuncUnbatched, ::FuncScalar, mop, attr, x::RVec, i::Integer
)
    return (alloc_gradient(mop, attr, i; F),)
end

function __ip_alloc(
    F, ::FuncFirstOrder, ::FuncBatched, ::FuncScalar, mop, attr, xs::RMat, i::Integer
)
    num = size(xs, 2)
    return (alloc_gradient_batch(mop, attr, i, num; F),)
end

#=
function __ip_alloc(
    o, ::FuncBatched, c::FuncVector, mop, attr, xs::RMat
)
    return stack(
        __ip_alloc(o, FuncUnbatched(), c, mop, attr, x)
            for x = eachcol(xs)
    )
end

function __ip_alloc(
    o, ::FuncBatched, c::FuncScalar, mop, attr, xs::RMat, i::Integer
)
    return stack(
        __ip_alloc(o, FuncUnbatched(), c, mop, attr, x, i)
            for x = eachcol(xs)
    )
end
=#

function __ip_alloc(
    F, ::FuncPrimalsFirstOrder, b, c, mop, attr, args... 
)
    return append!!(
        __ip_alloc(FuncPrimals(), b, c, mop, attr, args...; F),
        __ip_alloc(FuncFirstOrder(), b, c, mop, attr, args...; F),
    )
end

function __ip_alloc(
    F, ::FuncPrimalsFirstOrder, b::FuncUnbatched, c::FuncScalar, mop, attr, x::RVec, i::Integer
)
    return __ip_alloc(FuncFirstOrder(), b, c, mop, attr, args...; F)
end