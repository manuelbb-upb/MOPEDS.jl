import BangBang: deleteat!!, append!!

# # Computing function values with `ProblemFunctionAction`

# ## Core Concepts
#=
A `ProblemFunctionAction` is a single method interface for problems 
subtyping `AbstractProblem`.
When a problem declares that a certain `ProblemFunctionAction` is implemented,
then a suitable method for computing the values or derivatives of vector-valued
problem functions (objectives, nonlinear equality or inequality constraints)
is assumed to be defined.
Each `ProblemFunctionAction` is defined by traits that specify the type and 
shape of the arguments of the corresponding method for a uniquely associated 
function.
=#
# There are 4 categories of function traits inheriting from `AbstractProblemFunctionTrait`:
abstract type AbstractProblemFunctionTrait end
abstract type AbstractMutationTrait <: AbstractProblemFunctionTrait end
abstract type AbstractFunctionOrderTrait <: AbstractProblemFunctionTrait end
abstract type AbstractBatchedTrait <: AbstractProblemFunctionTrait end
abstract type AbstractCovalenceTrait <: AbstractProblemFunctionTrait end

# Singleton traits allow for easy construction:
_pf_trait(trait::AbstractProblemFunctionTrait) = trait
_pf_trait(T::Type{<:AbstractProblemFunctionTrait}) = T()

# Named constructors for different trait categories:
for (trait_fn, trait_Type) in (
    (:_mutation, AbstractMutationTrait),
    (:_order, AbstractFunctionOrderTrait),
    (:_batched, AbstractBatchedTrait),
    (:_covalence, AbstractCovalenceTrait)
)
    @eval function $(trait_fn)(
       trait_ :: Union{T, Type{<:T}}
    ) where T<:$(trait_Type)
        return _pf_trait(trait_)
    end
end

# Pretty-printing of traits based on types:
_trait_str(traitT::Type{<:AbstractProblemFunctionTrait}) = repr(traitT)
_trait_str(trait::AbstractProblemFunctionTrait) = _trait_str(typeof(trait))

# The action stores traits for all categories and an `attr::AbstractFunctionQualifier`
# to indicate which problem function (objectives, constraints...) to compute values for:
Base.@kwdef @concrete struct ProblemFunctionSpec
    mutation <: AbstractMutationTrait
    order <: AbstractFunctionOrderTrait
    batched <: AbstractBatchedTrait
    covalence <: AbstractCovalenceTrait
end

Base.@kwdef @concrete struct ProblemFunctionAction
    attr <: AbstractFunctionQualifier
    spec <: ProblemFunctionSpec
end

# Each 4-tuple of traits (a `ProblemFunctionSpec` is uniquely associated 
# with some function that have a suitable methode implemented as described below.
#
# The `mutation` trait indicates the type/number of output and mutable arguments
# expected by the corresponding method.
struct FuncInPlace <: AbstractMutationTrait end
struct FuncOutOfPlace <: AbstractMutationTrait end
## pretty-printing:
_trait_str(::Type{FuncInPlace}) = "ip"
_trait_str(::Type{FuncOutOfPlace}) = "oop"

# The `order` trait indicates which values to compute, e.g., primal values or 
# derivatives, or both: 
struct FuncPrimals <: AbstractFunctionOrderTrait end
struct FuncFirstOrder <: AbstractFunctionOrderTrait end
struct FuncPrimalsFirstOrder <: AbstractFunctionOrderTrait end
## struct FuncHessians <: AbstractFunctionOrderTrait end
struct FuncPushforward <: AbstractFunctionOrderTrait end
## pretty-printing:
_trait_str(::Type{FuncPrimals}) = "dₓ⁰"
_trait_str(::Type{FuncFirstOrder}) = "dₓ¹"
_trait_str(::Type{FuncPrimalsFirstOrder}) = "(dₓ⁰,dₓ¹)"
_trait_str(::Type{FuncPushforward}) = "jvp"

# The `batched` trait tells us whether to process a single input vector
# or multiple input columns at once:
struct FuncBatched <: AbstractBatchedTrait end
struct FuncUnbatched <: AbstractBatchedTrait end
## pretty-printing
_trait_str(::Type{FuncBatched}) = "xs"
_trait_str(::Type{FuncUnbatched}) = "x"

# The `covalence` trait specifies output dimensionality:
# For a vector-valued problem function, either all output dimensions are considered,
# or a single output.
struct FuncVector <: AbstractCovalenceTrait end
struct FuncScalar <: AbstractCovalenceTrait end
## pretty-printing
_trait_str(::Type{FuncVector}) = "f[:]"
_trait_str(::Type{FuncScalar}) = "f[i]"

# As all traits are singletons, they can be extracted from the type of an action
# or from its fields.  
# Field accessors for a `spec::ProblemFunctionSpec`:
_mutation(spec::ProblemFunctionSpec) = spec.mutation
_order(spec::ProblemFunctionSpec) = spec.order
_batched(spec::ProblemFunctionSpec) = spec.batched
_covalence(spec::ProblemFunctionSpec) = spec.covalence

# Type-parameter accessors for a `spec::ProblemFunctionSpec`:
function _mutation(
    ::Type{<:ProblemFunctionSpec{mT, oT, bT, cT}}
) where {mT, oT, bT, cT}
    return _mutation(mT)
end
function _order(
    ::Type{<:ProblemFunctionSpec{mT, oT, bT, cT}}
) where {mT, oT, bT, cT}
    return _order(oT)
end
function _batched(
    ::Type{<:ProblemFunctionSpec{mT, oT, bT, cT}}
) where {mT, oT, bT, cT}
    return _batched(bT)
end
function _covalence(
    ::Type{<:ProblemFunctionSpec{mT, oT, bT, cT}}
) where {mT, oT, bT, cT}
    return _covalence(cT)
end

# Simple accessors for `ProblemFunctionAction`:
_attr(action::ProblemFunctionAction) = action.attr
_attr(::Type{<:ProblemFunctionAction{aT, sT}}) where {aT, sT} = _attr(aT)

_spec(action::ProblemFunctionAction) = action.spec

# We can also instantiate a spec or an action from its type:
_spec(spec::ProblemFunctionSpec) = spec
function _spec(
    spec_Type::Type{<:ProblemFunctionSpec}
)
    return ProblemFunctionSpec(;
        mutation = _mutation(spec_Type),
        order = _order(spec_Type),
        batched = _batched(spec_Type),
        covalence = _covalence(spec_Type)
    )
end
function _spec(
    ::Type{<:ProblemFunctionAction{attr_Type, spec_Type}}
) where {attr_Type, spec_Type}
    return _spec(spec_Type)
end
 
# With `_spec`, other simple accessors for `ProblemFunctionAction` are generated:
const PFACTION_OR_TYPE = Union{ProblemFunctionAction, Type{<:ProblemFunctionAction}}

for accessor_func in (
    :_mutation,
    :_order,
    :_batched,
    :_covalence
)
    @eval function $(accessor_func)(
        action_ :: PFACTION_OR_TYPE
    )
        return $(accessor_func)(_spec(action_))
    end
end

# Construct an action from a type:
_action(action::ProblemFunctionAction) = action
function _action(
    action_Type::Type{<:ProblemFunctionAction}
)
    return ProblemFunctionAction(;
        attr = _attr(action_Type),
        spec = _spec(action_Type)
   )
end

# ## Trait-Method Mapping

#=
Consider the function `primal_and_gradient!`.
For some problem `mop::AbstractProblem` and `attr::AbstractFunctionQualifier`,
we would call it like
```
    yi = primal_and_gradient!(mop, attr, dyi, x, i)
```
There is one scalar output argument `yi::Real`, one mutable input argument
`dyi::RVec` and two immutable inputs `x::RVec` and `i::Integer`.
* The exclamation mark signals a mutable function,
* the function name hints at primal and first-order derivative values being requested,
* `x` is a vector, so no batching,
* `i` is the output index of the vector-valued function to compute a 
  scalar primal value `yi` and a single gradient `dyi` for.
So the associated `ProblemFunctionAction` is 
```
    action = ProblemFunctionAction(; 
        attr,
        mutation = FuncInPlace(),
        order = FuncPrimalsFirstOrder(),
        batched = FuncUnbatched(),
        covalence = FuncScalar()
    )
```
We automatically define a bijection between function types and specs:
=#
const PFSPEC_OR_TYPE = Union{ProblemFunctionSpec, Type{<:ProblemFunctionSpec}} 

_fsymb(spec::PFSPEC_OR_TYPE) = error("No function name symbol defined for (invalid) spec $(spec).")
_func(spec::PFSPEC_OR_TYPE) = error("No problem function defined for (invalid) spec $(spec).")
_spec(func::Function) = error("No valid spec defined for given problem function $(func).")
_is_valid_spec(::PFSPEC_OR_TYPE) = Val{false}()
_is_valid_func(::Function) = Val{false}()
for (func, spec_traits) in (
    ## zeroth-order, oop
    (:primals, (FuncOutOfPlace(), FuncPrimals(), FuncUnbatched(), FuncVector())),
    (:primal, (FuncOutOfPlace(), FuncPrimals(), FuncUnbatched(), FuncScalar())),
    (:primals_batch, (FuncOutOfPlace(), FuncPrimals(), FuncBatched(), FuncVector())),
    (:primal_batch, (FuncOutOfPlace(), FuncPrimals(), FuncBatched(), FuncScalar())),
    ## zeroth-order, ip
    (:primals!, (FuncInPlace(), FuncPrimals(), FuncUnbatched(), FuncVector())),
    (:primal!, (FuncInPlace(), FuncPrimals(), FuncUnbatched(), FuncScalar())),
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
    @eval _spec(::typeof($(func))) = $(spec)
    @eval _func(::typeof($(spec))) = $(func)
    @eval _func(::Type{typeof($(spec))}) = $(func)
    @eval _fsymb(::typeof($(spec))) = $(Meta.quot(func))
    @eval _fsymb(::Type{typeof($(spec))}) = $(Meta.quot(func))
    @eval _is_valid_spec(::typeof($(spec))) = Val{true}()
    @eval _is_valid_spec(::Type{typeof($(spec))}) = Val{true}()
    @eval _is_valid_func(::typeof($(func))) = Val{true}()
end

# Other bijection helpers:
_func(action_::PFACTION_OR_TYPE) = _func(_spec(action_))

## safe-guarded constructors:
function _action(
    func::Function;
    attr::AbstractFunctionQualifier,
)
    @assert _is_valid_func(func) === Val(true) "Cannot construct a `ProblemFunctionAction` for invalid function $(func)."
    return ProblemFunctionAction(;
        attr, 
        spec = _spec(func)
    )
end
function _action(
    spec_::PFSPEC_OR_TYPE;
    attr::AbstractFunctionQualifier,
)
    @assert _is_valid_spec(spec_) === Val(true) "Cannot construct a `ProblemFunctionAction` for invalid function $(func)."
    return ProblemFunctionAction(;
        attr, 
        spec = _spec(spec_)
    )
end

#=
!!! note
    Some inplace actions also have return values.
    We take inspiration from `DifferentiationInterface.jl`, because
    dealing with references/0-dim objects is not standard in Julia.
    Hence, `primals!` is functionally equivalent to `primals`, with 
    real return value and no mutable arguments.
    And `primal_and_gradient!` returns a real and has a mutable gradient
    argument.
=#

# ### Function Arguments
#= 
All problem functions listed above have the following calling convention:
```
    out_args... = func(mop, attr, mut_args..., in_args...)
```
Ideally, methods are implemented to accept any mutable or input arguments 
of type `Real` or `AbstractArray{<:Real}`.
E.g., if a custom problem type `CustomMOP <: AbstractProblem` wants to support the
`primals_and_jacobian!` interface for `attr::Objectives`
it should define a method as such:
```
function primals_and_jacobian!(
    mop::CustomMOP, attr::Objectives, y::RVec, Dy::RMat, x::RVec
)
    ## do computations, modify `y` and `Dy`
    return nothing
end
```
Most in-place functions should return `nothing`, except for functions 
like `primal_and_gradient!`, where a `Real` value is expected.
=#

# To facilitate meta-programming and bridge development, we have helpers
# return the general argument types.
# The helpers use the accessor functions defined above and thus work on 
# objects or types:
const PFOBJ_OR_TYPE = Union{PFSPEC_OR_TYPE, PFACTION_OR_TYPE}

# #### Immutable Input Argument Types
# Number of distinct arguments
function _num_inArgs(pfobj::PFOBJ_OR_TYPE)
    length(_input_args_type_tuple(pfobj))
end

# A typed value for the length is also easily inferred:
lenval(::Tuple{Vararg{T, N} where T}) where {N} = Val{N}()
_lenval_inArgs(spec::ProblemFunctionSpec) = lenval(_input_args_type_tuple(spec))

# Tuple of types (not dependent on `attr`):
function _input_args_type_tuple(
    pfobj :: PFOBJ_OR_TYPE
)
    return _input_args_type_tuple(
        _mutation(pfobj), _order(pfobj), _batched(pfobj), _covalence(pfobj)
    )
end

_input_args_type_tuple(mutation, order, ::FuncUnbatched, ::FuncVector) = (RVec,)
_input_args_type_tuple(mutation, order, ::FuncBatched, ::FuncVector) = (RMat,)
_input_args_type_tuple(mutation, order, ::FuncUnbatched, ::FuncScalar) = (RVec, Integer)
_input_args_type_tuple(mutation, order, ::FuncBatched, ::FuncScalar) = (RMat, Integer)

# Tuple-Type:
function _input_args_Type(
    pfobj::PFOBJ_OR_TYPE
)
    return Tuple{
        _input_args_type_tuple(pfobj)...
    }
end

# #### Output Argument Types
#=
!!! note
    In our setting an output type `Tuple{}` corresponds to a `nothing` return value.
=#

# Number of arguments:
_num_outArgs(pfobj::PFOBJ_OR_TYPE) = length(_output_args_type_tuple(pfobj))
_lenval_outArgs(pfobj::PFOBJ_OR_TYPE) = lenval(_output_args_type_tuple(pfobj))

# Tuple of types (not dependent on `attr`):
function _output_args_type_tuple(
    pfobj :: PFOBJ_OR_TYPE
)
    return _output_args_type_tuple(
        _mutation(pfobj), _order(pfobj), _batched(pfobj), _covalence(pfobj)
    )
end

# In-place functions generally don't have output …
_output_args_type_tuple(::FuncInPlace, order, batched, covalence) = ()

# … except in some cases, which we have to declare:
function _output_args_type_tuple(
    ::FuncInPlace, 
    order::Union{FuncPrimals, FuncPrimalsFirstOrder}, 
    batched::FuncUnbatched, 
    covalence::FuncScalar
)
    return (first(__values_type_tuple(order, batched, covalence)),)
end

# Out-of-place function return everything that is a computed value:
function _output_args_type_tuple(
    ::FuncOutOfPlace, order, batched, covalence
)   
    return __values_type_tuple(order, batched, covalence)
end

# Finally, the tuple-type:
_output_args_Type(pfobj::PFOBJ_OR_TYPE) = Tuple{
    _output_args_type_tuple(pfobj)...
}

# #### Mutable Input Argument Types

# Numbers:
_num_mutArgs(pfobj::PFOBJ_OR_TYPE) = length(_mutable_args_type_tuple(pfobj))
_lenval_mutArgs(pfobj::PFOBJ_OR_TYPE) = lenval(_mutable_args_type_tuple(pfobj))

# Tuple of types:
function _mutable_args_type_tuple(
    pfobj::PFOBJ_OR_TYPE
)
    return _mutable_args_type_tuple(
        _mutation(pfobj), _order(pfobj), _batched(pfobj), _covalence(pfobj)
    )
end

# Out-of-place functions generally don't have mutable arguments:
_mutable_args_type_tuple(::FuncOutOfPlace, order, batched, covalence) = ()
# Otherwise, the mutable arguments have types of everything that can hold a value …
function _mutable_args_type_tuple(::FuncInPlace, order, batched, covalence)
    return __values_type_tuple(order, batched, covalence)
end
# … exept for special cases:
function _mutable_args_type_tuple(
    ::FuncInPlace, 
    order::Union{FuncPrimals, FuncPrimalsFirstOrder}, 
    batched::FuncUnbatched, 
    covalence::FuncScalar
)
    return deleteat!!(__values_type_tuple(order, batched, covalence), 1)
end

# Finally, tuple-type:
_mutable_args_Type(pfobj::PFOBJ_OR_TYPE) = Tuple{
    _mutable_args_type_tuple(pfobj)...
}

# ##### Value Container Types
# Below are either types of mutable or output arrays.  

# Zeroth-Order:
__values_type_tuple(::FuncPrimals, ::FuncUnbatched, ::FuncVector) = (RVec,)     # primals
__values_type_tuple(::FuncPrimals, ::FuncUnbatched, ::FuncScalar) = (Real,)     # primal
__values_type_tuple(::FuncPrimals, ::FuncBatched, ::FuncVector) = (RMat,)       # primals_batch
__values_type_tuple(::FuncPrimals, ::FuncBatched, ::FuncScalar) = (RVec,)       # primal_batch

# First-Order:
__values_type_tuple(::FuncFirstOrder, ::FuncUnbatched, ::FuncVector) = (RMat,)   # jacobian
__values_type_tuple(::FuncFirstOrder, ::FuncUnbatched, ::FuncScalar) = (RVec,)   # gradient
__values_type_tuple(::FuncFirstOrder, ::FuncBatched, ::FuncVector) = (RTensor,)  # jacobian_batch
__values_type_tuple(::FuncFirstOrder, ::FuncBatched, ::FuncScalar) = (RMat,)     # gradient_batch

# Zeroth-and-First-Order:
__values_type_tuple(::FuncPrimalsFirstOrder, batched, covalence) = append!!(
    __values_type_tuple(FuncPrimals(), batched, covalence),
    __values_type_tuple(FuncFirstOrder(), batched, covalence), 
)

# ## Bridging

# ### Implementation Trait
@nospecialize
function is_implemented_for_args(
    mop::AbstractProblem,
    action::ProblemFunctionAction,
    args...
)
    _check_action_args_types(action, args) === Val(false) && return NotImplemented()

    return _exists_method_for_action(mop, action, args)
end
@specialize

# Is the argument structure compatible with action?
@nospecialize
@generated function _check_action_args_types(
    action_Type::ProblemFunctionAction,
    args_Type::Tuple
)
    call_args_Type = Tuple{
        _mutable_args_type_tuple(action_Type)...,
        _input_args_type_tuple(action_Type)...
    }

    valid_val = args_Type <: call_args_Type ? Val(true) : Val(false)
    
    return :($(valid_val))
end
@specialize

# Are there user defined methods?
@nospecialize
@generated function _exists_method_for_action(
    mop_Type::AbstractProblem, action_Type::ProblemFunctionAction, args_Type::Tuple
) 
    impl = IsImplemented()
    func = _func(action_Type)               # e.g., `primals!`
    attr_Type = typeof(_attr(action_Type))  # e.g., `Objectives`
    call_args_Type = Tuple{mop_Type, attr_Type, args_Type.parameters...}   # e.g., `typeof((mop, attr, y, x))`

    ## check for method:
    met = static_which(func, call_args_Type, Val(false))
    if isnothing(met)
        ## no method can be found
        impl = NotImplemented()
    else
        if met.sig.parameters[2] >: AbstractProblem
            ## only generic method (defined in `problem_interface.jl`)
            impl = NotImplemented()
        end
    end
    return :($(impl))
end
@specialize

# ### Evaluation 
@nospecialize
function perform_action(
    mop::AbstractProblem,
    action::ProblemFunctionAction,
    args...
)
    return _perform_func_action(action, mop, args...)
end
@specialize

@nospecialize
function _perform_func_action(
    action_::PFACTION_OR_TYPE, mop::AbstractProblem, args...
)
    func = _func(action_)
    
    if _check_action_args_types(action_, args) === Val(false)
        error("`$(func)`: argument types `$(typeof(args))` don't match action definition.")
    end

    attr = _attr(action_)
    return func(mop, attr, args...)
end
@specialize
# ## Group Types

const OUTOFPLACE_SPEC = ProblemFunctionSpec{
    FuncOutOfPlace,
    <:AbstractFunctionOrderTrait,
    <:AbstractBatchedTrait,
    <:AbstractCovalenceTrait
}
const OUTOFPLACE_ACTION = ProblemFunctionAction{
    <:AbstractFunctionQualifier,
    <:OUTOFPLACE_SPEC
}

const INPLACE_SPEC = ProblemFunctionSpec{
    FuncInPlace,
    <:AbstractFunctionOrderTrait,
    <:AbstractBatchedTrait,
    <:AbstractCovalenceTrait
}
const INPLACE_ACTION = ProblemFunctionAction{
    <:AbstractFunctionQualifier,
    <:INPLACE_SPEC
}

const BATCHED_SPEC = ProblemFunctionSpec{
    <:AbstractMutationTrait,
    <:AbstractFunctionOrderTrait,
    FuncBatched,
    <:AbstractCovalenceTrait
}

const BATCHED_ACTION = ProblemFunctionAction{
    <:AbstractFunctionQualifier,
    <:BATCHED_SPEC
}

const UNBATCHED_SPEC = ProblemFunctionSpec{
    <:AbstractMutationTrait,
    <:AbstractFunctionOrderTrait,
    FuncUnbatched,
    <:AbstractCovalenceTrait
}

const UNBATCHED_ACTION = ProblemFunctionAction{
    <:AbstractFunctionQualifier,
    <:UNBATCHED_SPEC
}

const SCALAR_SPEC = ProblemFunctionSpec{
    <:AbstractMutationTrait,
    <:AbstractFunctionOrderTrait,
    <:AbstractBatchedTrait,
    FuncScalar
}

const SCALAR_ACTION = ProblemFunctionAction{
    <:AbstractFunctionQualifier,
    <:SCALAR_SPEC
}

const VECTOR_SPEC = ProblemFunctionSpec{
    <:AbstractMutationTrait,
    <:AbstractFunctionOrderTrait,
    <:AbstractBatchedTrait,
    FuncVector
}

const VECTOR_ACTION = ProblemFunctionAction{
    <:AbstractFunctionQualifier,
    <:VECTOR_SPEC
}

# ## Misc
function Base.show(
    io::IO, action::ProblemFunctionAction
)
    println(io, "$(Base.typename(typeof(action)).wrapper)")
    println(io, "  attr     = $(_attr(action))")
    println(io, "  spec     = $(_spec_str(action))")
    println(io, "  argument count:")
    println(io, "    outputs   = $(_num_outArgs(action))")
    println(io, "    mutable   = $(_num_mutArgs(action))")
    println(io, "    input     = $(_num_inArgs(action))")
end

function _spec_str(
    pfobj::PFOBJ_OR_TYPE
)
    return _trait_str(_mutation(pfobj)) * ": " * 
        _trait_str(_batched(pfobj)) * " -> " * 
        _trait_str(_order(pfobj)) * " " * 
        _trait_str(_covalence(pfobj))
end