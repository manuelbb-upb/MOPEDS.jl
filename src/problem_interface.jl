# # Draft of Problem Interface

# Problems must subtype `AbstractProblem`.
"""
    AbstractProblem

Supertype for multi-objective problems 
```math
    min_{x ∈ ℝⁿ} [ f₁(x) … fₘ(x) ],
    A ⋅ x ≤ b, E ⋅ x = c,
    g(x) ≤ 0, h(x) = 0
```"""
abstract type AbstractProblem end

#=
abstract type AbstractProblemAction{func_Type, args_Type} end

@nospecialize
function _firstArg_Type(
    action::AbstractProblemAction{func_Type, args_Type}
) where {
    func_Type, args_Type <: Tuple
}
    return first(args_Type.parameters)
end

function (action::AbstractProblemAction)(mop, args...)
    return _eval_problem_action(action, mop, args)
end

function _eval_problem_action(
    action::AbstractProblemAction{func_Type, args_Type},
    mop,
    args::aT
) where {
    func_Type,
    args_Type,
    aT <: args_Type
}
    @unpack func = action
    return func(mop, args...)
end

function _eval_problem_action(
    action::AbstractProblemAction,
    mop,
    args
)
    error("argument types don't match action definition.")
end

function _action_enabled_by_other(
    ::AbstractProblemAction{func_Type, aT},
    ::AbstractProblemAction{func_Type, _aT}
) where {func_Type, _aT, aT<:_aT}
    return true
end
@specialize

struct ProblemActionTypes{
    func_Type, args_Type
} <: AbstractProblemAction{func_Type, args_Type}
    func :: func_Type
end

struct ProblemActionArgs{
    func_Type, args_Type
} <: AbstractProblemAction{func_Type, args_Type}
    func :: func_Type
    args :: args_Type
end

function ProblemActionTypes(
    func::func_Type, args...
) where func_Type
    return ProblemActionTypes(func, typeof(args))
end

function ProblemActionTypes(
    func::func_Type, args_Type::Type{<:Tuple}
) where func_Type
    return ProblemActionTypes{func_Type, args_Type}(func)
end

function _args_Type(
    ::AbstractProblemAction{func_Type, args_Type}
) where {func_Type, args_Type}
    return args_Type
end

@nospecialize
function is_implemented(
    mop::AbstractProblem,
    action::AbstractProblemAction{func_Type, args_Type}
) where {func_Type, args_Type}
    @unpack func = action
    return is_supported(mop, func, args_Type)
end

#=
function is_supported(
    mop::AbstractProblem,
    func,
    args_Types::Type...
)
    return is_supported(mop, func, Tuple{args_Types...})
end
=#
function is_supported(
    mop::AbstractProblem,
    func, 
    args_Type :: Type{<:Tuple}
)
    return _exists_problem_method(func, mop, args_Type)
end

function is_implemented(
    bridge::AbstractBridge, 
    mop::AbstractProblem,
    action::AbstractProblemAction{func_Type, args_Type}
) where {func_Type, args_Type}
    @unpack func = action
    return bridge_supports(bridge, mop, func, args_Type)
end
function bridge_supports(
    bridge::AbstractBridge,
    mop::AbstractProblem,
    func, 
    args_Type
)
    return NotImplemented()
end

function perform_action(
    action::AbstractProblemAction{func_Type, args_Type},
    mop::AbstractProblem,
    args...
) where {func_Type, args_Type}
    #src @unpack func = action
    #src aT = Tuple{typeof(mop), args_Type.parameters...}
    #src #aT = Tuple{typeof(mop), typeof.(args)...}
    #src Base.invoke(func, aT, mop, args...)
    return action(mop, args...)
end
@specialize
=#
# The problem should indicate what precision is required:
float_type(mop::AbstractProblem) = Float64

# Like with `float_type`, other properties are queried from the problem **type**, to 
# enable type-based bridging.
# To this end, we have several attribute types:
abstract type AbstractAttribute end
# Helper to get an (zero-argument) attribute from its type:
_attr_from_type(T:: Type{<:AbstractAttribute}) = T()

# Some arguments have dimension information associated:
abstract type AbstractDimAttribute <: AbstractAttribute end
struct Variables <: AbstractDimAttribute end

# A supertype for something that can be evaluated:
abstract type AbstractFunctionQualifier <: AbstractDimAttribute end

struct Objectives <: AbstractFunctionQualifier end
struct LinEqConstraints <: AbstractFunctionQualifier end
struct LinIneqConstraints <: AbstractFunctionQualifier end
struct NonlinEqConstraints <: AbstractFunctionQualifier end
struct NonlinIneqConstraints <: AbstractFunctionQualifier end

# ## Problem Metadata
# ### Dimensions

# **Mandatory**: Specialize `dim` for `Variables()` and other attributes as needed.
dim(mop::AbstractProblem, ::AbstractDimAttribute) = 0

# With `float_type` and `dim` it is possible to allocate arrays.
# Value vector:
function alloc_primals(
    mop::AbstractProblem, attr::AbstractDimAttribute; 
    F::DataType=float_type(mop)
)
    return _undef_array(F, dim(mop, attr))
end

function alloc_primals_batch(
    mop::AbstractProblem, attr::AbstractDimAttribute, num::Integer;
    F::DataType=float_type(mop)
)
    return _undef_array(F, dim(mop, attr), num)
end

#=
# Single output value reference:
function alloc_primal(mop::AbstractProblem, attr::AbstractDimAttribute, i::Integer)
    F = float_type(mop)
    return Ref(convert(F, NaN))
end
=#

function alloc_primal_batch(
    mop::AbstractProblem, attr::AbstractDimAttribute, i::Integer, num::Integer;
    F::DataType=float_type(mop)
)
    return _undef_array(F, num)
end

# Jacobian:
function alloc_jacobian(
    mop::AbstractProblem, attr::AbstractFunctionQualifier;
    F::DataType=float_type(mop)
)
    n_in = dim(mop, Variables())
    n_out = dim(mop, attr)
    return _undef_array(F, n_out, n_in)
end

function alloc_jacobian_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, num::Integer;
    F::DataType=float_type(mop)
)
    n_in = dim(mop, Variables())
    n_out = dim(mop, attr)
    return _undef_array(F, n_out, n_in, num)
end

# Single output gradient:
function alloc_gradient(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, i::Integer;
    F::DataType=float_type(mop)
)
    n_in = dim(mop, Variables())
    return _undef_array(F, n_in)
end

function alloc_gradient_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, i::Integer, num::Integer;
    F::DataType=float_type(mop)
)
    n_in = dim(mop, Variables())
    return _undef_array(F, n_in, num)
end

# Hessians as tensor:
function alloc_hessians(
    mop::AbstractProblem, attr::AbstractFunctionQualifier;
    F::DataType=float_type(mop)
)
    n_in = dim(mop, Variables())
    n_out = dim(mop, attr)
    return _undef_array(F, n_in, n_in, n_out)
end

# Single output Hessian:
function alloc_hessian(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, i::Integer;
    F::DataType=float_type(mop)
)
    n_in = dim(mop, Variables())
    return _undef_array(F, n_in, n_in)
end

# ## Variable Bounds

# An attribute to indicate how variables are constrained:
abstract type AbstractVarBoundsAttr <: AbstractAttribute end
struct NoBounds <: AbstractVarBoundsAttr end
struct LowerBounds <: AbstractVarBoundsAttr end
struct UpperBounds <: AbstractVarBoundsAttr end
struct BoxBounds <: AbstractVarBoundsAttr end

# **Suggested**: `var_bounds` defaults to `NoBounds()`; adapt as needed:
var_bounds(::AbstractProblem) = NoBounds()

# If `var_bounds` returns `LowerBounds()` or `BoxBounds()`, then `lower_var_bounds`
# should be implemented.
function lower_var_bounds(mop::AbstractProblem)
    return lower_var_bounds(var_bounds(mop), mop)
end
function lower_var_bounds(::Union{LowerBounds, BoxBounds}, mop)
    error("`lower_var_bounds` not implemented.")
end
# Otherwise, we fall back to -∞:
function lower_var_bounds(var_bounds_attr, mop)
    return _bounds_vec(dim(mop, Variables()), float_type(mop),  -Inf)
end
# Likewise, implement `upper_var_bounds` if needed:
function upper_var_bounds(mop::AbstractProblem)
    return upper_var_bounds(var_bounds(mop), mop)
end
function upper_var_bounds(::Union{UpperBounds, BoxBounds}, mop)
    error("`upper_var_bounds` not implemented.")
end
function upper_var_bounds(var_bounds_attr, mop)
    return _bounds_vec(dim(mop, Variables()), float_type(mop), Inf)
end

# Helper to fill bounds vector:
function _bounds_vec(nvars, ::Type{F}, val) where {F}
    _val = convert(F, val)
    return fill(_val, nvars)
end

const LinConstraints = Union{LinEqConstraints, LinIneqConstraints}

# ## Linear Constraints
# If there are linear constraints, as indicated by `dimval`,
# you are advised to implement `constraint_matrices`.
function constraint_matrices(mop::AbstractProblem, attr::LinConstraints)
    ## return (A, b) for constraints A ≤ b
    ## return (E, c) for constraints E = c
    return _constraint_matrices(Val(dim(mop, attr)), mop, attr)
end
function _constraint_matrices(::Val{0}, mop::AbstractProblem, attr::LinConstraints)
    F = float_type(mop)
    n_in = dim(mop, Variables())
    M = _undef_array(F, 0, n_in)
    v = _undef_array(F, 0)
    return (M, v)
end
@nospecialize
function _constraint_matrices(attr_dim_val, mop::AbstractProblem, attr::LinConstraints)
    error("`constraint_matrices` not defined.")
end
@specialize

#=
@nospecialize
function is_supported(
    mop :: AbstractProblem, 
    ::typeof(constraint_matrices),
    args_Type::Type{<:Tuple{attr_Type}}
) where {attr_Type <: LinConstraints}
    attr = _attr_from_type(attr_Type)
    return _is_supported_constraint_matrices(
        Val(dim(mop, attr)), mop, args_Type)
end
function _is_supported_constraint_matrices(
    ::Val{0}, mop, args_Type
)
    return IsImplemented()
end
function _is_supported_constraint_matrices(
    attr_dim_val, mop, args_Type
)
    return _exists_problem_method(
        constraint_matrices, mop, args_Type)
end
@specialize
=#

# ## Evaluation
# If there are evaluators (as indicated by `dim`), implement `calc`.\
# For linear inequality constraints ``A x ≤ b``, this should return the residual ``A - b``.\
# For linear equality constraints ``E x = c``, this should return the residual ``E - c``.\
# Nonlinear constraints take the form ``g(x) ≤ 0`` or ``h(x) = 0``.\
# There are some bridges for 0-dim evaluators and to translate between matrices and vectors.

# ### Out-Of-Place
"""
    $(TYPEDSIGNATURES)

Return vector of values for argument `x`."""
function primals(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec
)
    return missing::RVec
end

"""
    $(TYPEDSIGNATURES)

Return scalar value for output `i` and argument `x`."""
function primal(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, i::Integer
)
    return missing::Real
end

"""
    $(TYPEDSIGNATURES)

Return matrix, each column has values for corresponding column in `xs`."""
function primals_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat
)
    return missing::RMat
end

"""
    $(TYPEDSIGNATURES)

Return vector, each entry has a value for output `i` and the corresponding column in `x`."""
function primal_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat, i::Integer
)
    return missing::RVec
end

# ### In-Place
"""
    $(TYPEDSIGNATURES)

Modify `y` to hold values for argument `x`."""
function primals!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, y::RVec, x::RVec
)
    return missing::Nothing
end

#=
"""
    $(TYPEDSIGNATURES)

Modify `yi` value for output `i` and argument `x`."""
function primal!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, yi::RRef, x::RVec, i::Integer
)
    error_not_implemented(`calc!`, mop, attr, yi, x, i)
end
=#

"""
    $(TYPEDSIGNATURES)

Modify `ys` such that each column has values for corresponding column in `xs`."""
function primals_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, ys::RMat, xs::RMat
)
    return missing::Nothing
end

"""
    $(TYPEDSIGNATURES)

Modify `yis` such that each entry has a value for output `i` and the 
corresponding column in `xs`."""
function primal_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, yis::RVec, x::RMat, i::Integer
)
    return missing::Nothing
end

# ## Differentiation (Array-Based)
# ### Out-Of-Place
"""
    $(TYPEDSIGNATURES)

Return Jacobian matrix for argument `x`."""
function jacobian(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec
)
    return missing::RMat
end

"""
    $(TYPEDSIGNATURES)

Return gradient vector for output `i` and argument `x`."""
function gradient(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, i::Integer
)
    return missing::RVec
end

"""
    $(TYPEDSIGNATURES)

Return a 3D array `Dys` of first-order derivative values.
That ist, `Dys[:, :, j]` is the Jacobian at `xs[:, j]`."""
function jacobian_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat
)
    return missing::RTensor
end

"""
    $(TYPEDSIGNATURES)

Return a 2D array `dys` of gradients for output `i` and the columns in `xs`.
That is, `dys[:, j]` is the gradient at `xs[:, j]`."""
function gradient_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat, i::Integer
)
    return missing::RMat
end

# ### In-Place

"""
    $(TYPEDSIGNATURES)

Modify `Dy` to hold Jacobian matrix for argument `x`."""
function jacobian!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, Dy::RMat, x::RVec
)
    return missing::Nothing
end

"""
    $(TYPEDSIGNATURES)

Modify `dy` to hold gradient vector for output `i` and argument `x`."""
function gradient!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, dy::RVec, x::RVec, i::Integer
)
    return missing::Nothing
end

"""
    $(TYPEDSIGNATURES)

Modify `Dys` to hold first-order derivative values.
That is, `Dys[:, :, j]` is the Jacobian at `xs[:, j]`."""
function jacobian_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, Dys::RTensor, xs::RMat
)
    return missing::Nothing
end

"""
    $(TYPEDSIGNATURES)

Modify `dys` to hold gradients for output `i` and the columns in `xs`.
That ist, `dys[:, j]` is the gradient at `xs[:, j]`."""
function gradient_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, dys::RMat, xs::RMat, i::Integer
)
    return missing::Nothing
end

# ## Values and First-Order Derivatives
function primals_and_jacobian(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec
)
    return missing::Tuple{RVec, RMat}
end

function primal_and_gradient(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, i::Integer
)
    return missing::Tuple{Real, RVec}
end

function primals_and_jacobian_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat
)
    return missing::Tuple{RMat, RTensor}
end

function primal_and_gradient_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat, i::Integer
)
    return missing::Tuple{RVec, RMat}
end

function primals_and_jacobian!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, y::RVec, Dy::RMat, x::RVec
)
    return missing::Nothing
end

function primal_and_gradient!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, dy::RVec, x::RVec, i::Integer
)
    return missing::Real
end

function primals_and_jacobian_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, ys::RMat, Dys::RTensor, xs::RMat
)
    return missing::Nothing
end

function primal_and_gradient_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, ys::RVec, dys::RMat, xs::RMat, i::Integer
)
    return missing::Nothing
end


# ## Differentiation (Matrix-Free)
# ### Out-Of-Place
#=
"""
    $(TYPEDSIGNATURES)

Return Jacobian-vector-product at argument `x` and vector `y`."""
function pushforward(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, y::RVec,
)
    error_not_implemented(`pushforward`, mop, attr, x, y)
end
=#

#=
"""
    $(TYPEDSIGNATURES)

Return scalar value for output `i` and argument `x`."""
function pushforward(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, i::Integer
)
    error_not_implemented(`pushforward`, mop, attr, x, i)
end

"""
    $(TYPEDSIGNATURES)

Return matrix, each column has values for corresponding column in `x`."""
function pushforward(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RMat
)
    error_not_implemented(`pushforward`, mop, attr, x)
end

"""
    $(TYPEDSIGNATURES)

Return vector, each entry has a value for output `i` and the corresponding column in `x`."""
function pushforward(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RMat, i::Integer
)
    error_not_implemented(`pushforward`, mop, attr, x, i)
end
=#

# ### In-Place

# ## Internals
# Print an informative error message:
function error_not_implemented(
    funcname, args...
)
    error("`$(funcname)` not implemented for arguments of type $(typeof(args)).")
end

# Are there user defined methods?
@nospecialize
function _exists_problem_method(
    func, mop::mop_Type, args_Type
) where {mop_Type <: AbstractProblem}
    _args_Type = Tuple{mop_Type, args_Type.parameters...}
    m = static_which(func, _args_Type, Val(false))
    if isnothing(m)
        return NotImplemented()
    end
    if m.sig.parameters[2] >: AbstractProblem
        return NotImplemented()
    end
    return IsImplemented()
end
@specialize

# Is there an autodiff backend?
function ad_backend(::AbstractProblem)
    return nothing
end

# Show some info:
function Base.show(io::IO, mop::AbstractProblem)
    mop_Type = typeof(mop)
    show_problem(io, mop)
    if !get(io, :compact, false)
        print(io, "\n\t| ")
        print(io, "VarBounds=$(var_bounds(mop)),")
        print(io, "\n\t| ")
        print(io, "Variables=$(dim(mop, Variables())), ")
        print(io, "\n\t| ")
        print(io, "Objectives=$(dim(mop, Objectives())), ")
        print(io, "\n\t| ")
        print(io, "LinEqConstraints=$(dim(mop, LinEqConstraints())), ")
        print(io, "LinIneqConstraints=$(dim(mop, LinIneqConstraints())), ")
        print(io, "\n\t| ")
        print(io, "NonlinEqConstraints=$(dim(mop, NonlinEqConstraints())), ")
        print(io, "NonlinIneqConstraints=$(dim(mop, NonlinIneqConstraints())) ")
    end
end

function show_problem(io::IO, prop::AbstractProblem)
    Base.show_default(io, prop)
end