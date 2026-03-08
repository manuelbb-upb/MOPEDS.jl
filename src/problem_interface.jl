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

# The problem should indicate what precision is required:
float_type(mop::AbstractProblem) = Float64

# Like with `float_type`, other properties are queried from the problem **type**, to 
# enable type-based bridging.
# To this end, we have several attribute types:
abstract type AbstractAttribute end
# Helper to get an (zero-argument) attribute from its type:
_attr(T::Type{<:AbstractAttribute}) = T()
_attr(attr::AbstractAttribute) = attr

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

# ## Evaluation
# If there are evaluators (as indicated by `dim`), implement `calc`.\
# For linear inequality constraints ``A x ≤ b``, this should return the residual ``A - b``.\
# For linear equality constraints ``E x = c``, this should return the residual ``E - c``.\
# Nonlinear constraints take the form ``g(x) ≤ 0`` or ``h(x) = 0``.\
# There are some bridges for 0-dim evaluators and to translate between matrices and vectors.

#=
!!! note
    Bridging with `ProblemActions` tries to guess if a specialized method exists for
    subtypes of `AbstractProblem`.
    For this to work, a specialized method must also at least be as specific in the 
    other argument types as the defaults below (in order to avoid ambiguities).
    This make meta-programming a bit hard.  
    The automatic method detection can be skipped by overriding `is_generally_implemented`
    or `is_implemented_for_args`.
    Then, `_fallback` can be specialized without caring too much for the other argument types.
=#

# ### Out-Of-Place
"""
    $(TYPEDSIGNATURES)

Return vector of values for argument `x`."""
function primals(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec
)
    return _fallback(primals, mop, attr, x)
end
_fallback(::typeof(primals), mop, attr, args...) = missing::RVec

"""
    $(TYPEDSIGNATURES)

Return scalar value for output `i` and argument `x`."""
function primal(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, i::Integer
)
    return _fallback(primal, mop, attr, x, i)
end
_fallback(::typeof(primal), mop, attr, args...) = missing::Real

"""
    $(TYPEDSIGNATURES)

Return matrix, each column has values for corresponding column in `xs`."""
function primals_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat
)
    return _fallback(primals_batch, mop, attr, xs)
end
_fallback(::typeof(primals_batch), mop, attr, args...) = missing::RMat

"""
    $(TYPEDSIGNATURES)

Return vector, each entry has a value for output `i` and the corresponding column in `x`."""
function primal_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat, i::Integer
)
    return _fallback(primal_batch, mop, attr, xs, i)
end
_fallback(::typeof(primal_batch), mop, attr, args...) = missing::RVec

# ### In-Place
"""
    $(TYPEDSIGNATURES)

Modify `y` to hold values for argument `x`."""
function primals!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, y::RVec, x::RVec
)
    return _fallback(primals!, mop, attr, y, x)
end
return _fallback(::typeof(primals!), mop, attr, args...) = missing::Nothing


"""
    $(TYPEDSIGNATURES)

Return scalar value for output `i` and argument `x`."""
function primal!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, i::Integer
)
    return _fallback(primal, mop, attr, x, i)
end

"""
    $(TYPEDSIGNATURES)

Modify `ys` such that each column has values for corresponding column in `xs`."""
function primals_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, ys::RMat, xs::RMat
)
    return _fallback(primals_batch!, mop, attr, ys, xs)
end
_fallback(::typeof(primals_batch!), mop, attr, args...) = missing::Nothing

"""
    $(TYPEDSIGNATURES)

Modify `yis` such that each entry has a value for output `i` and the 
corresponding column in `xs`."""
function primal_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, yis::RVec, x::RMat, i::Integer
)
    return _fallback(primal_batch!, mop, attr, yis, x, i)
end
_fallback(::typeof(primal_batch!), mop, attr, args...) = missing::Nothing

# ## Differentiation (Array-Based)
# ### Out-Of-Place
"""
    $(TYPEDSIGNATURES)

Return Jacobian matrix for argument `x`."""
function jacobian(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec
)
    return _fallback(jacobian, mop, attr, x)
end
_fallback(::typeof(jacobian), mop, attr, args...) = missing::RMat

"""
    $(TYPEDSIGNATURES)

Return gradient vector for output `i` and argument `x`."""
function gradient(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, i::Integer
)
    return _fallback(gradient, mop, attr, x, i)
end
_fallback(::typeof(gradient), mop, attr, args...) = missing::RVec

"""
    $(TYPEDSIGNATURES)

Return a 3D array `Dys` of first-order derivative values.
That ist, `Dys[:, :, j]` is the Jacobian at `xs[:, j]`."""
function jacobian_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat
)
    return _fallback(jacobian_batch, mop, attr, xs) 
end
_fallback(::typeof(jacobian_batch), mop, attr, args...) = missing::RTensor

"""
    $(TYPEDSIGNATURES)

Return a 2D array `dys` of gradients for output `i` and the columns in `xs`.
That is, `dys[:, j]` is the gradient at `xs[:, j]`."""
function gradient_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat, i::Integer
)
    return _fallback(gradient_batch, mop, attr, xs, i)
end
_fallback(::typeof(gradient_batch), mop, attr, args...) = missing::RMat

# ### In-Place

"""
    $(TYPEDSIGNATURES)

Modify `Dy` to hold Jacobian matrix for argument `x`."""
function jacobian!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, Dy::RMat, x::RVec
)
    return _fallback(jacobian!, mop, attr, Dy, x) 
end
_fallback(::typeof(jacobian!), mop, attr, args...) = missing::Nothing

"""
    $(TYPEDSIGNATURES)

Modify `dy` to hold gradient vector for output `i` and argument `x`."""
function gradient!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, dy::RVec, x::RVec, i::Integer
)
    return _fallback(gradient!, mop, attr, dy, x, i)
end
_fallback(::typeof(gradient!), mop, attr, args...) = missing::Nothing

"""
    $(TYPEDSIGNATURES)

Modify `Dys` to hold first-order derivative values.
That is, `Dys[:, :, j]` is the Jacobian at `xs[:, j]`."""
function jacobian_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, Dys::RTensor, xs::RMat
)
    return _fallback(jacobian_batch!, mop, attr, Dys, xs)
end
_fallback(::typeof(jacobian_batch!), mop, attr, args...) = missing::Nothing

"""
    $(TYPEDSIGNATURES)

Modify `dys` to hold gradients for output `i` and the columns in `xs`.
That ist, `dys[:, j]` is the gradient at `xs[:, j]`."""
function gradient_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, dys::RMat, xs::RMat, i::Integer
)
    return _fallback(gradient_batch!, mop, attr, dys, xs, i)
end
_fallback(::typeof(gradient_batch!), mop, attr, args...) = missing::Nothing

# ## Values and First-Order Derivatives
function primals_and_jacobian(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec
)
    return _fallback(primals_and_jacobian, mop, attr, x)
end
_fallback(::typeof(primals_and_jacobian), mop, attr, args...) = missing::Tuple{RVec, RMat}

function primal_and_gradient(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, i::Integer
)
    return _fallback(primal_and_gradient, mop, attr, x, i)
end
_fallback(::typeof(primal_and_gradient), mop, attr, args...) = missing::Tuple{Real, RVec}

function primals_and_jacobian_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat
)
    return _fallback(primals_and_jacobian_batch, mop, attr, xs)
end
_fallback(::typeof(primals_and_jacobian_batch), mop, attr, args...) = missing::Tuple{RMat, RTensor}

function primal_and_gradient_batch(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, xs::RMat, i::Integer
)
    return _fallback(primal_and_gradient_batch, mop, attr, xs, i)
end
_fallback(::typeof(primal_and_gradient_batch), mop, attr, args...) = missing::Tuple{RVec, RMat}

function primals_and_jacobian!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, y::RVec, Dy::RMat, x::RVec
)
    return _fallback(primals_and_jacobian!, mop, attr, y, Dy, x)
end
_fallback(::typeof(primals_and_jacobian!), mop, attr, args...) = missing::Nothing

function primal_and_gradient!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, dy::RVec, x::RVec, i::Integer
)
    return _fallback(primal_and_gradient!, mop, attr, dy, x, i)
end
_fallback(::typeof(primal_and_gradient!), mop, attr, args...) = missing::Real

function primals_and_jacobian_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, ys::RMat, Dys::RTensor, xs::RMat
)
    return _fallback(primals_and_jacobian_batch!, mop, attr, ys, Dys, xs)
end
_fallback(::typeof(primals_and_jacobian_batch!), mop, attr, args...) = missing::Nothing

function primal_and_gradient_batch!(
    mop::AbstractProblem, attr::AbstractFunctionQualifier, ys::RVec, dys::RMat, xs::RMat, i::Integer
)
    return _fallback(primal_and_gradient_batch!, mop, attr, ys, dys, xs, i)
end
_fallback(::typeof(primal_and_gradient_batch!), mop, attr, args...) = missing::Nothing

#src # ## Differentiation (Matrix-Free)
#src # ### Out-Of-Place
#src 
#src """
#src     $(TYPEDSIGNATURES)
#src 
#src Return Jacobian-vector-product at argument `x` and vector `y`."""
#src function pushforward(
#src     mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, y::RVec,
#src )
#src     error_not_implemented(`pushforward`, mop, attr, x, y)
#src end
#src =#
#src 
#src #=
#src """
#src     $(TYPEDSIGNATURES)
#src 
#src Return scalar value for output `i` and argument `x`."""
#src function pushforward(
#src     mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RVec, i::Integer
#src )
#src     error_not_implemented(`pushforward`, mop, attr, x, i)
#src end
#src 
#src """
#src     $(TYPEDSIGNATURES)
#src 
#src Return matrix, each column has values for corresponding column in `x`."""
#src function pushforward(
#src     mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RMat
#src )
#src     error_not_implemented(`pushforward`, mop, attr, x)
#src end
#src 
#src """
#src     $(TYPEDSIGNATURES)
#src 
#src Return vector, each entry has a value for output `i` and the corresponding column in `x`."""
#src function pushforward(
#src     mop::AbstractProblem, attr::AbstractFunctionQualifier, x::RMat, i::Integer
#src )
#src     error_not_implemented(`pushforward`, mop, attr, x, i)
#src end
#src 
#src # ### In-Place


# ## Allocation
# With `float_type` and `dim` it is possible to allocate arrays.
# There are default fallbacks to allocate arrays …
function _alloc(
    pfunc, ET, mop, attr, num...
)
    sz = _array_dims(pfunc, mop, attr, num...)
    return _undef_array(ET, sz)
end
# … and predict their memory requirements:
function _bytesize(
    pfunc, ET, mop, attr, num...
)
    sz = _array_dims(pfunc, mop, attr, num...)
    return sizeof(ET) * prod(sz)
end
# Both helpers rely on `_array_dims` to be spezialized
# (which we do below for all relevant operators).
_array_dims(pfunc, mop, attr, num...) = (num...,)

# ### Function Value Vector
function alloc_primals(
    mop::AbstractProblem, 
    attr::AbstractDimAttribute, 
    ET::DataType=float_type(mop)
)
    _alloc(primals, ET, mop, attr)
end
function bytesize_primals(
    mop::AbstractProblem, 
    attr::AbstractDimAttribute, 
    ET::DataType=float_type(mop)
)
    _bytesize(primals, ET, mop, attr)
end
function _array_dims(
    ::typeof(primals), mop, attr
)
    return (dim(mop, attr),)
end

# ### Function Value Vector Batch
function alloc_primals_batch(
    mop::AbstractProblem, 
    attr::AbstractDimAttribute, 
    num::Integer,
    ET::DataType=float_type(mop)
)
    return _alloc(primals_batch, ET, mop, attr, num)
end
function bytesize_primals_batch(
    mop::AbstractProblem, 
    attr::AbstractDimAttribute, 
    num::Integer,
    ET::DataType=float_type(mop)
)
    return _bytesize(primals_batch, ET, mop, attr, num)
end
function _array_dims(
    ::typeof(primals_batch), mop, attr, num
)
    return (dim(mop, attr), num)
end

# ### Function Value Batch
function alloc_primal_batch(
    mop::AbstractProblem, 
    attr::AbstractDimAttribute, 
    i::Integer, 
    num::Integer,
    ET::DataType=float_type(mop)
)
    return _alloc(primal_batch, ET, mop, attr, num)
end
function bytesize_primal_batch(
    mop::AbstractProblem, 
    attr::AbstractDimAttribute, 
    i::Integer, 
    num::Integer,
    ET::DataType=float_type(mop)
)
    return _bytesize(primal_batch, ET, mop, attr, num)
end
function _array_dims(
    ::typeof(primal_batch), mop, attr, num
)
    return (num,)
end

# ### Jacobian
function alloc_jacobian(
    mop::AbstractProblem, 
    attr::AbstractFunctionQualifier,
    ET::DataType=float_type(mop)
)
    _alloc(jacobian, ET, mop, attr)
end
function bytesize_jacobian(
    mop::AbstractProblem, 
    attr::AbstractFunctionQualifier,
    ET::DataType=float_type(mop)
)
    return _bytesize(jacobian, ET, mop, attr)
end
function _array_dims(
    ::typeof(jacobian), mop, attr
)
    dim_in = dim(mop, Variables())
    dim_out = dim(mop, attr)
    return (dim_out, dim_in)
end

# ### Jacobian Batch
function alloc_jacobian_batch(
    mop::AbstractProblem, 
    attr::AbstractFunctionQualifier, 
    num::Integer,
    ET::DataType=float_type(mop)
)
    return _alloc(jacobian_batch, ET, mop, attr, num)
end
function bytesize_jacobian_batch(
    mop::AbstractProblem, 
    attr::AbstractFunctionQualifier, 
    num::Integer,
    ET::DataType=float_type(mop)
)
    return _bytesize(jacobian_batch, ET, mop, attr, num)
end
function _array_dims(
    ::typeof(jacobian_batch), mop, attr, num
)
    dim_in = dim(mop, Variables())
    dim_out = dim(mop, attr)
    return (dim_out, dim_in, num)
end

# ### Gradient
function alloc_gradient(
    mop::AbstractProblem, 
    attr::AbstractFunctionQualifier,
    i::Integer,
    ET::DataType=float_type(mop)
)
    return _alloc(gradient, ET, mop, attr)
end
function bytesize_gradient(
    mop::AbstractProblem, 
    attr::AbstractFunctionQualifier,
    i::Integer,
    ET::DataType=float_type(mop)
)
    return _bytesize(gradient, ET, mop, attr)
end
function _array_dims(
    ::typeof(gradient), mop, attr
)
    dim_in = dim(mop, Variables())
    return (dim_in,)
end

# ### Gradient Batch
function alloc_gradient_batch(
    mop::AbstractProblem, 
    attr::AbstractFunctionQualifier, 
    i::Integer, 
    num::Integer,
    ET::DataType=float_type(mop)
)
    return _alloc(gradient_batch, ET, mop, attr, num)
end
function bytesize_gradient_batch(
    mop::AbstractProblem, 
    attr::AbstractFunctionQualifier, 
    i::Integer, 
    num::Integer,
    ET::DataType=float_type(mop)
)
    return _bytesize(gradient_batch, ET, mop, attr, num)
end
function _array_dims(
    ::typeof(gradient_batch), mop, attr, num
)
    dim_in = dim(mop, Variables())
    return (dim_in, num)
end

#src # Hessians as tensor:
#src function alloc_hessians(
#src     mop::AbstractProblem, 
#src     attr::AbstractFunctionQualifier,
#src     ET::DataType=float_type(mop)
#src )
#src     return _alloc(hessians, ET, mop, attr)
#src end
#src function bytesize_hessians(
#src     mop::AbstractProblem, 
#src     attr::AbstractFunctionQualifier,
#src     ET::DataType=float_type(mop)
#src )
#src     _bytesize(hessians, ET, mop, attr)
#src end
#src function _array_dims(
#src     ::typeof(hessians), mop, attr
#src )
#src     n_in = dim(mop, Variables())
#src     n_out = dim(mop, attr)
#src     return (n_in, n_in, n_out)
#src end
#src 
#src # Single output Hessian:
#src function alloc_hessians(
#src     mop::AbstractProblem, 
#src     attr::AbstractFunctionQualifier,
#src     i::Integer,
#src     ET::DataType=float_type(mop)
#src )
#src     return _alloc(hessians, ET, mop, attr)
#src end
#src function bytesize_hessians(
#src     mop::AbstractProblem, 
#src     attr::AbstractFunctionQualifier,
#src     i::Integer,
#src     ET::DataType=float_type(mop)
#src )
#src     _bytesize(hessians, ET, mop, attr)
#src end
#src function _array_dims(
#src     ::typeof(hessian), mop, attr
#src )
#src     n_in = dim(mop, Variables())
#src     return (n_in, n_in)
#src end

# ## Internals
#src # Print an informative error message:
#src function error_not_implemented(
#src     funcname, args...
#src )
#src     error("`$(funcname)` not implemented for arguments of type $(typeof(args)).")
#src end

#src # Is there an autodiff backend?
#src function ad_backend(::AbstractProblem)
#src     return nothing
#src end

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