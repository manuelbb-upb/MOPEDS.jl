# Supertype for functions defined in this module.
# Each subtype should implent all problem action interfaces.
abstract type AbstractVecFunc end
_array_eltype(::AbstractVecFunc) = Float64

# All subtypes have fields `dim_in` and `dim_out`, and the constructor is:

_init_function(
    func_Type::Type{T};
    dim_in :: Integer, dim_out :: Integer
) where {T<:AbstractVecFunc} = nothing :: T

# The type of such a function restricts possible dimension values.
abstract type AbstractVecFuncDimTrait end
struct DimFixed <: AbstractVecFuncDimTrait
    val :: Int
end
struct DimVar <: AbstractVecFuncDimTrait
    lb :: Int
    ub :: Int
end

function _dim_trait(
    ::Type{<:AbstractVecFunc}, 
    ::Union{Val{:in}, Val{:out}}
)
    return DimVar(1, typemax(Int))
end

function _check_dim(
    func_Type::Type{<:AbstractVecFunc},
    v :: Val{which_dim},
    dim_val :: Integer
) where {which_dim}
    dtrait = _dim_trait(func_Type, v)
    err_symb = which_dim === :in ? :input : :output

    if dtrait isa DimFixed
        if dtrait.val != dim_val
            error("Example function of type $(func_Type) needs $(err_symb) dimension $(dtrait.val).")
        end
    else
        lb, ub = dtrait.lb, dtrait.ub
        if dim_val < lb || dim_val > ub
            error("Example function of type $(func_Type) needs $(err_symb) dimension in [$(lb), $(ub)].")
        end
    end
    return dim_val
end

# Safe-guarded constructor:
function init_function(
    func_Type::Type{<:AbstractVecFunc};
    dim_in :: Integer,
    dim_out :: Integer
)
    dim_in = _check_dim(func_Type, Val(:in), dim_in)
    dim_out = _check_dim(func_Type, Val(:out), dim_out)
    
    return _init_function(func_Type; dim_in, dim_out)
end

# Default "implementations". 
# There will be stackoverflows if not specialized further.

function primal(
    func::AbstractVecFunc, x::RVec, i::Integer
)
    return _primal_from_primals(func, x, i)
end

function primals(
    func::AbstractVecFunc, x::RVec
) 
    return _primals_from_primal(func, x)
end

function primal!(
    func::AbstractVecFunc, x::RVec, i::Integer
)
    return primal(func, x, i)
end

function primals!(
    func::AbstractVecFunc, y::RVec, x::RVec
)
    return _primals!_from_primal(func, y, x)
end

function gradient(
    func::AbstractVecFunc, x::RVec, i::Integer
)
    return _gradient_from_gradient!(func, x, i)
end

function gradient!(
    func::AbstractVecFunc, dy::RVec, x::RVec, i::Integer
)
    return _gradient!_from_gradient(func, dy, x, i)
end

function jacobian(
    func::AbstractVecFunc, x::RVec
)
    return _jacobian_from_gradient(func, x)
end

function jacobian!(
    func::AbstractVecFunc, Dy::RMat, x::RVec
)
    return _jacobian!_from_gradient!(func, Dy, x)
end

function primal_and_gradient(
    func::AbstractVecFunc, x::RVec, i::Integer
)
    return (
        primal(func, x, i),
        gradient(func, x, i)
    )
end

function primals_and_jacobian(
    func::AbstractVecFunc, x::RVec
)
    return (
        primals(func, x),
        jacobian(func, x)
    )
end

function primal_and_gradient!(
    func::AbstractVecFunc, dy::RVec, x::RVec, i::Integer
)
    gradient!(func, dy, x, i)
    return primal(func, x, i)
end

function primals_and_jacobian!(
    func::AbstractVecFunc, y::RVec, Dy::RMat, x::RVec
)
    primals!(func, y, x)
    jacobian!(func, Dy, x)
    return nothing
end

function primal_batch(
    func::AbstractVecFunc, xs::RMat, i::Integer
)
    _simple_oop_batch(primal, func, xs, i)
end

function primals_batch(
    func::AbstractVecFunc, xs::RMat
)
    _simple_oop_batch(primals, func, xs)
end

function gradient_batch(
    func::AbstractVecFunc, xs::RMat, i::Integer
)
    _simple_oop_batch(gradient, func, xs, i)
end

function jacobian_batch(
    func::AbstractVecFunc, xs::RMat
)
    _simple_oop_batch(jacobian, func, xs)
end

function primal_and_gradient_batch(
    func::AbstractVecFunc, xs::RMat, i::Integer
)
    _tuple_oop_batch(primal_and_gradient, func, xs, i)
end

function primals_and_jacobian_batch(
    func::AbstractVecFunc, xs::RMat
)
    _tuple_oop_batch(primals_and_jacobian, func, xs)
end

function primal_batch!(
    func::AbstractVecFunc, ys::RVec, xs::RMat, i::Integer
)
    @assert length(ys) == size(xs, 2)
    for (k, x) = enumerate(eachcol(xs))
        ys[k] = primal(func, x, i)
    end
    return nothing
end

function primals_batch!(
    func::AbstractVecFunc, ys::RMat, xs::RMat
)
    _simple_ip_batch(primals!, func, ys, xs)
end

function gradient_batch!(
    func::AbstractVecFunc, dys::RMat, xs::RMat, i::Integer
)
    _simple_ip_batch(gradient!, func, dys, xs, i)
end

function jacobian_batch!(
    func::AbstractVecFunc, Dys::RTensor, xs::AbstractMatrix
)
    _simple_ip_batch(jacobian!, func, Dys, xs)
end

function primal_and_gradient_batch!(
    func::AbstractVecFunc, ys::RVec, dys::RMat, xs::RMat, i::Integer
)
    @assert length(ys) == size(xs, 2)
    @assert size(dys, 2) == size(xs, 2)
    for (k, x) = enumerate(eachcol(xs))
        y = _select_lastdim(ys, k)
        dy = _select_lastdim(dys, k)
        y .= primal_and_gradient!(func, dy, x, i)
    end
    return nothing
end

function primals_and_jacobian_batch!(
    func::AbstractVecFunc, ys::RMat, Dys::RTensor, xs::RMat
)
    @assert size(ys, 2) == size(xs, 2)
    @assert size(Dys, 3) == size(xs, 2)

    for (k, x) = enumerate(eachcol(xs))
        y = _select_lastdim(ys, k)
        Dy = _select_lastdim(Dys, k)
        primals_and_jacobian!(func, y, Dy, x)
    end
    return nothing
end