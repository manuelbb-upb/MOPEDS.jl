import StackViews: StackView

function calc(
    mop::AbstractProblem,
    attr::LinConstraints, 
    x::RVec
)
    return _linear_vecfun_mo(mop, attr, x)
end

function is_supported(
    mop::AbstractProblem,
    ::typeof(calc),
    args_Type :: Type{<:Tuple{attr_Type, RVec}}
) where {attr_Type <: LinConstraints}
    return is_supported(constraint_matrices, mop, Tuple{attr_Type})
end

function calc(
    mop::AbstractProblem,
    attr::LinConstraints, 
    x::RMat
)
    return _linear_vecfun_mo(mop, attr, x)
end

function is_supported(
    mop::AbstractProblem,
    ::typeof(calc),
    args_Type :: Type{<:Tuple{attr_Type, RMat}}
) where {attr_Type <: LinConstraints}
    return is_supported(constraint_matrices, mop, Tuple{attr_Type})
end

function calc(
    mop::AbstractProblem,
    attr::LinConstraints, 
    x::RVec,
    i::Integer
)
    return _linear_vecfun_so(mop, attr, x, i)
end

function is_supported(
    mop::AbstractProblem,
    ::typeof(calc),
    args_Type :: Type{<:Tuple{attr_Type, RVec, Integer}}
) where {attr_Type <: LinConstraints}
    return is_supported(constraint_matrices, mop, Tuple{attr_Type})
end

function calc(
    mop::AbstractProblem,
    attr::LinConstraints, 
    x::RMat,
    i::Integer
)
    return _linear_vecfun_so(mop, attr, x, i)
end

function is_supported(
    mop::AbstractProblem,
    ::typeof(calc),
    args_Type :: Type{<:Tuple{attr_Type, RMat, Integer}}
) where {attr_Type <: LinConstraints}
    return is_supported(constraint_matrices, mop, Tuple{attr_Type})
end

function calc!(
    mop::AbstractProblem,
    attr::LinConstraints, 
    y::RVec,
    x::RVec
)
    return _linear_vecfun_mo!(mop, attr, y, x)
end

function is_supported(
    mop::AbstractProblem,
    ::typeof(calc!),
    args_Type :: Type{<:Tuple{attr_Type, RVec, RVec}}
) where {attr_Type <: LinConstraints}
    return is_supported(constraint_matrices, mop, Tuple{attr_Type})
end

function calc!(
    mop::AbstractProblem,
    attr::LinConstraints, 
    y::RMat,
    x::RMat
)
    return _linear_vecfun_mo!(mop, attr, y, x)
end

function is_supported(
    mop::AbstractProblem,
    ::typeof(calc!),
    args_Type :: Type{<:Tuple{attr_Type, RMat, RMat}}
) where {attr_Type <: LinConstraints}
    return is_supported(constraint_matrices, mop, Tuple{attr_Type})
end

function calc!(
    mop::AbstractProblem,
    attr::LinConstraints, 
    yi::RRef,
    x::RVec,
    i::Integer
)
    yi[] = _linear_vecfun_so(mop, attr, x, i)
    return yi
end

function is_supported(
    mop::AbstractProblem,
    ::typeof(calc!),
    args_Type :: Type{<:Tuple{attr_Type, RRef, RVec, Integer}}
) where {attr_Type <: LinConstraints}
    return is_supported(constraint_matrices, mop, Tuple{attr_Type})
end

function calc!(
    mop::AbstractProblem,
    attr::LinConstraints, 
    yi::RVec,
    x::RMat,
    i::Integer
)
    (M, v) = constraint_matrices(mop, attr)
    _M = @view(M[i:i, :])
    _v = @view(v[i:i])
    return __linear_vecfun!(yi', _M, _v, x)
end

function is_supported(
    mop::AbstractProblem,
    ::typeof(calc!),
    args_Type :: Type{<:Tuple{attr_Type, RVec, RMat, Integer}}
) where {attr_Type <: LinConstraints}
    return is_supported(constraint_matrices, mop, Tuple{attr_Type})
end

function _linear_vecfun_mo(mop, attr, x)
    (M, v) = constraint_matrices(mop, attr)
    return __linear_vecfun(M, v, x)
end

function _linear_vecfun_so(mop, attr, x, i)
    (M, v) = constraint_matrices(mop, attr)
    _M = @view(M[i:i, :])
    _v = @view(v[i:i])
    return __linear_vecfun(_M, _v, x)
end

function __linear_vecfun(M, v, x)
    return M * x .- v
end

function _linear_vecfun_mo!(mop, attr, y, x)
    (M, v) = constraint_matrices(mop, attr)
    return __linear_vecfun!(y, M, v, x)
end

function __linear_vecfun!(y, M, v, x)
    ## copyto!(y, v)  # only works for equaly sized arrays, but `y` can be Matrix, `v` a Vector
    y .= v
    LA.mul!(y, M, x, 1, -1)
    return y
end

#=
function gradients(lvf::LinearVectorFunction, x::RVec)
    return copy(transpose(lvf.M))
end

function gradients_batched(
    lvf::LinearVectorFunction, x::RMat
)
    J = copy(transpose(lvf.M))
    return StackView([J for _=axes(x, 2)])
end

function gradient(lvf::LinearVectorFunction, x::RVec, i::Integer)
    return lvf.M[i, :]
end

function gradient_batched(lvf::LinearVectorFunction, x::RMat, i::Integer)
    g = lvf.M[i, :]
    return StackView([g for _=axes(x, 2)])
end
=#