function _primal_from_primals(
    func::AbstractVecFunc,
    x::RVec,
    i::Integer
)
    return primals(func, x)[i]
end

function _primals_from_primal(
    func::AbstractVecFunc,
    x::RVec
)
    return stack(
        i -> primal(func, x, i),
        1:func.dim_out;
    )
end

function _gradient_from_jacobian(
    func::AbstractVecFunc,
    x::RVec,
    i::Integer
)
    return jacobian(func, x)[i, :]
end

function _jacobian_from_gradient(
    func::AbstractVecFunc,
    x::RVec
)
    return stack(
        i -> gradient(func, x, i),
        1:func.dim_out
    ) |> transpose
end

function _primals!_from_primal(
    func::AbstractVecFunc,
    y::RVec, x::RVec
)
    @assert length(y) == func.dim_out
    for i = eachindex(y)
        y[i] = primal(func, x, i)
    end
    return nothing
end

function _gradient_from_gradient!(
    func::AbstractVecFunc, x::RVec, i::Integer
)
    F = _array_eltype(func)
    dy = Vector{F}(undef, func.dim_in)
    gradient!(func, dy, x, i)
    return dy
end

function _gradient!_from_gradient(
    func::AbstractVecFunc, dy::RVec, x::RVec, i::Integer
)
    @assert length(dy) == func.dim_in
    copyto!(dy, gradient(func, x, i))
    return nothing
end

function _jacobian!_from_jacobian(
    func::AbstractVecFunc, Dy::RMat, x::RVec
)
    @assert size(Dy) == (func.dim_out, func.dim_in)
    copyto!(Dy, jacobian(func, x))
    return nothing
end

function _jacobian!_from_gradient!(
    func::AbstractVecFunc, Dy::RMat, x::RVec
)
    @assert size(Dy) == (func.dim_out, func.dim_in)
    for (i, dy) = enumerate(eachrow(Dy))
        gradient!(func, dy, x, i)
    end
    return nothing
end

@nospecialize
function _simple_oop_batch(
    oop_op,
    func::AbstractVecFunc, 
    xs::RMat, i...
)
    return stack(
        x -> oop_op(func, x, i...),
        eachcol(xs)
    )
end

function _tuple_oop_batch(
    oop_op,
    func::AbstractVecFunc, 
    xs::RMat, i...
)
    x1 = @view(xs[:, 1])
    res1 = oop_op(func, x1, i...)
    init = tupstack(res1)
    return mapreduce(
        x -> oop_op(func, x, i...),
        tupstack,
        Iterators.drop(eachcol(xs), 1);
        init
    )
end
function _simple_ip_batch(
    ip_op!,
    func::AbstractVecFunc, 
    zs,
    xs::RMat, 
    i...
)
    @assert last(size(zs)) == size(xs, 2)
    for (k, x) = enumerate(eachcol(xs))
        z = _select_lastdim(zs, k)
        ip_op!(func, z, x, i...)
    end
    return nothing
end
@specialize