struct Parabolas{F<:AbstractFloat} <: AbstractVecFunc
    dim_in :: Int
    dim_out :: Int
    minima :: Matrix{F}
end
_array_eltype(::Parabolas{F}) where F = F

function Base.hash(vfunc::Parabolas, h::UInt)
    return hash(
        vfunc.dim_in,
        hash(
            vfunc.dim_out,
            hash(
                vfunc.minima, h)
        )
    )
end
function Base.:(==)(afunc::Parabolas, bfunc::Parabolas)
    hash(afunc) == hash(bfunc)
end

function Parabolas(;
    dim_in :: Integer = 2,
    dim_out :: Integer = 1,
    F :: Type{<:AbstractFloat} = Float64
)
    dim_in = max(1, dim_in)
    dim_out = max(1, dim_out)
    
    if dim_out == 1
        minima = zeros(dim_in)'
    else
        ϑ = range(0, 2*π, dim_out + 1) |> collect
        ϑ = ϑ[1:end-1]
        minima = [cos.(ϑ)'; sin.(ϑ)']
    end
    minima = convert(Matrix{F}, minima)
    return Parabolas(dim_in, dim_out, minima)
end

function _init_function(
    ::Type{Parabolas};
    dim_in :: Integer,
    dim_out :: Integer
)
    return Parabolas(; dim_in, dim_out)
end

function _init_function(
    ::Type{<:Parabolas{F}};
    dim_in :: Integer,
    dim_out :: Integer
) where F<:AbstractFloat
    return Parabolas(; dim_in, dim_out, F)
end

@views function primal(
    func::Parabolas, x::RVec, i::Integer
)
    @assert length(x) == func.dim_in
    @assert 1 <= i <= func.dim_out
    ξ = func.minima[:, i]
    _x = x .- ξ
    return sum(abs2, _x)
end

@views function gradient!(
    func::Parabolas, dy::RVec, x::RVec, i::Integer
)
    @assert length(x) == func.dim_in
    @assert 1 <= i <= func.dim_out
    @assert length(dy) == func.dim_in

    ξ = func.minima[:, i]
    _x = x .- ξ
    copyto!(dy, _x)
    dy .*= 2
    return nothing
end

@testitem "TestProbs: AbstractVecFunc, Parabolas" begin
    import MOPEDS.TestProbs as TP
    import MOPEDS.TestProbs: Parabolas
    nbatch = 4

    for F = (Float16, Float32, Float64)
        func = Parabolas(; F)
        @test func isa Parabolas{F}
        @test func.dim_in == 2
        @test func.dim_out == 1
        @test func.minima == zeros(F, 2)'
        
        x = F[1.0, 2.0]
        
        y1 = TP.primal(func, x, 1)
        @test y1 isa F
        @test y1 == 5

        y = TP.primals(func, x)
        @test y isa AbstractVector{F}
        @test y == [5,]

        @test TP.primals!(func, y, x) === nothing
        @test y == [5,]

        dy1 = TP.gradient(func, x, 1)
        @test dy1 isa AbstractVector{F}
        @test dy1 == 2 .* x

        @test TP.gradient!(func, dy1, x, 1) === nothing
        @test dy1 == 2 .* x

        Dy = TP.jacobian(func, x)
        @test Dy isa AbstractMatrix{F}
        @test Dy == dy1'

        @test TP.jacobian!(func, Dy, x) === nothing
        @test Dy == dy1'

        _y1, _dy1 = TP.primal_and_gradient(func, x, 1)
        @test _y1 == y1
        @test _dy1 == dy1
        
        _y1 = TP.primal_and_gradient!(func, _dy1, x, 1)
        @test _y1 == y1
        @test _dy1 == dy1

        _y, _Dy = TP.primals_and_jacobian(func, x)
        @test _y == y
        @test _Dy == Dy

        @test TP.primals_and_jacobian!(func, y, Dy, x) === nothing
        @test _y == y
        @test _Dy == Dy

        xs = rand(F, 2, nbatch)
        y1s = TP.primal_batch(func, xs, 1)
        @test y1s isa AbstractVector{F}
        @test length(y1s) == nbatch
        for i = 1 : nbatch
            @test y1s[i] == TP.primal(func, xs[:, i], 1)
        end

        ys = TP.primals_batch(func, xs)
        @test ys isa AbstractMatrix{F}
        @test size(ys) == (1, nbatch)
        for i = 1 : nbatch
            @test ys[:, i] == TP.primals(func, xs[:, i])
        end

        dy1s = TP.gradient_batch(func, xs, 1)
        @test dy1s isa AbstractMatrix{F}
        @test size(dy1s) == (2, nbatch)
        for i = 1 : nbatch
            @test dy1s[:, i] == TP.gradient(func, xs[:, i], 1)
        end

        Dys = TP.jacobian_batch(func, xs)
        @test Dys isa AbstractArray{F, 3}
        @test size(Dys) == (1, 2, nbatch)
        for i = 1 : nbatch
            @test Dys[:, :, i] == TP.jacobian(func, xs[:, i])
        end

        _y1s, _dy1s = TP.primal_and_gradient_batch(func, xs, 1)
        @test _y1s == y1s
        @test _dy1s == dy1s

        @test TP.primal_and_gradient_batch!(func, _y1s, _dy1s, xs, 1) === nothing
        @test _y1s == y1s
        @test _dy1s == dy1s

        _ys, _Dys = TP.primals_and_jacobian_batch(func, xs)
        @test _ys == ys
        @test _Dys == Dys

        @test TP.primals_and_jacobian_batch!(func, _ys, _Dys, xs) === nothing
        @test _ys == ys
        @test _Dys == Dys
    end
end