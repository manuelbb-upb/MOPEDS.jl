#using MOPEDS
#using Test
using TestItemRunner
using SafeTestsets

@run_package_tests
@safetestset "batched from unbatched" begin 
    include("batched_from_unbatched.jl") 
end
@safetestset "unbatched from batched" begin 
    include("unbatched_from_batched.jl") 
end
@safetestset "inplace from outofplace" begin 
    include("inplace_from_outofplace.jl") 
end
@safetestset "outofplace from inplace" begin 
    include("outofplace_from_inplace.jl") 
end
@safetestset "vector from scalar" begin 
    include("vector_from_scalar.jl") 
end
@safetestset "scalar from vector" begin 
    include("scalar_from_vector.jl") 
end