using Test

import Accessors: @set
import MOPEDS as M
import MOPEDS.TestProbs as TP
import MOPEDS.TestProbs: MultiobjectiveProblem, Parabolas, ProblemFunction
#%%

pfunc = ProblemFunction(
    Parabolas{Float64},
    (; 
        mutation = nothing, 
        order = nothing,
        batched = nothing, 
        covalence = M.FuncVector()
    );
    dim_in = 2,
    dim_out = 3,
) 
mop = MultiobjectiveProblem(; objectives = pfunc)

impl_names = TP._implemented(pfunc) 
attr = M.Objectives()
for fn in impl_names
    spec = M._spec(getfield(M, fn))
    act = M._action(spec; attr)
    
    @test M.is_implemented(mop, act) == M.IsImplemented()

    spec = M.ProblemFunctionSpec(;
        mutation = M._mutation(spec),
        order = M._order(spec),
        batched = M._batched(spec),
        covalence = M.FuncScalar(),
    )
    act = M._action(spec; attr)
    @test M.is_implemented(mop, act) == M.NotImplemented()
end
#%%

test_bridge = M.scalar_from_vector_Bridge()
executor = M.BridgedWrapper(;
    bridges = (
        test_bridge,
    )
)

x = [1.0, 2.0]
xs = Float64[
    1:2:10;;
    2:2:11
] |> transpose
i = 1
for fn_vec in impl_names
    Mfunc_vec = getfield(M, fn_vec)
    
    spec_vec = M._spec(Mfunc_vec)
    spec_scal = (@set spec_vec.covalence = M.FuncScalar())

    act_scal = M._action(spec_scal; attr)
    act_vec = M._action(spec_vec; attr)

    fn_scal = M._fsymb(spec_scal)
    Mfunc_scal = M._func(spec_scal)
    Tfunc_scal = getfield(TP, fn_scal)
 
    @show fn_vec, fn_scal
    
    args_i = if M._batched(spec_vec) === M.FuncBatched()
        (xs,)
    else
        (x,)
    end
    args_m = M._ip_alloc(act_vec, mop, args_i...)
    @test M.is_implemented(mop, act_vec, args_m..., args_i...) === M.IsImplemented()
    
    args_i = if M._batched(spec_scal) === M.FuncBatched()
        (xs, i)
    else
        (x, i)
    end
    args_m = M._ip_alloc(act_scal, mop, args_i...)
    @test M.is_implemented(mop, act_scal, args_m..., args_i) === M.NotImplemented()
  
    prep = M.prepare!(executor, mop, act_scal, args_m..., args_i...)
    res = M.compute(prep, mop, args_m..., args_i...)

    _args_m = deepcopy(args_m)
    cmp = Tfunc_scal(pfunc.func, _args_m..., args_i...)
    @test res == cmp
    @test args_m == _args_m
end