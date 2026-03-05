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
        batched = M.FuncUnbatched(),
        covalence = nothing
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
        batched = M.FuncBatched(),
        covalence = M._covalence(spec),
    )
    act = M._action(spec; attr)
    @test M.is_implemented(mop, act) == M.NotImplemented()
end

test_bridge = M.batched_from_unbatched_Bridge()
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
for fn_unbat in impl_names
    Mfunc_unbat = getfield(M, fn_unbat)
    
    spec_unbat = M._spec(Mfunc_unbat)
    spec_bat = (@set spec_unbat.batched = M.FuncBatched())

    act_bat = M._action(spec_bat; attr)
    act_unbat = M._action(spec_unbat; attr)

    fn_bat = M._fsymb(spec_bat)
    Mfunc_bat = M._func(spec_bat)
    Tfunc_bat = getfield(TP, fn_bat)
 
    args_i = if M._covalence(spec_unbat) === M.FuncScalar()
        (x, i)
    else
        (x,)
    end
    args_m = M._ip_alloc(act_unbat, mop, args_i...)
    @test M.is_implemented(mop, act_unbat, args_m..., args_i...) === M.IsImplemented()
    
    args_i = if M._covalence(spec_bat) === M.FuncScalar()
        (xs, i)
    else
        (xs,)
    end
    args_m = M._ip_alloc(act_bat, mop, args_i...)
    @test M.is_implemented(mop, act_bat, args_m..., args_i) === M.NotImplemented()
  
    prep = M.prepare!(executor, mop, act_bat, args_m..., args_i...)
    res = M.compute(prep, mop, args_m..., args_i...)

    _args_m = deepcopy(args_m)
    cmp = Tfunc_bat(pfunc.func, _args_m..., args_i...)
    @test res == cmp
    @test args_m == _args_m
end