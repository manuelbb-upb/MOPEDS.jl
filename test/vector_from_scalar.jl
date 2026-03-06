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
        covalence = M.FuncScalar(),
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
        covalence = M.FuncVector(),
    )
    act = M._action(spec; attr)
    @test M.is_implemented(mop, act) == M.NotImplemented()
end
#%%

test_bridge = M.vector_from_scalar_Bridge()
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
for fn_scal in impl_names
    Mfunc_scal = getfield(M, fn_scal)
    
    spec_scal = M._spec(Mfunc_scal)
    spec_vec = (@set spec_scal.covalence = M.FuncVector())

    act_vec = M._action(spec_vec; attr)
    act_scal = M._action(spec_scal; attr)

    fn_vec = M._fsymb(spec_vec)
    Mfunc_vec = M._func(spec_vec)
    Tfunc_vec = getfield(TP, fn_vec)
 
    args_i = if M._batched(spec_scal) === M.FuncBatched()
        (xs,)
    else
        (x,)
    end
    args_m = M._ip_alloc(act_scal, mop, args_i...)
    @test M.is_implemented(mop, act_scal, args_m..., args_i...) === M.IsImplemented()
    
    args_i = if M._batched(spec_vec) === M.FuncBatched()
        (xs,)
    else
        (x,)
    end
    args_m = M._ip_alloc(act_vec, mop, args_i...)
    @test M.is_implemented(mop, act_vec, args_m..., args_i) === M.NotImplemented()
  
    prep = M.prepare!(executor, mop, act_vec, args_m..., args_i...)
    res = M.compute(prep, mop, args_m..., args_i...)

    _args_m = deepcopy(args_m)
    cmp = Tfunc_vec(pfunc.func, _args_m..., args_i...)
    @test res == cmp
    @test args_m == _args_m
end