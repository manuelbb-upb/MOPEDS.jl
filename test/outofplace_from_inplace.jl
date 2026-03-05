using Test

import Accessors: @set
import MOPEDS as M
import MOPEDS.TestProbs as TP
import MOPEDS.TestProbs: MultiobjectiveProblem, Parabolas, ProblemFunction
#%%
pfunc = ProblemFunction(
    Parabolas{Float64},
    (;
        mutation = M.FuncInPlace(),
        order = nothing,
        batched = nothing,
        covalence = nothing
    )
    ;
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
        mutation = M.FuncOutOfPlace(),
        order = M._order(spec),
        batched = M._batched(spec),
        covalence = M._covalence(spec),
    )
    act = M._action(spec; attr)
    @test M.is_implemented(mop, act) == M.NotImplemented()
end
#%%
executor = M.BridgedWrapper(;
    bridges = (
        M.outofplace_from_inplace_Bridge(),
    )
)

x = [1.0, 2.0]
xs = Float64[
    1:2:10;;
    2:2:11
] |> transpose
i = 1
for fn_ip in impl_names
    Mfunc_ip = getfield(M, fn_ip)
    
    spec_ip = M._spec(Mfunc_ip)
    spec_oop = (@set spec_ip.mutation = M.FuncOutOfPlace())

    act_ip = M._action(spec_ip; attr)
    act_oop = M._action(spec_oop; attr)

    fn_oop = M._fsymb(spec_oop)
    Mfunc_oop = M._func(spec_oop)
    Tfunc_oop = getfield(TP, fn_oop)

    ξ = if M._batched(spec_ip) === M.FuncUnbatched()
        x
    else
        xs
    end
    args_i = if M._covalence(spec_ip) === M.FuncScalar()
        (ξ, i)
    else
        (ξ,)
    end
    args_m = M._ip_alloc(act_ip, mop, args_i...)
    @test M.is_implemented(mop, act_ip, args_m..., args_i) === M.IsImplemented()
    @test M.is_implemented(mop, act_oop, args_i...) === M.NotImplemented()
   
    prep = M.prepare!(executor, mop, act_oop, args_i...)
    res = M.compute(prep, mop, args_i...)
    cmp = Tfunc_oop(pfunc.func, args_i...)
    @test res == cmp
end
#%%