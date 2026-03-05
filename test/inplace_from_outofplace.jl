using Test

import Accessors: @set
import MOPEDS as M
import MOPEDS.TestProbs as TP
import MOPEDS.TestProbs: MultiobjectiveProblem, Parabolas, ProblemFunction
#%%

pfunc = ProblemFunction(
    Parabolas{Float64},
    (;
        mutation = M.FuncOutOfPlace(),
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
        mutation = M.FuncInPlace(),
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
        M.inplace_from_outofplace_Bridge(),
    )
)

x = [1.0, 2.0]
xs = Float64[
    1:2:10;;
    2:2:11
] |> transpose
i = 1
for fn_oop in impl_names
    Mfunc_oop = getfield(M, fn_oop)
    
    spec_oop = M._spec(Mfunc_oop)
    spec_ip = (@set spec_oop.mutation = M.FuncInPlace())

    act_ip = M._action(spec_ip; attr)
    act_oop = M._action(spec_oop; attr)

    fn_ip = M._fsymb(spec_ip)
    Mfunc_ip = M._func(spec_ip)
    Tfunc_ip = getfield(TP, fn_ip)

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
    
    @test M.is_implemented(mop, act_ip, args_m..., args_i) === M.NotImplemented()
    @test M.is_implemented(mop, act_oop, args_i...) === M.IsImplemented()
  
    prep = M.prepare!(executor, mop, act_ip, args_m..., args_i...)
    res = M.compute(prep, mop, args_m..., args_i...)

    _args_m = deepcopy(args_m)
    cmp = Tfunc_ip(pfunc.func, _args_m..., args_i...)
    @test res == cmp
    @test args_m == _args_m
end

#=
dy = similar(x)
act_pg! = M._action(M.primal_and_gradient!; attr)
prep_pg! = M.prepare!(executor, mop, act_pg!, dy, x, 1)
@code_warntype M.compute(prep_pg!, mop, dy, x, 1)
@btime M.compute($prep_pg!, $mop, $dy, $x, 1)
@btime TP.primal_and_gradient($(pfunc.func), $x, 1)
=#