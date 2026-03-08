using Test

import Accessors: @set
import MOPEDS as M
import MOPEDS.TestProbs as TP
import MOPEDS.TestProbs: MultiobjectiveProblem, Parabolas, ProblemFunction

import ForwardDiff as FD
import DifferentiationInterface as DI
import DifferentiationInterface: AutoForwardDiff
#%%

pfunc = ProblemFunction(
    Parabolas{Float64};
    dim_in = 2,
    dim_out = 3,
    primals = Val(true),
    primal = Val(true)
) 
mop = MultiobjectiveProblem(; objectives = pfunc)

test_bridge = M.ad_diff_from_oop_Bridge()
executor = M.BridgedWrapper(;
    bridges = (
        test_bridge,
    ),
    ad_backend = AutoForwardDiff()
)

x = [1.0, 2.0]
i = 1

attr = M.Objectives()
act_jacobian = M._action(M._spec(M.jacobian); attr)

prep_jacobian = M.prepare!(executor, mop, act_jacobian, x)
jac1 = M.compute(prep_jacobian, mop, x)
jac2 = TP.jacobian(pfunc.func, x)
jac3 = FD.jacobian(
    ξ -> TP.primals(pfunc.func, ξ),
    x
)
@test jac1 ≈ jac2
@test jac1 ≈ jac3

act_gradient = M._action(M._spec(M.gradient); attr)
prep_gradient = M.prepare!(executor, mop, act_gradient, x, i)
dy11 = M.compute(prep_gradient, mop, x, 1)
dy12 = TP.gradient(pfunc.func, x, 1)
@test dy11 ≈ dy12

dy21 = M.compute(prep_gradient, mop, x, 2)
dy22 = TP.gradient(pfunc.func, x, 2)
@test dy21 ≈ dy22

Dy1 = similar(x, 3, 2)
act_jacobian! = M._action(M._spec(M.jacobian!); attr)
prep_jacobian! = M.prepare!(executor, mop, act_jacobian!, Dy1, x)
M.compute(prep_jacobian!, mop, Dy1, x)
@test Dy1 ≈ jac1