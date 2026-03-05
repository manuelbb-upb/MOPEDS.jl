module TestProbs 

import ..MOPEDS
import ..MOPEDS: RVec, RMat, RTensor, AbstractFunctionQualifier
import ..MOPEDS: AbstractProblem, Objectives, NonlinEqConstraints, NonlinIneqConstraints, Variables
import ..MOPEDS: _select_lastdim, tupstack

import ..MOPEDS: ProblemFunctionSpec

import ..MOPEDS: AbstractProblemFunctionTrait
import ..MOPEDS: FuncInPlace, FuncOutOfPlace
import ..MOPEDS: FuncPrimals, FuncFirstOrder, FuncPrimalsFirstOrder
import ..MOPEDS: FuncBatched, FuncUnbatched
import ..MOPEDS: FuncVector, FuncScalar
import BangBang: append!!

const MUT_TRAIT = Union{FuncInPlace, FuncOutOfPlace}
const ORD_TRAIT = Union{FuncPrimals, FuncFirstOrder, FuncPrimalsFirstOrder}
const BAT_TRAIT = Union{FuncBatched, FuncUnbatched}
const COV_TRAIT = Union{FuncVector, FuncScalar}

const NOTOR_MUT_TRAIT = Union{Nothing, MUT_TRAIT}
const NOTOR_ORD_TRAIT = Union{Nothing, ORD_TRAIT}
const NOTOR_BAT_TRAIT = Union{Nothing, BAT_TRAIT}
const NOTOR_COV_TRAIT = Union{Nothing, COV_TRAIT}

function trait_type_to_tuple(
    T::Type
)
    (MOPEDS._pf_trait(T),)
end

function trait_type_to_tuple(
    U::Union
)
    append!!(
        trait_type_to_tuple(U.a),
        trait_type_to_tuple(U.b)
    )
end

import ConcreteStructs: @concrete
import UnPack: @unpack

using TestItems

include("example_funcs.jl")
include("parabolas.jl")

include("utils.jl")

const BoolVal = Union{Val{true}, Val{false}}
const BoolOrBoolVal = Union{Bool, BoolVal}

_boolval(f::Bool) = Val(f)
_boolval(v::BoolVal) = v

Base.@kwdef @concrete struct ProblemFunction
    func <: AbstractVecFunc

    ## oop, unbatched, vec
    primals <: BoolVal
    jacobian <: BoolVal
    primals_and_jacobian <: BoolVal

    ## oop, unbatched, scalar
    primal <: BoolVal
    gradient <: BoolVal
    primal_and_gradient <: BoolVal

    ## ip, unbatched, vec
    primals! <: BoolVal
    jacobian! <: BoolVal
    primals_and_jacobian! <: BoolVal
    
    ## ip, unbatched, scalar
    primal! <: BoolVal
    gradient! <: BoolVal
    primal_and_gradient! <: BoolVal

    ## oop, batched, vec
    primals_batch <: BoolVal
    jacobian_batch <: BoolVal
    primals_and_jacobian_batch <: BoolVal

    ## opp, batched, scalar
    primal_batch <: BoolVal
    gradient_batch <: BoolVal
    primal_and_gradient_batch <: BoolVal

    ## ip, batched, vec
    primals_batch! <: BoolVal
    jacobian_batch! <: BoolVal
    primals_and_jacobian_batch! <: BoolVal

    ## ip, batched, scalar
    primal_batch! <: BoolVal
    gradient_batch! <: BoolVal
    primal_and_gradient_batch! <: BoolVal
end

function Base.show(io::IO, pfunc::ProblemFunction)
    vfunc = pfunc.func
    @unpack dim_in, dim_out = vfunc
    println(io, "ProblemFunction($(dim_in) → $(dim_out))")
    println(io, "  func = $(vfunc)")
    print(io,   "  implemented = {")
    for k = _implemented(pfunc)
        print(io, "$(k), ")
    end
    println(io, "}")
end

function _implemented(pfunc::ProblemFunction, v::BoolVal=Val(true))
    ret = Symbol[]
    for k = fieldnames(ProblemFunction)
        k === :func && continue
        k === :attr && continue
        getfield(pfunc, k) !== v && continue
        push!(ret, k)
    end
    return ret
end

const TRAITS_TUP = @NamedTuple{
    mutation::M,
    order::O,
    batched::B,
    covalence::C
} where {
    M <: NOTOR_MUT_TRAIT,
    O <: NOTOR_ORD_TRAIT,
    B <: NOTOR_BAT_TRAIT,
    C <: NOTOR_COV_TRAIT
}

for (tname, ttype) = (
    (:mutation, MUT_TRAIT),
    (:order, ORD_TRAIT),
    (:batched, BAT_TRAIT),
    (:covalence, COV_TRAIT)
)
    fn = Symbol("_$(tname)")
    fback = trait_type_to_tuple(ttype)
    @eval function $(fn)(traits::TRAITS_TUP)
        tr = getindex(traits, $(Meta.quot(tname)))
        if isnothing(tr)
            return $(fback)
        else
            return MOPEDS._ensure_tuple(tr)
        end
    end
end

function ProblemFunction(
    func_Type :: Type{<:AbstractVecFunc},
    traits :: TRAITS_TUP;
    dim_in :: Int,
    dim_out :: Int,
    kwargs...
)
    fields = fieldnames(ProblemFunction)
    cfg = Dict{Symbol, BoolVal}()
    traits = (;
        mutation = _mutation(traits),
        order = _order(traits),
        batched = _batched(traits),
        covalence = _covalence(traits),
    )
    for t = Iterators.product(traits...)
        mut, ord, bat, cov = t
        spec = ProblemFunctionSpec(mut, ord, bat, cov)
        MOPEDS._is_valid_spec(spec) === Val(false) && continue
        fsymb = MOPEDS._fsymb(spec)
        !(fsymb in fields) && continue
        cfg[fsymb] = Val(true)
    end
    return ProblemFunction(func_Type; dim_in, dim_out, cfg..., kwargs...)
end

function ProblemFunction(
    func_Type :: Type{<:AbstractVecFunc};
    dim_in :: Int,
    dim_out :: Int,
    kwargs...    
)
    func = init_function(func_Type; dim_in, dim_out)

    cfg = Dict{Symbol, BoolVal}()
    for k = fieldnames(ProblemFunction)
        k === :func && continue
        v = get(kwargs, k, nothing)
        if v isa BoolOrBoolVal
            cfg[k] = _boolval(v)
        else
            cfg[k] = Val(false)
        end
    end
    return ProblemFunction(; func, cfg...)
end


@concrete struct MultiobjectiveProblem <: AbstractProblem
    dim_in :: Int
    dim_objectives :: Int
    dim_nleq_constraints :: Int
    dim_nlineq_constraints :: Int
    objectives <: Union{Nothing, ProblemFunction}
    nleq_constraints <: Union{Nothing, ProblemFunction}
    nlineq_constraints <: Union{Nothing, ProblemFunction}
end

const _MOP_FTYPE = Union{Nothing, ProblemFunction, Type{<:AbstractVecFunc}}

function MultiobjectiveProblem(;
    dim_in :: Int = -1,
    dim_objectives :: Int = -1,
    dim_nleq_constraints :: Int = -1,
    dim_nlineq_constraints :: Int = -1,
    objectives :: _MOP_FTYPE = nothing,
    nleq_constraints :: _MOP_FTYPE = nothing,
    nlineq_constraints :: _MOP_FTYPE = nothing,
)
    @assert !isnothing(objectives) || !isnothing(nleq_constraints) || !isnothing(nlineq_constraints)

    if isa(objectives, ProblemFunction)
        if dim_in < 0
            dim_in = objectives.func.dim_in
        end
        if dim_objectives < 0
            dim_objectives = objectives.func.dim_out
        end
        @assert dim_in > 0
        @assert dim_in == objectives.func.dim_in
        @assert dim_objectives > 0
        @assert dim_objectives == objectives.func.dim_out
    elseif isa(objectives, Type)
        @assert dim_in > 0
        @assert dim_objectives > 0
        objectives = ProblemFunction(
            objectives; dim_in, dim_out = dim_objectives)
    elseif isnothing(objectives)
        dim_objectives = 0
    end

    if isa(nleq_constraints, ProblemFunction)
        if dim_in < 0
            dim_in = nleq_constraints.func.dim_in
        end
        if dim_nleq_constraints < 0
            dim_nleq_constraints = nleq_constraints.func.dim_out
        end
        @assert dim_in > 0
        @assert dim_in == nleq_constraints.func.dim_in
        @assert dim_nleq_constraints > 0
        @assert dim_nleq_constraints == nleq_constraints.func.dim_out
    elseif isa(nleq_constraints, Type)
        @assert dim_in > 0
        @assert dim_nleq_constraints > 0
        nleq_constraints = ProblemFunction(
            nleq_constraints; dim_in, dim_out = dim_nleq_constraints)
    elseif isnothing(nleq_constraints)
        dim_nleq_constraints = 0
    end
    
    if isa(nlineq_constraints, ProblemFunction)
        if dim_in < 0
            dim_in = nlineq_constraints.func.dim_in
        end
        if dim_nlineq_constraints < 0
            dim_nlineq_constraints = nlineq_constraints.func.dim_out
        end
        @assert dim_in > 0
        @assert dim_in == nlineq_constraints.func.dim_in
        @assert dim_nlineq_constraints > 0
        @assert dim_nlineq_constraints == nlineq_constraints.func.dim_out
    elseif isa(nlineq_constraints, Type)
        @assert dim_in > 0
        @assert dim_nlineq_constraints > 0
        nlineq_constraints = ProblemFunction(
            nlineq_constraints; dim_in, dim_out = dim_nlineq_constraints)
    elseif isnothing(nlineq_constraints)
        dim_nlineq_constraints = 0
    end
    
    return MultiobjectiveProblem(
        dim_in,
        dim_objectives,
        dim_nleq_constraints,
        dim_nlineq_constraints,
        objectives,
        nleq_constraints,
        nlineq_constraints
    )
end

function MOPEDS.show_problem(io::IO, mop::MultiobjectiveProblem)
    println(io, "MultiobjectiveProblem")
    print(io, "  [:objectives, :nleq_constraints, :nlineq_constraints]")
end

MOPEDS.dim(mop::MultiobjectiveProblem, ::Variables) = mop.dim_in
MOPEDS.dim(mop::MultiobjectiveProblem, ::Objectives) = mop.dim_objectives
MOPEDS.dim(mop::MultiobjectiveProblem, ::NonlinEqConstraints) = mop.dim_nleq_constraints
MOPEDS.dim(mop::MultiobjectiveProblem, ::NonlinIneqConstraints) = mop.dim_nlineq_constraints

_propfunc(mop::MultiobjectiveProblem, ::Objectives) = mop.objectives
_propfunc(mop::MultiobjectiveProblem, ::NonlinEqConstraints) = mop.nleq_constraints
_propfunc(mop::MultiobjectiveProblem, ::NonlinIneqConstraints) = mop.nlineq_constraints

for attr in (Objectives(), NonlinEqConstraints(), NonlinIneqConstraints())
    for fname in fieldnames(ProblemFunction)
        (fname === :func || fname === :attr ) && continue

        ## function from parent module
        ext_func = getfield(MOPEDS, fname)
        ## action interface
        action = MOPEDS._action(ext_func; attr)

#src    ## build method signature expression
#src    args_syms = Symbol[]
#src    args_sig = Expr[]
#src    for T in (
#src        MOPEDS._mutable_args_type_tuple(action)...,
#src        MOPEDS._input_args_type_tuple(action)...,
#src    )
#src        an = gensym()
#src        push!(args_syms, an)
#src        push!(args_sig, Expr(:(::), an, T))
#src    end

        ## shortcut implementation trait;
        ## by returning `IsImplemented()` or `NotImplemented()` 
        ## we don't need `is_implemented_for_args`
        @eval function MOPEDS.is_generally_implemented(
            mop::MultiobjectiveProblem,
            action::$(typeof(action))
        )
            pfunc = _propfunc(mop, $(attr))
            isnothing(pfunc) && return MOPEDS.NotImplemented()

            if getfield(pfunc, $(Meta.quot(fname))) === Val(true)
                return MOPEDS.IsImplemented()
            else
                return MOPEDS.NotImplemented()
            end
        end
        @eval function MOPEDS._fallback(
            ::$(typeof(ext_func)),
            mop::MultiobjectiveProblem,
            attr::typeof($(attr)),
            args...
        )
            pfunc = _propfunc(mop, attr)
            isnothing(pfunc) && error("Example problem has no function for `$(attr)`.")
            func = pfunc.func
            return $(fname)(func, args...)        
        end
#src    @eval function (::typeof($(ext_func)))(
#src        mop::MultiobjectiveProblem,
#src        attr::AbstractFunctionQualifier,
#src        $(args_sig...)
#src    )
#src        pfunc = _propfunc(mop, attr)
#src        isnothing(pfunc) && error("Example problem has no function for $(attr)")
#src        func = pfunc.func
#src        return $(fname)(func, $(args_syms...))
#src    end
    end
end

# ## Tests

@testitem "TestProbs: ProblemFunction & MultiobjectiveProblem" begin
    import MOPEDS: ProblemFunctionAction, Objectives, Variables, NonlinEqConstraints, NonlinIneqConstraints
    import MOPEDS: IsImplemented, NotImplemented
    import MOPEDS.TestProbs as TP
    import MOPEDS.TestProbs: ProblemFunction, MultiobjectiveProblem
    import UnPack: @unpack
    
    ## vector function to test
    vfunc_Type = TP.Parabolas{Float64}
    vfunc = TP.Parabolas(; dim_in=2, dim_out=3, F=Float64)
    
    ## treat it as objective function for a multi-objective problem
    attr = Objectives()

    ## action names (`:primal`, `jacobian!` … )
    op_symbs = filter(
        symb -> symb !== :func,
        fieldnames(ProblemFunction)
    )

    ## pre-allocate arrays and other arguments to test mapping of functions between 
    ## this submodule and parent `MOPEDS`
    x = rand(2)
    xs = rand(2, 4)
    y = similar(x, 3)
    dy = similar(x)
    Dy = similar(x, 3, 2)
    yis = similar(x, 4)
    ys = similar(x, 3, 4)
    dys = similar(x, 2, 4)
    Dys = similar(x, 3, 2, 4)
    i = 1

    ## partial call signatures for action calls
    op_args = Dict(
        :primal => (x, i),
        :primals => (x,),
        :primals! => (y, x,),
        :gradient => (x, i),
        :jacobian => (x,),
        :gradient! => (dy, x, i),
        :jacobian! => (Dy, x,),
        :primal_batch => (xs, i),
        :primals_batch => (xs,),
        :primal_batch! => (yis, xs, i),
        :primals_batch! => (ys, xs,),
        :gradient_batch => (xs, i),
        :jacobian_batch => (xs,),
        :gradient_batch! => (dys, xs, i),
        :jacobian_batch! => (Dys, xs,),
        :primal_and_gradient => (x, i),
        :primals_and_jacobian => (x,),
        :primal_and_gradient! => (dy, x, i),
        :primals_and_jacobian! => (y, Dy, x),
        :primal_and_gradient_batch => (xs, i),
        :primals_and_jacobian_batch => (xs,),
        :primal_and_gradient_batch! => (yis, dys, xs, i),
        :primals_and_jacobian_batch! => (ys, Dys, xs),
    )

    for (k, op_symb) in enumerate(op_symbs)
        ## convert `AbstractVecFunc` to `ProblemFunction` with only 1 action enabled
        pfunc = ProblemFunction(
            vfunc_Type;
            dim_in = 2,
            dim_out = 3,
            op_symb => true
        )
        ## instantiate multi-objective problem
        mop = MultiobjectiveProblem(; objectives = pfunc)
        
        if k == 1
            ## check dimensions (no benefit in doing this for every `k`)
            @test mop.dim_in == 2
            @test mop.dim_objectives == 3
            @test mop.dim_nleq_constraints == 0
            @test mop.dim_nlineq_constraints == 0
            @test MOPEDS.dim(mop, Variables()) == 2
            @test MOPEDS.dim(mop, Objectives()) == 3
            @test MOPEDS.dim(mop, NonlinEqConstraints()) == 0
            @test MOPEDS.dim(mop, NonlinIneqConstraints()) == 0
            
            ## vector function should be the same, too
            @test mop.objectives.func == vfunc
            ## otherwise, nothing:
            @test mop.nleq_constraints === nothing
            @test mop.nlineq_constraints === nothing
        end
        
        for _op_symb in op_symbs
            ## check if fields in `pfunc` are properly assigned
            v = op_symb === _op_symb ? Val(true) : Val(false)
            @test getfield(pfunc, _op_symb) === v
            
            ## check implementation traits
            Mfunc = getfield(MOPEDS, _op_symb)      # Symbol to Function from parent module
            action = MOPEDS._action(Mfunc; attr)    # Function to `ProblemFunctionAction`

            if v === Val(true)
                MOPEDS.is_generally_implemented(mop, action) === IsImplemented()
            else
                MOPEDS.is_generally_implemented(mop, action) === NotImplemented()
            end

            ## automatic method detection is not working, because we override `_fallback`:
            args = get(op_args, _op_symb, nothing)
            isnothing(args) && continue
            @test MOPEDS._exists_method_for_action(mop, action, args) === NotImplemented()

            ## nontheless, the calling `Mfunc` should always work…
            Tfunc = getfield(TP, _op_symb)
            @test Mfunc(mop, attr, args...) == Tfunc(vfunc, args...)

            ## … except for wrong attributes:
            for _attr = (NonlinEqConstraints(), NonlinIneqConstraints())
                @test_throws Exception Mfunc(mop, _attr, args...)
            end
        end
    end
end

end#module