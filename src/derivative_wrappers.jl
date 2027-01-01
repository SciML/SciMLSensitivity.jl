# Not in FiniteDiff because `u` -> scalar isn't used anywhere else,
# but could be upstreamed.
mutable struct UGradientWrapper{fType, tType, P} <: Function
    f::fType
    t::tType
    p::P
end

(ff::UGradientWrapper)(uprev) = ff.f(uprev, ff.p, ff.t)

mutable struct ParamGradientWrapper{fType, tType, uType} <: Function
    f::fType
    t::tType
    u::uType
end

(ff::ParamGradientWrapper)(p) = ff.f(ff.u, p, ff.t)

# the next four definitions are only needed in case of non-diagonal SDEs

mutable struct ParamNonDiagNoiseGradientWrapper{fType, tType, uType} <: Function
    f::fType
    t::tType
    u::uType
end

(ff::ParamNonDiagNoiseGradientWrapper)(p) = vec(ff.f(ff.u, p, ff.t))

mutable struct ParamNonDiagNoiseJacobianWrapper{fType, tType, uType, duType} <: Function
    f::fType
    t::tType
    u::uType
    du::duType
end

function (ff::ParamNonDiagNoiseJacobianWrapper)(p)
    du1 = similar(p, size(ff.du))
    du1 .= 0
    ff.f(du1, ff.u, p, ff.t)
    return vec(du1)
end

function (ff::ParamNonDiagNoiseJacobianWrapper)(du1, p)
    ff.f(du1, ff.u, p, ff.t)
    return vec(du1)
end

mutable struct UNonDiagNoiseGradientWrapper{fType, tType, P} <: Function
    f::fType
    t::tType
    p::P
end

(ff::UNonDiagNoiseGradientWrapper)(uprev) = vec(ff.f(uprev, ff.p, ff.t))

mutable struct UNonDiagNoiseJacobianWrapper{fType, tType, P, duType} <: Function
    f::fType
    t::tType
    p::P
    du::duType
end

function (ff::UNonDiagNoiseJacobianWrapper)(uprev)
    (du1 = similar(ff.du); ff.f(du1, uprev, ff.p, ff.t); vec(du1))
end

function (ff::UNonDiagNoiseJacobianWrapper)(du1, uprev)
    ff.f(du1, uprev, ff.p, ff.t)
    return vec(du1)
end

# RODE wrappers
mutable struct RODEUJacobianWrapper{fType, tType, P, WType} <: Function
    f::fType
    t::tType
    p::P
    W::WType
end

(ff::RODEUJacobianWrapper)(du1, uprev) = ff.f(du1, uprev, ff.p, ff.t, ff.W)
function (ff::RODEUJacobianWrapper)(uprev)
    (du1 = similar(uprev); ff.f(du1, uprev, ff.p, ff.t, ff.W); du1)
end

mutable struct RODEUDerivativeWrapper{F, tType, P, WType} <: Function
    f::F
    t::tType
    p::P
    W::WType
end
(ff::RODEUDerivativeWrapper)(u) = ff.f(u, ff.p, ff.t, ff.W)

mutable struct RODEParamGradientWrapper{fType, tType, uType, WType} <: Function
    f::fType
    t::tType
    u::uType
    W::WType
end

(ff::RODEParamGradientWrapper)(p) = ff.f(ff.u, p, ff.t, ff.W)

mutable struct RODEParamJacobianWrapper{fType, tType, uType, WType} <: Function
    f::fType
    t::tType
    u::uType
    W::WType
end

(ff::RODEParamJacobianWrapper)(du1, p) = ff.f(du1, ff.u, p, ff.t, ff.W)

function (ff::RODEParamJacobianWrapper)(p)
    du1 = similar(p, size(ff.u))
    ff.f(du1, ff.u, p, ff.t, ff.W)
    return du1
end

function determine_chunksize(u, alg::AbstractOverloadingSensitivityAlgorithm)
    return determine_chunksize(u, get_chunksize(alg))
end

function determine_chunksize(u, CS)
    if CS != 0
        return CS
    else
        return ForwardDiff.pickchunksize(length(u))
    end
end

function jacobian(
        f, x::AbstractArray{<:Number},
        alg::AbstractOverloadingSensitivityAlgorithm
    )
    if alg_autodiff(alg)
        uf = unwrapped_f(f)
        J = ForwardDiff.jacobian(uf, x)
    else
        # FiniteDiff's return type must match the RHS/state element type, not only
        # `eltype(x)` (e.g. complex state with real parameters, mixed precisions).
        T = if f isa Union{
                ParamGradientWrapper,
                SciMLBase.ParamJacobianWrapper,
                RODEParamJacobianWrapper,
            }
            promote_type(eltype(f.u), eltype(x))
        elseif f isa UGradientWrapper
            promote_type(eltype(f.p), eltype(x))
        else
            eltype(x)
        end
        J = FiniteDiff.finite_difference_jacobian(f, x, diff_type(alg), T)
    end
    return J
end

function jacobian!(
        J::Nothing, f, x::AbstractArray{<:Number},
        fx::Union{Nothing, AbstractArray{<:Number}},
        alg::AbstractOverloadingSensitivityAlgorithm, jac_config::Nothing
    )
    @assert isempty(x)
    return J
end
function jacobian!(J::PreallocationTools.DiffCache, x::SciMLBase.UJacobianWrapper, args...)
    return jacobian!(J.du, x, args...)
end
function jacobian!(
        J::AbstractMatrix{<:Number}, f, x::AbstractArray{<:Number},
        fx::Union{Nothing, AbstractArray{<:Number}},
        alg::AbstractOverloadingSensitivityAlgorithm, jac_config
    )
    if alg_autodiff(alg)
        uf = unwrapped_f(f)
        if fx === nothing
            ForwardDiff.jacobian!(J, uf, x)
        else
            ForwardDiff.jacobian!(J, uf, fx, x, jac_config)
        end
    else
        FiniteDiff.finite_difference_jacobian!(J, f, x, jac_config)
    end
    return nothing
end

function _adjoint_param_jacobian(S, y, t)
    (; pJ, pf, tunables, f_cache, sensealg, paramjac_config, sol) = S
    pf.t = t
    pf.u = y
    if SciMLBase.isinplace(sol.prob) || ismutabletype(typeof(f_cache))
        jacobian!(pJ, pf, tunables, f_cache, sensealg, paramjac_config)
        return pJ
    end
    return jacobian(pf, tunables, sensealg)
end

function derivative!(
        df::AbstractArray{<:Number}, f,
        x::Number,
        alg::AbstractOverloadingSensitivityAlgorithm, der_config
    )
    if alg_autodiff(alg)
        ForwardDiff.derivative!(df, f, x) # der_config doesn't work
    else
        FiniteDiff.finite_difference_derivative!(df, f, x, der_config)
    end
    return nothing
end

function gradient!(
        df::AbstractArray{<:Number}, f,
        x::Union{Number, AbstractArray{<:Number}},
        alg::AbstractOverloadingSensitivityAlgorithm, grad_config
    )
    if alg_autodiff(alg)
        ForwardDiff.gradient!(df, f, x, grad_config)
    else
        FiniteDiff.finite_difference_gradient!(df, f, x, grad_config)
    end
    return nothing
end

"""
jacobianvec!(Jv, f, x, v, alg, (buffer, seed)) -> nothing

``Jv <- J(f(x))v``
"""
function jacobianvec!(
        Jv::AbstractArray{<:Number}, f, x::AbstractArray{<:Number},
        v, alg::AbstractOverloadingSensitivityAlgorithm, config
    )
    if alg_autodiff(alg)
        buffer, seed = config
        TD = typeof(first(seed))
        T = typeof(first(seed).partials)
        @.. seed = TD(x, T(tuple(v)))
        uf = unwrapped_f(f)
        uf(buffer, seed)
        Jv .= ForwardDiff.partials.(buffer, 1)
    else
        buffer1, buffer2 = config
        f(buffer1, x)
        T = eltype(x)
        # Should it be min? max? mean?
        ϵ = sqrt(eps(real(T))) * max(one(real(T)), abs(norm(x)))
        @. x += ϵ * v
        f(buffer2, x)
        @. x -= ϵ * v
        @. Jv = (buffer2 - buffer1) / ϵ
    end
    return nothing
end
function jacobianmat!(
        JM::AbstractMatrix{<:Number}, f, x::AbstractArray{<:Number},
        M, alg::AbstractOverloadingSensitivityAlgorithm, config
    )
    buffer, seed = config
    T = eltype(seed)
    numparams = length(ForwardDiff.partials(seed[1]))
    for i in eachindex(seed)
        seed[i] = T(x[i], ForwardDiff.Partials(ntuple(j -> M[i, j], numparams)))
    end
    f(buffer, seed)
    for (j, dual) in enumerate(buffer)
        for (i, partial) in enumerate(ForwardDiff.partials(dual))
            JM[j, i] = partial
        end
    end
    return nothing
end
function _f_has_vjp(f)
    return f isa SciMLBase.AbstractSciMLFunction && SciMLBase.has_vjp(f)
end

_adjoint_parameters(p, ::SciMLBase.DespecializedParameters) =
    SciMLBase.DespecializedParameters(p)
_adjoint_parameters(p, _) = p

# `du`/`ddu` are set only for fully implicit DAE residuals F(du, u, p, t): `du` is
# the derivative evaluation point and `ddu` receives the vjp with respect to it.
# They thread through the same per-backend `_vecjacobian!` methods as the ODE
# case (each branches internally to a `_dae_vecjacobian!` helper), so DAE support
# lives exactly where a backend already does, rather than as a parallel dispatch;
# a backend without a DAE branch (e.g. Mooncake, Reactant) errors in-method.
function vecjacobian!(
        dλ, y, λ, p, t, S::TS;
        dgrad = nothing, dy = nothing,
        W = nothing, du = nothing, ddu = nothing
    ) where {TS <: SensitivityFunction}
    p = _adjoint_parameters(p, parameter_values(getprob(S)))
    if du === nothing && _f_has_vjp(S.f)
        _vecjacobian_vjp!(dλ, y, λ, p, t, S, dgrad, dy, W)
    else
        _vecjacobian!(dλ, y, λ, p, t, S, S.sensealg.autojacvec, dgrad, dy, W, du, ddu)
    end
    return
end

# Error for autojacvec backends reached with a DAE residual but no DAE branch.
function _dae_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W, du, ddu)
    return error(
        "$(nameof(typeof(isautojacvec))) is not currently supported for DAEProblem adjoints. " *
            "Use `ReverseDiffVJP()`, `EnzymeVJP()`, `ZygoteVJP()`, `TrackerVJP()`, or `autojacvec = false`."
    )
end

function vecjacobian(
        y, λ, p, t, S::TS;
        dgrad = nothing, dy = nothing,
        W = nothing
    ) where {TS <: SensitivityFunction}
    p = _adjoint_parameters(p, parameter_values(getprob(S)))
    if _f_has_vjp(S.f)
        return _vecjacobian_vjp(y, λ, p, t, S, dgrad, dy, W)
    else
        return _vecjacobian(y, λ, p, t, S, S.sensealg.autojacvec, dgrad, dy, W)
    end
end

# Use user-provided VJP from ODEFunction for state vector-Jacobian product.
# For parameter gradients (dgrad) and forward evaluation (dy), fall back to
# the AD-based autojacvec dispatch.
function _vecjacobian_vjp!(dλ, y, λ, p, t, S, dgrad, dy, W)
    f = S.f

    # Compute dλ = (df/du)^T λ via user-provided VJP
    if dλ !== nothing
        if inplace_sensitivity(S)
            if W === nothing
                f.vjp(dλ, λ, y, p, t)
            else
                f.vjp(dλ, λ, y, p, t, W)
            end
        else
            if W === nothing
                recursive_copyto!(dλ, f.vjp(λ, y, p, t))
            else
                recursive_copyto!(dλ, f.vjp(λ, y, p, t, W))
            end
        end
    end

    # Compute parameter gradient: prefer vjp_p > paramjac > AD fallback.
    if dgrad !== nothing && !isempty(dgrad)
        if SciMLBase.has_vjp_p(f)
            # Direct parameter VJP — no Jacobian materialization
            if inplace_sensitivity(S)
                if W === nothing
                    f.vjp_p(dgrad, λ, y, p, t)
                else
                    f.vjp_p(dgrad, λ, y, p, t, W)
                end
            else
                if W === nothing
                    recursive_copyto!(dgrad, f.vjp_p(λ, y, p, t))
                else
                    recursive_copyto!(dgrad, f.vjp_p(λ, y, p, t, W))
                end
            end
        elseif SciMLBase.has_paramjac(f)
            (; pJ) = S.diffcache
            if pJ === nothing
                pJ = similar(y, length(y), length(dgrad))
            end
            if W === nothing
                f.paramjac(pJ, y, p, t)
            else
                f.paramjac(pJ, y, p, t, W)
            end
            # Use pJ' * λ instead of dgrad' = λ' * pJ to avoid GPU scalar indexing
            # with Adjoint wrappers on vectors
            mul!(vec(dgrad), pJ', λ)
        else
            # AD backends compute dλ and dgrad jointly; pass dλ=nothing to skip
            # redundant state VJP (already computed above).
            _vecjacobian!(nothing, y, λ, p, t, S, S.sensealg.autojacvec, dgrad, dy, W)
            dy = nothing  # dy handled by the fallback, don't repeat below
        end
    end

    # Forward evaluation (dy is a vector also for matrix states)
    if dy !== nothing
        if W === nothing
            if inplace_sensitivity(S)
                f(reshape(dy, axes(y)), y, p, t)
            else
                recursive_copyto!(dy, vec(f(y, p, t)))
            end
        else
            if inplace_sensitivity(S)
                f(reshape(dy, axes(y)), y, p, t, W)
            else
                recursive_copyto!(dy, vec(f(y, p, t, W)))
            end
        end
    end
    return
end

function _vecjacobian_vjp(y, λ, p, t, S, dgrad, dy, W)
    f = S.f

    # Compute dλ = (df/du)^T λ via user-provided VJP
    if inplace_sensitivity(S)
        dλ = similar(y)
        if W === nothing
            f.vjp(dλ, λ, y, p, t)
        else
            f.vjp(dλ, λ, y, p, t, W)
        end
    else
        if W === nothing
            dλ = vec(f.vjp(λ, y, p, t))
        else
            dλ = vec(f.vjp(λ, y, p, t, W))
        end
    end

    # Compute parameter gradient: prefer vjp_p > paramjac > AD fallback.
    if dgrad !== nothing && !isempty(dgrad)
        if SciMLBase.has_vjp_p(f)
            if inplace_sensitivity(S)
                if W === nothing
                    f.vjp_p(dgrad, λ, y, p, t)
                else
                    f.vjp_p(dgrad, λ, y, p, t, W)
                end
            else
                if W === nothing
                    recursive_copyto!(dgrad, f.vjp_p(λ, y, p, t))
                else
                    recursive_copyto!(dgrad, f.vjp_p(λ, y, p, t, W))
                end
            end
        elseif SciMLBase.has_paramjac(f)
            pJ = similar(y, length(y), length(dgrad))
            if W === nothing
                f.paramjac(pJ, y, p, t)
            else
                f.paramjac(pJ, y, p, t, W)
            end
            # Use pJ' * λ instead of dgrad' = λ' * pJ to avoid GPU scalar indexing
            # with Adjoint wrappers on vectors
            mul!(vec(dgrad), pJ', λ)
        else
            _, _, dgrad = _vecjacobian(y, λ, p, t, S, S.sensealg.autojacvec, dgrad, dy, W)
            dy = nothing  # dy handled by the fallback
        end
    end

    # Forward evaluation
    if dy !== nothing
        if W === nothing
            if inplace_sensitivity(S)
                _dy = similar(y)
                f(_dy, y, p, t)
                dy = vec(_dy)
            else
                dy = vec(f(y, p, t))
            end
        else
            if inplace_sensitivity(S)
                _dy = similar(y)
                f(_dy, y, p, t, W)
                dy = vec(_dy)
            else
                dy = vec(f(y, p, t, W))
            end
        end
    end
    return dy, dλ, dgrad
end

function _vecjacobian!(
        dλ, y, λ, p, t, S::TS, isautojacvec::Bool, dgrad, dy,
        W, du = nothing, ddu = nothing
    ) where {TS <: SensitivityFunction}
    du === nothing ||
        return _dae_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W, du, ddu)
    (; sensealg, f) = S
    prob = getprob(S)

    (; J, uf, f_cache, jac_config) = S.diffcache

    if J isa DiffCache && dλ !== nothing
        J = get_tmp(J, dλ)
    end

    if !(prob isa AbstractNonlinearProblem) && dλ !== nothing
        if W === nothing
            if SciMLBase.has_jac(f)
                f.jac(J, y, p, t) # Calculate the Jacobian into J
            else
                if typeof(t) !== typeof(uf.t)
                    # Handle the case of ForwardDiff.Dual from Rosenbrock
                    _uf = SciMLBase.UJacobianWrapper(f, t, p)
                    # This is really slow and allocates, but it's a fallback only for a
                    # rare case so it can be optimized in the future
                    _f_cache = DiffEqBase.isinplace(prob) ? deepcopy(y) : nothing
                    _jac_config = build_jac_config(sensealg, _uf, t * dλ)
                    jacobian!(J, _uf, y, _f_cache, sensealg, _jac_config)
                else
                    uf.t = t
                    uf.p = p
                    if inplace_sensitivity(S)
                        jacobian!(J, uf, y, f_cache, sensealg, jac_config)
                    else
                        J = jacobian(uf, y, sensealg)
                    end
                end
            end
        else
            if SciMLBase.has_jac(f)
                f.jac(J, y, p, t, W) # Calculate the Jacobian into J
            else
                uf.t = t
                uf.p = p
                uf.W = W
                jacobian!(J, uf, y, f_cache, sensealg, jac_config)
            end
        end
        # Use J' * λ instead of dλ' = λ' * J to avoid GPU scalar indexing
        # with Adjoint wrappers on vectors
        mul!(vec(dλ), J', λ)
    end
    if dgrad !== nothing && !isempty(dgrad)
        (; pJ, pf, paramjac_config) = S.diffcache

        if TS <: Union{CallbackSensitivityFunction, CallbackSensitivityFunctionPSwap}
            if isscimlstructure(p) && !(p isa AbstractArray)
                _tunables_p, _, _ = canonicalize(Tunable(), p)
            elseif isfunctor(p)
                _tunables_p, _ = Functors.functor(p)
            else
                _tunables_p = p
            end
        elseif p isa AbstractArray
            # ForwardDiff/FiniteDiff need p in its original shape (e.g. Matrix);
            # canonicalize may flatten non-vector arrays, so use p directly.
            _tunables_p = p
        else
            _tunables_p = S.diffcache.tunables
        end

        if W === nothing
            if SciMLBase.has_paramjac(f)
                # Calculate the parameter Jacobian into pJ
                f.paramjac(pJ, y, p, t)
            else
                pf.t = t
                pf.u = y
                if inplace_sensitivity(S)
                    jacobian!(pJ, pf, _tunables_p, f_cache, sensealg, paramjac_config)
                else
                    temp = jacobian(pf, _tunables_p, sensealg)
                    pJ .= temp
                end
            end
        else
            if SciMLBase.has_paramjac(f)
                # Calculate the parameter Jacobian into pJ
                f.paramjac(pJ, y, p, t, W)
            else
                pf.t = t
                pf.u = y
                pf.W = W
                if inplace_sensitivity(S)
                    jacobian!(pJ, pf, _tunables_p, f_cache, sensealg, paramjac_config)
                else
                    temp = jacobian(pf, _tunables_p, sensealg)
                    pJ .= temp
                end
            end
        end
        # Use pJ' * λ instead of dgrad' = λ' * pJ to avoid GPU scalar indexing
        # with Adjoint wrappers on vectors
        mul!(vec(dgrad), pJ', λ)
    end
    # dy is a vector also for matrix states
    if dy !== nothing
        if W === nothing
            if inplace_sensitivity(S)
                f(reshape(dy, axes(y)), y, p, t)
            else
                recursive_copyto!(dy, vec(f(y, p, t)))
            end
        else
            if inplace_sensitivity(S)
                f(reshape(dy, axes(y)), y, p, t, W)
            else
                recursive_copyto!(dy, vec(f(y, p, t, W)))
            end
        end
    end
    return
end

function _vecjacobian(
        y, λ, p, t, S::TS, isautojacvec::Bool, dgrad, dy, W
    ) where {TS <: SensitivityFunction}
    dλ = similar(y, promote_type(eltype(y), eltype(λ)))
    _vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W)
    # Preserve immutable state containers after using a mutable Jacobian product buffer.
    return dy, map((_, value) -> value, y, dλ), dgrad
end

const TRACKERVJP_NOTHING_MESSAGE = """
`nothing` returned from a Tracker vector-Jacobian product (vjp) calculation.
This indicates that your function `f` is not a function of `p` or `u`, i.e. that
the derivative is constant zero. In many cases this is due to an error in
the model definition, for example accidentally using a global parameter
instead of the one in the model (`f(u,p,t)= _p .* u`).

One common cause of this is using Flux neural networks with implicit parameters,
for example `f(u,p,t) = NN(u)` does not use `p` and therefore will have a zero
derivative. The answer is to use `Flux.destructure` in this case, for example:

```julia
p,re = Flux.destructure(NN)
f(u,p,t) = re(p)(u)
prob = ODEProblem(f,u0,tspan,p)
```

Note that restructuring outside of `f`, i.e. `reNN = re(p); f(u,p,t) = reNN(u)` will
also trigger a zero gradient. The `p` must be used inside of `f`, not globally outside.

If this zero gradient with respect to `u` or `p` is intended, then one can set
`TrackerVJP(allow_nothing=true)` to override this error message. For example:

```julia
solve(prob,alg,sensealg=InterpolatingAdjoint(autojacvec=TrackerVJP(allow_nothing=true)))
```
"""

struct TrackerVJPNothingError <: Exception end

function Base.showerror(io::IO, e::TrackerVJPNothingError)
    return print(io, TRACKERVJP_NOTHING_MESSAGE)
end

function _vecjacobian!(
        dλ, y, λ, p, t, S::TS, isautojacvec::TrackerVJP, dgrad, dy,
        W, du = nothing, ddu = nothing
    ) where {TS <: SensitivityFunction}
    du === nothing ||
        return _dae_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W, du, ddu)
    (; sensealg) = S
    f = unwrapped_f(S.f)

    if inplace_sensitivity(S)
        if W === nothing
            _dy, back = Tracker.forward(y, p) do u, p
                out_ = map(zero, u)
                f(out_, u, p, t)
                Tracker.collect(out_)
            end
        else
            _dy, back = Tracker.forward(y, p) do u, p
                out_ = map(zero, u)
                f(out_, u, p, t, W)
                Tracker.collect(out_)
            end
        end

        if !(typeof(_dy) isa TrackedArray) && !(eltype(_dy) <: Tracker.TrackedReal) &&
                !sensealg.autojacvec.allow_nothing
            throw(TrackerVJPNothingError())
        end

        # Grab values from `_dy` before `back` in case mutated
        dy !== nothing && recursive_copyto!(dy, Tracker.data(_dy))

        tmp1, tmp2 = Tracker.data.(back(λ))
        dλ !== nothing && recursive_copyto!(dλ, tmp1)
        dgrad !== nothing && recursive_copyto!(dgrad, tmp2)
    else
        if W === nothing
            _dy, back = Tracker.forward(y, p) do u, p
                Tracker.collect(f(u, p, t))
            end
        else
            _dy, back = Tracker.forward(y, p) do u, p
                Tracker.collect(f(u, p, t, W))
            end
        end

        if !(typeof(_dy) isa TrackedArray) && !(eltype(_dy) <: Tracker.TrackedReal) &&
                !sensealg.autojacvec.allow_nothing
            throw(TrackerVJPNothingError())
        end

        # Grab values from `_dy` before `back` in case mutated
        dy !== nothing && recursive_copyto!(dy, Tracker.data(_dy))

        tmp1, tmp2 = Tracker.data.(back(λ))
        dλ !== nothing && recursive_copyto!(dλ, tmp1)
        dgrad !== nothing && recursive_copyto!(dgrad, tmp2)
    end
    return
end

function _vecjacobian!(
        dλ, y, λ, p, t, S::TS, isautojacvec::ReverseDiffVJP, dgrad, dy,
        W, du = nothing, ddu = nothing
    ) where {TS <: SensitivityFunction}
    du === nothing ||
        return _dae_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W, du, ddu)
    (; sensealg) = S
    prob = getprob(S)
    f = unwrapped_f(S.f)

    if p isa SciMLBase.NullParameters
        _p = similar(y, (0,))
    else
        _p = p
    end

    if TS <: Union{CallbackSensitivityFunction, CallbackSensitivityFunctionPSwap}
        if p === nothing || p isa SciMLBase.NullParameters
            tunables, repack = p, identity
        elseif isscimlstructure(p) && !(p isa AbstractArray)
            tunables, repack, _ = canonicalize(Tunable(), p)
        elseif isfunctor(p)
            error(
                "ReverseDiffVJP does not support Functors.jl parameter structs. " *
                    "Use ZygoteVJP() instead, or make `p` a SciMLStructure. See SciMLStructures.jl."
            )
        else
            tunables, repack = p, identity
        end
    else
        (; tunables, repack) = S.diffcache
    end

    if prob isa AbstractNonlinearProblem || prob isa SciMLBase.AbstractOptimizationCache ||
            (
            let u0 = state_values(prob)
                eltype(λ) <: eltype(u0) && t isa eltype(u0)
            end &&
                compile_tape(sensealg.autojacvec)
        )
        tape = S.diffcache.paramjac_config

        ## These other cases happen due to autodiff in stiff ODE solvers
    elseif inplace_sensitivity(S)
        _y = eltype(y) === eltype(λ) ? y : convert.(promote_type(eltype(y), eltype(λ)), y)
        if W === nothing
            if isscimlstructure(_p) && !(_p isa AbstractArray)
                _tunables, _repack, _ = canonicalize(Tunable(), _p)
            else
                _tunables, _repack = _p, identity
            end
            _is_pswap = TS <: CallbackSensitivityFunctionPSwap
            tape = ReverseDiff.GradientTape((_y, _tunables, [t])) do u, p, t
                du1 = _is_pswap ? similar(p, length(p)) : similar(u, size(u))
                du1 .= false
                f(du1, u, _repack(p), first(t))
                return vec(du1)
            end
        else
            _W = eltype(W) === eltype(λ) ? W :
                convert.(promote_type(eltype(W), eltype(λ)), W)
            tape = ReverseDiff.GradientTape((_y, _p, [t], _W)) do u, p, t, Wloc
                du1 = p !== nothing && p !== SciMLBase.NullParameters() ?
                    similar(p, size(u)) : similar(u)
                f(du1, u, p, first(t), Wloc)
                return vec(du1)
            end
        end
    else
        _y = eltype(y) === eltype(λ) ? y : convert.(promote_type(eltype(y), eltype(λ)), y)
        if W === nothing
            if isscimlstructure(_p) && !(_p isa AbstractArray)
                _tunables, _repack, _ = canonicalize(Tunable(), _p)
            else
                _tunables, _repack = _p, identity
            end
            tape = ReverseDiff.GradientTape((_y, _tunables, [t])) do u, p, t
                vec(f(u, _repack(p), first(t)))
            end
        else
            _W = eltype(W) === eltype(λ) ? W :
                convert.(promote_type(eltype(W), eltype(λ)), W)
            tape = ReverseDiff.GradientTape((_y, _p, [t], _W)) do u, p, t, Wloc
                vec(f(u, p, first(t), Wloc))
            end
        end
    end

    _no_time = prob isa AbstractNonlinearProblem || prob isa SciMLBase.AbstractOptimizationCache
    if _no_time
        tu, tp = ReverseDiff.input_hook(tape)
    else
        if W === nothing
            tu, tp, tt = ReverseDiff.input_hook(tape)
        else
            tu, tp, tt, tW = ReverseDiff.input_hook(tape)
        end
    end
    output = ReverseDiff.output_hook(tape)
    ReverseDiff.unseed!(tu) # clear any "leftover" derivatives from previous calls
    ReverseDiff.unseed!(tp)
    if !_no_time
        ReverseDiff.unseed!(tt)
    end
    W !== nothing && ReverseDiff.unseed!(tW)
    ReverseDiff.value!(tu, y)
    p isa SciMLBase.NullParameters || ReverseDiff.value!(tp, tunables)
    if !_no_time
        ReverseDiff.value!(tt, [t])
    end
    W !== nothing && ReverseDiff.value!(tW, W)
    ReverseDiff.forward_pass!(tape)
    ReverseDiff.increment_deriv!(output, λ)
    ReverseDiff.reverse_pass!(tape)
    dλ !== nothing && copyto!(vec(dλ), ReverseDiff.deriv(tu))
    dgrad !== nothing && copyto!(vec(dgrad), ReverseDiff.deriv(tp))
    ReverseDiff.pull_value!(output)
    dy !== nothing && copyto!(vec(dy), ReverseDiff.value(output))
    return
end

const ZYGOTEVJP_NOTHING_MESSAGE = """
`nothing` returned from a Zygote vector-Jacobian product (vjp) calculation.
This indicates that your function `f` is not a function of `p` or `u`, i.e. that
the derivative is constant zero. In many cases this is due to an error in
the model definition, for example accidentally using a global parameter
instead of the one in the model (`f(u,p,t)= _p .* u`).

One common cause of this is using Flux neural networks with implicit parameters,
for example `f(u,p,t) = NN(u)` does not use `p` and therefore will have a zero
derivative. The answer is to use `Flux.destructure` in this case, for example:

```julia
p,re = Flux.destructure(NN)
f(u,p,t) = re(p)(u)
prob = ODEProblem(f,u0,tspan,p)
```

Note that restructuring outside of `f`, i.e. `reNN = re(p); f(u,p,t) = reNN(u)` will
also trigger a zero gradient. The `p` must be used inside of `f`, not globally outside.

If this zero gradient with respect to `u` or `p` is intended, then one can set
`ZygoteVJP(allow_nothing=true)` to override this error message, for example:

```julia
solve(prob,alg,sensealg=InterpolatingAdjoint(autojacvec=ZygoteVJP(allow_nothing=true)))
```
"""

struct ZygoteVJPNothingError <: Exception end

function Base.showerror(io::IO, e::ZygoteVJPNothingError)
    return print(io, ZYGOTEVJP_NOTHING_MESSAGE)
end

function _vecjacobian!(
        dλ, y, λ, p, t, S::TS, isautojacvec::ZygoteVJP, dgrad, dy,
        W, du = nothing, ddu = nothing
    ) where {TS <: SensitivityFunction}
    du === nothing ||
        return _dae_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W, du, ddu)
    (; sensealg) = S
    prob = getprob(S)
    f = unwrapped_f(S.f)

    if TS <: Union{CallbackSensitivityFunction, CallbackSensitivityFunctionPSwap}
        _needs_repack = !(p === nothing || p isa SciMLBase.NullParameters) &&
            ((isscimlstructure(p) && !(p isa AbstractArray)) || isfunctor(p))
        if _needs_repack
            if isscimlstructure(p) && !(p isa AbstractArray)
                tunables, repack, _ = canonicalize(Tunable(), p)
            else
                tunables, repack = Functors.functor(p)
            end
        else
            tunables, repack = p, identity
        end
    else
        (; tunables, repack) = S.diffcache
    end

    if inplace_sensitivity(S)
        if W === nothing
            _dy, back = Zygote.pullback(y, tunables) do u, tunables
                out_ = Zygote.Buffer(similar(u))
                f(out_, u, repack(tunables), t)
                vec(copy(out_))
            end
        else
            _dy, back = Zygote.pullback(y, tunables) do u, tunables
                out_ = Zygote.Buffer(similar(u))
                f(out_, u, repack(tunables), t, W)
                vec(copy(out_))
            end
        end

        # Grab values from `_dy` before `back` in case mutated
        dy !== nothing && recursive_copyto!(dy, _dy)

        tmp1, tmp2 = back(λ)
        dλ !== nothing && recursive_copyto!(dλ, tmp1)
        if dgrad !== nothing
            if tmp2 === nothing && !sensealg.autojacvec.allow_nothing
                throw(ZygoteVJPNothingError())
            else
                !isempty(dgrad) && recursive_copyto!(dgrad, tmp2)
            end
        end
    else
        if W === nothing
            _dy, back = Zygote.pullback(y, tunables) do u, tunables
                vec(f(u, repack(tunables), t))
            end
        else
            _dy, back = Zygote.pullback(y, tunables) do u, tunables
                vec(f(u, repack(tunables), t, W))
            end
        end

        # Grab values from `_dy` before `back` in case mutated
        dy !== nothing && recursive_copyto!(dy, _dy)

        tmp1, tmp2 = back(λ)
        if tmp1 === nothing && !sensealg.autojacvec.allow_nothing
            throw(ZygoteVJPNothingError())
        elseif tmp1 !== nothing
            dλ !== nothing && recursive_copyto!(dλ, tmp1)
        end

        if dgrad !== nothing
            if tmp2 === nothing && !sensealg.autojacvec.allow_nothing
                throw(ZygoteVJPNothingError())
            elseif tmp2 !== nothing
                !isempty(dgrad) && recursive_copyto!(dgrad, tmp2)
            end
        end
    end
    return
end

function _vecjacobian(
        y, λ, p, t, S::TS, isautojacvec::ZygoteVJP, dgrad, dy,
        W
    ) where {TS <: SensitivityFunction}
    (; sensealg) = S
    prob = getprob(S)
    f = unwrapped_f(S.f)

    # Only differentiate with respect to `p` when the caller actually wants the
    # parameter gradient; the Gauss/Quadrature adjoint rhs calls this with
    # `dgrad === nothing` on every solver stage.
    if dgrad === nothing
        if W === nothing
            _dy, back = Zygote.pullback(u -> vec(f(u, p, t)), y)
        else
            _dy, back = Zygote.pullback(u -> vec(f(u, p, t, W)), y)
        end
    else
        if W === nothing
            _dy, back = Zygote.pullback((u, p) -> vec(f(u, p, t)), y, p)
        else
            _dy, back = Zygote.pullback((u, p) -> vec(f(u, p, t, W)), y, p)
        end
    end

    # Grab values from `_dy` before `back` in case mutated
    dy !== nothing && recursive_copyto!(dy, _dy)

    tmp = back(λ)
    tmp1 = tmp[1]
    if tmp1 === nothing && !sensealg.autojacvec.allow_nothing
        throw(ZygoteVJPNothingError())
    elseif tmp1 !== nothing
        dλ = vec(tmp1)
    end

    if dgrad !== nothing
        tmp2 = tmp[2]
        if tmp2 === nothing && !sensealg.autojacvec.allow_nothing
            throw(ZygoteVJPNothingError())
        elseif tmp2 !== nothing
            recursive_copyto!(dgrad, tmp2)
        end
    end
    return dy, dλ, dgrad
end

@inline _enzyme_vec(x) = vec(x)
@inline _enzyme_vec(x::Number) = x
# Real inner product `Re(⟨λ, v⟩)` matches Zygote's Wirtinger convention for
# complex states/parameters and returns a real scalar so Enzyme reverse mode
# does not reject active complex returns.
@inline _enzyme_dot(λ, v) = real(dot(_enzyme_vec(λ), _enzyme_vec(v)))

@inline _dual_val(x::Number) = ForwardDiff.value(x)
@inline _dual_val(x) = map(ForwardDiff.value, x)
@inline _dual_part(x::Number, k::Int) = ForwardDiff.partials(x, k)
@inline _dual_part(x, k::Int) = map(e -> ForwardDiff.partials(e, k), x)

@inline _has_dual(x) = x isa ForwardDiff.Dual || (x isa AbstractArray && eltype(x) <: ForwardDiff.Dual)
@inline function _dual_type(λ, y, t, p)
    eltype(λ) <: ForwardDiff.Dual && return eltype(λ)
    eltype(y) <: ForwardDiff.Dual && return eltype(y)
    t isa ForwardDiff.Dual && return typeof(t)
    return eltype(p)
end

@inline function _rebuild_dual(::Type{ForwardDiff.Dual{Tag, V, N}}, x0::Number, xp::Tuple) where {Tag, V, N}
    return ForwardDiff.Dual{Tag}(x0, ForwardDiff.Partials(ntuple(k -> xp[k], Val(N))))
end
@inline function _rebuild_dual(::Type{ForwardDiff.Dual{Tag, V, N}}, x0::AbstractArray, xp::Tuple) where {Tag, V, N}
    return broadcast((v, ps...) -> ForwardDiff.Dual{Tag}(v, ForwardDiff.Partials(ps)), x0, xp...)
end

@inline _rebuild_dual(::Type{<:ForwardDiff.Dual}, x0, ::Nothing) = x0

@inline function _enzyme_dual_components(x, ::Val{N}, preserve_plain) where {N}
    if _has_dual(x)
        return _dual_val(x), ntuple(k -> _dual_part(x, k), Val(N))
    elseif preserve_plain
        return x, nothing
    end
    x0 = _dual_val(x)
    return x0, ntuple(_ -> zero(x0), Val(N))
end

struct _EnzymeInplaceRHS{F}
    f::F
end
function (rhs::_EnzymeInplaceRHS)(u, p, t)
    out = similar(u, promote_type(eltype(u), typeof(t)))
    rhs.f(out, u, p, t)
    return out
end

# Promote real array parameters to `D` so sparse `mul!` with dual states stays
# homogeneously typed; avoids an Enzyme.jl 0.13 reverse-rule error on mixed
# `SparseMatrixCSC{Float64}` and `Vector{Dual}` products.
@inline _promote_dual_p(::Type{D}, p::AbstractArray{<:ForwardDiff.Dual}) where {D <: ForwardDiff.Dual} = p
@inline _promote_dual_p(::Type{D}, p::AbstractArray{<:Real}) where {D <: ForwardDiff.Dual} = map(D, p)
@inline _promote_dual_p(::Type{D}, p) where {D <: ForwardDiff.Dual} = p
function _enzyme_mixed_dual_dot_val(f, u0, up, p, t0, tp, λ0, λp, ::Type{D}) where {D}
    u = _rebuild_dual(D, u0, up)
    t = _rebuild_dual(D, t0, tp)
    λ = _rebuild_dual(D, λ0, λp)
    pd = f isa _EnzymeInplaceRHS ? p : _promote_dual_p(D, p)
    return ForwardDiff.value(_enzyme_dot(λ, f(u, pd, t)))
end
function _enzyme_mixed_dual_dot_val(f, u0, up, p, t0, tp, λ0, λp, ::Type{D}, W) where {D}
    u = _rebuild_dual(D, u0, up)
    t = _rebuild_dual(D, t0, tp)
    λ = _rebuild_dual(D, λ0, λp)
    pd = _promote_dual_p(D, p)
    return ForwardDiff.value(_enzyme_dot(λ, f(u, pd, t, W)))
end
function _enzyme_mixed_dual_dot_part(f, u0, up, p, t0, tp, λ0, λp, ::Type{D}, k::Int) where {D}
    u = _rebuild_dual(D, u0, up)
    t = _rebuild_dual(D, t0, tp)
    λ = _rebuild_dual(D, λ0, λp)
    pd = f isa _EnzymeInplaceRHS ? p : _promote_dual_p(D, p)
    return ForwardDiff.partials(_enzyme_dot(λ, f(u, pd, t)), k)
end
function _enzyme_mixed_dual_dot_part(f, u0, up, p, t0, tp, λ0, λp, ::Type{D}, k::Int, W) where {D}
    u = _rebuild_dual(D, u0, up)
    t = _rebuild_dual(D, t0, tp)
    λ = _rebuild_dual(D, λ0, λp)
    pd = _promote_dual_p(D, p)
    return ForwardDiff.partials(_enzyme_dot(λ, f(u, pd, t, W)), k)
end

@inline function _check_enzyme_dual(::Type{ForwardDiff.Dual{Tag, V, N}}, ::Type{ForwardDiff.Dual{Other, W, M}}) where {Tag, V, N, Other, W, M}
    (Tag === Other && N == M && !(W <: ForwardDiff.Dual)) ||
        throw(ArgumentError(lazy"EnzymeVJP mixed partials require matching tags and widths and a single ForwardDiff layer."))
    return nothing
end
@inline _check_enzyme_dual(::Type, ::Type) = nothing

@inline function _use_enzyme_mixed_dual_oop(y, p, t, S)
    return p isa AbstractArray{<:ForwardDiff.Dual} ? S isa ODEInterpolatingAdjointSensitivityFunction : _has_dual(y) || _has_dual(t)
end

@inline _enzyme_derivs(result) = result isa NamedTuple ? result.derivs : result

_enzyme_mixed_dual_buffers!(args...) = false

function _enzyme_mixed_dual_buffers!(
        dλ::AbstractVector{D}, y::Vector{D}, λ::AbstractVector{L}, p::Vector{V}, t::D,
        S, rhs::_EnzymeInplaceRHS, mode,
        dgrad::AbstractVector{D}, ::Nothing, ::Nothing
    ) where {Tag, V <: Union{Float32, Float64}, D <: ForwardDiff.Dual{Tag, V, 1}, L <: Union{V, D}}
    S isa ODEInterpolatingAdjointSensitivityFunction || return false
    u = S.y
    S.prob isa ODEProblem && u isa Vector{V} && axes(dλ) == axes(λ) == axes(y) == axes(u) &&
        axes(dgrad) == axes(p) && Base.issingletontype(typeof(rhs.f)) || return false
    state_cache, dp, output_cache, seed_cache, input_cache = S.diffcache.paramjac_config
    state_cache isa LazyBufferCache && dp isa Vector{V} && dp !== p && axes(dp) == axes(p) ||
        return false

    # Dual scratch holds the Enzyme inputs and shadows. Save the value VJP in
    # real scratch until both passes have consumed the original seed.
    input = get_tmp(input_cache, y)
    output = get_tmp(output_cache, y)
    dx = get_tmp(state_cache, y)
    seed = get_tmp(seed_cache, y)
    dx0 = get_tmp(state_cache, u)
    dp0 = get_tmp(output_cache, p)
    f = Enzyme.Const(SciMLBase.Void(rhs.f))
    fill!(dx, zero(D))
    fill!(dp, zero(V))
    copyto!(input, y)
    seed .= D.(ForwardDiff.value.(λ))
    Enzyme.autodiff(
        mode, f, Enzyme.Const, Enzyme.Duplicated(output, seed),
        Enzyme.Duplicated(input, dx), Enzyme.Duplicated(p, dp), Enzyme.Const(t)
    )
    dx0 .= ForwardDiff.value.(dx)
    copyto!(dp0, dp)

    # The partial of the scalar pairing weights the RHS value by the seed
    # partial, and the RHS partial by the seed value.
    fill!(dx, zero(D))
    fill!(dp, zero(V))
    copyto!(input, y)
    seed .= ForwardDiff.Dual{Tag}.(ForwardDiff.partials.(λ, 1), ForwardDiff.value.(λ))
    Enzyme.autodiff(
        mode, f, Enzyme.Const, Enzyme.Duplicated(output, seed),
        Enzyme.Duplicated(input, dx), Enzyme.Duplicated(p, dp), Enzyme.Const(t)
    )
    dλ .= ForwardDiff.Dual{Tag}.(dx0, ForwardDiff.value.(dx))
    dgrad .= ForwardDiff.Dual{Tag}.(dp0, dp)
    return true
end

function _enzyme_mixed_dual_vecjacobian!(
        dλ, y, λ, p, t, S, isautojacvec::EnzymeVJP, dgrad, dy, W
    )
    D = _dual_type(λ, y, t, p)
    for T in (eltype(λ), eltype(y), typeof(t), typeof(p) <: AbstractArray ? eltype(p) : typeof(p))
        _check_enzyme_dual(D, T)
    end
    N = ForwardDiff.npartials(D)
    f_oop, f_arg = if inplace_sensitivity(S)
        rhs = _EnzymeInplaceRHS(enzyme_rhs(S.f))
        rhs, rhs
    else
        f = unwrapped_f(S.f)
        f, Enzyme.Const(f)
    end
    enzyme_mode = isautojacvec.mode
    if _enzyme_mixed_dual_buffers!(dλ, y, λ, p, t, S, f_oop, enzyme_mode, dgrad, dy, W)
        return dλ
    end
    dual_p = p isa AbstractArray{<:ForwardDiff.Dual}
    # The dual-parameter path must preserve the RHS dispatch of plain inputs.
    y0, yp = _enzyme_dual_components(y, Val(N), dual_p)
    t0, tp = _enzyme_dual_components(t, Val(N), dual_p)
    λ0, λp = _enzyme_dual_components(λ, Val(N), false)
    has_p = !(p === nothing || p isa SciMLBase.NullParameters)
    need_p = dgrad !== nothing && has_p
    _p_arg = need_p ? p : Enzyme.Const(p)
    result = if W === nothing
        Enzyme.gradient(
            enzyme_mode, _enzyme_mixed_dual_dot_val, f_arg,
            y0, Enzyme.Const(yp), _p_arg,
            Enzyme.Const(t0), Enzyme.Const(tp),
            Enzyme.Const(λ0), Enzyme.Const(λp), Enzyme.Const(D)
        )
    else
        Enzyme.gradient(
            enzyme_mode, _enzyme_mixed_dual_dot_val, f_arg,
            y0, Enzyme.Const(yp), _p_arg,
            Enzyme.Const(t0), Enzyme.Const(tp),
            Enzyme.Const(λ0), Enzyme.Const(λp), Enzyme.Const(D), Enzyme.Const(W)
        )
    end
    res0 = _enzyme_derivs(result)
    dλ0 = _enzyme_vec(res0[2])
    # Enzyme returns a fieldwise gradient for dual parameters. The algebraic
    # VJP differentiates each output coefficient with respect to parameter values.
    parameter_value = dual_p ? _dual_val : identity
    dgrad0 = need_p ? parameter_value(res0[4]) : nothing
    resks = ntuple(Val(N)) do k
        partial = if W === nothing
            Enzyme.gradient(
                enzyme_mode, _enzyme_mixed_dual_dot_part, f_arg,
                y0, Enzyme.Const(yp), _p_arg,
                Enzyme.Const(t0), Enzyme.Const(tp),
                Enzyme.Const(λ0), Enzyme.Const(λp), Enzyme.Const(D), Enzyme.Const(k)
            )
        else
            Enzyme.gradient(
                enzyme_mode, _enzyme_mixed_dual_dot_part, f_arg,
                y0, Enzyme.Const(yp), _p_arg,
                Enzyme.Const(t0), Enzyme.Const(tp),
                Enzyme.Const(λ0), Enzyme.Const(λp), Enzyme.Const(D), Enzyme.Const(k), Enzyme.Const(W)
            )
        end
        return _enzyme_derivs(partial)
    end
    dλp = ntuple(k -> _enzyme_vec(resks[k][2]), Val(N))
    if dλ !== nothing
        if eltype(dλ) <: ForwardDiff.Dual
            _pack_dual_into!(dλ, dλ0, dλp)
        else
            recursive_copyto!(dλ, dλ0)
        end
    end
    if need_p
        if eltype(dgrad) <: ForwardDiff.Dual
            _pack_dual_into!(dgrad, dgrad0, ntuple(k -> parameter_value(resks[k][4]), Val(N)))
        else
            recursive_copyto!(dgrad, dgrad0)
        end
    end
    if dy !== nothing
        out_ = W === nothing ? f_oop(y, p, t) : f_oop(y, p, t, W)
        recursive_copyto!(dy, _enzyme_vec(out_))
    end
    dλ === nothing || return dλ
    return _pack_dual_new(_has_dual(p) ? promote_type(D, eltype(dλ0)) : D, dλ0, dλp)
end

function _pack_dual_into!(dest::AbstractArray{ForwardDiff.Dual{Tag, V, N}}, v0, vp) where {Tag, V, N}
    @inbounds for i in eachindex(dest)
        dest[i] = ForwardDiff.Dual{Tag}(v0[i], ForwardDiff.Partials(ntuple(k -> vp[k][i], Val(N))))
    end
    return dest
end
function _pack_dual_new(::Type{ForwardDiff.Dual{Tag, V, N}}, v0, vp) where {Tag, V, N}
    if v0 isa Number
        return ForwardDiff.Dual{Tag}(v0, ForwardDiff.Partials(ntuple(k -> vp[k], Val(N))))
    end
    dest = similar(v0, ForwardDiff.Dual{Tag, V, N})
    return _pack_dual_into!(dest, v0, vp)
end

function _enzyme_dual_vecjacobian!(
        dλ, y, λ, p, t, S, isautojacvec::EnzymeVJP, dgrad, dy, W, du = nothing, ddu = nothing
    )
    D = eltype(λ)
    N = ForwardDiff.npartials(D)
    λ0 = _dual_val(λ)
    λp = ntuple(k -> _dual_part(λ, k), Val(N))
    dλ0 = dλ === nothing ? nothing : _dual_val(dλ)
    dλp = dλ === nothing ? nothing : ntuple(_ -> similar(dλ0), Val(N))
    dgrad_dual = dgrad !== nothing && eltype(dgrad) <: ForwardDiff.Dual
    dgrad0 = dgrad === nothing ? nothing : (dgrad_dual ? _dual_val(dgrad) : dgrad)
    dgradp = dgrad_dual ? ntuple(_ -> similar(dgrad0), Val(N)) : nothing
    ddu_dual = ddu !== nothing && eltype(ddu) <: ForwardDiff.Dual
    ddu0 = ddu === nothing ? nothing : (ddu_dual ? _dual_val(ddu) : ddu)
    ddup = ddu_dual ? ntuple(_ -> similar(ddu0), Val(N)) : nothing
    if du === nothing
        _vecjacobian!(dλ0, y, λ0, p, t, S, isautojacvec, dgrad0, dy, W)
        for k in 1:N
            _vecjacobian!(
                dλp === nothing ? nothing : dλp[k], y, λp[k], p, t, S, isautojacvec,
                dgradp === nothing ? nothing : dgradp[k], nothing, W
            )
        end
    else
        _dae_vecjacobian!(dλ0, y, λ0, p, t, S, isautojacvec, dgrad0, dy, W, du, ddu0)
        for k in 1:N
            _dae_vecjacobian!(
                dλp === nothing ? nothing : dλp[k], y, λp[k], p, t, S, isautojacvec,
                dgradp === nothing ? nothing : dgradp[k], nothing, W, du,
                ddup === nothing ? nothing : ddup[k]
            )
        end
    end
    dλ !== nothing && _pack_dual_into!(dλ, dλ0, dλp)
    dgrad_dual && _pack_dual_into!(dgrad, dgrad0, dgradp)
    ddu_dual && _pack_dual_into!(ddu, ddu0, ddup)
    return nothing
end

# `Re(⟨λ, f(u, p, t)⟩)`, differentiated by Enzyme with respect to `u` and `p` while
# holding `f`, `t`, `λ` (and `W`) constant. Kept as top-level methods so the
# out-of-place EnzymeVJP path can call `Enzyme.gradient` without a capturing
# closure.
_enzyme_vecjac_dot(f, u, p, t, λ) = _enzyme_dot(λ, f(u, p, t))
_enzyme_vecjac_dot(f, u, p, t, λ, W) = _enzyme_dot(λ, f(u, p, t, W))

function _vecjacobian(
        y, λ, p, t, S::TS, isautojacvec::EnzymeVJP, dgrad, dy,
        W
    ) where {TS <: SensitivityFunction}
    if _use_enzyme_mixed_dual_oop(y, p, t, S)
        dλ_new = _enzyme_mixed_dual_vecjacobian!(nothing, y, λ, p, t, S, isautojacvec, dgrad, dy, W)
        return dy, dλ_new, dgrad
    end
    if eltype(λ) <: ForwardDiff.Dual &&
            !(eltype(y) <: ForwardDiff.Dual) &&
            !(p isa AbstractArray && eltype(p) <: ForwardDiff.Dual) &&
            !(t isa ForwardDiff.Dual)
        D = eltype(λ)
        N = ForwardDiff.npartials(D)
        λ0 = _dual_val(λ)
        λp = ntuple(k -> _dual_part(λ, k), Val(N))
        dgrad_dual = dgrad !== nothing && eltype(dgrad) <: ForwardDiff.Dual
        dgrad0 = dgrad === nothing ? nothing : (dgrad_dual ? _dual_val(dgrad) : dgrad)
        dgradp = dgrad_dual ? ntuple(_ -> similar(dgrad0), Val(N)) : nothing
        _, dλ0, _ = _vecjacobian(y, λ0, p, t, S, isautojacvec, dgrad0, dy, W)
        dλp = ntuple(
            k -> _vecjacobian(
                y, λp[k], p, t, S, isautojacvec,
                dgradp === nothing ? nothing : dgradp[k], nothing, W
            )[2],
            Val(N)
        )
        dλ = _pack_dual_new(D, dλ0, dλp)
        dgrad_dual && _pack_dual_into!(dgrad, dgrad0, dgradp)
        return dy, dλ, dgrad
    end
    prob = getprob(S)
    f = unwrapped_f(S.f)

    # Out-of-place EnzymeVJP. The state may be immutable (e.g. a
    # `StaticArrays.SVector`) or complex/scalar, so the in-place `Duplicated`-mutation
    # path used by the in-place `_vecjacobian!` does not apply. Form the vjp as the
    # reverse-mode gradient of `Re(⟨λ, f(u, p, t)⟩)` with respect to `(u, p)`.
    enzyme_mode = isautojacvec.mode
    has_p = !(p === nothing || p isa SciMLBase.NullParameters)
    # Only differentiate with respect to `p` when the caller actually wants the
    # parameter gradient; the Gauss/Quadrature adjoint rhs calls this with
    # `dgrad === nothing` on every solver stage.
    _p = (dgrad === nothing || !has_p) ? Enzyme.Const(p) : p
    if W === nothing
        res = Enzyme.gradient(
            enzyme_mode, _enzyme_vecjac_dot, Enzyme.Const(f), y, _p,
            Enzyme.Const(t), Enzyme.Const(λ)
        )
        dy !== nothing && recursive_copyto!(dy, _enzyme_vec(f(y, p, t)))
    else
        res = Enzyme.gradient(
            enzyme_mode, _enzyme_vecjac_dot, Enzyme.Const(f), y, _p,
            Enzyme.Const(t), Enzyme.Const(λ), Enzyme.Const(W)
        )
        dy !== nothing && recursive_copyto!(dy, _enzyme_vec(f(y, p, t, W)))
    end

    dλ = _enzyme_vec(res[2])
    dgrad !== nothing && has_p && recursive_copyto!(dgrad, res[3])
    return dy, dλ, dgrad
end

function gclosure1(f, du, u, p, t)
    Base.copyto!(du, f(u, p, t))
    return nothing
end

function gclosure2(f, du, u, p, t, W)
    Base.copyto!(du, f(u, p, t, W))
    return nothing
end

function _vecjacobian!(
        dλ, y, λ, p, t, S::TS, isautojacvec::EnzymeVJP, dgrad, dy,
        W, du = nothing, ddu = nothing
    ) where {TS <: SensitivityFunction}
    du === nothing ||
        return _dae_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W, du, ddu)
    if !inplace_sensitivity(S) && _use_enzyme_mixed_dual_oop(y, p, t, S)
        _enzyme_mixed_dual_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W)
        return nothing
    end
    if S isa ODEInterpolatingAdjointSensitivityFunction && inplace_sensitivity(S) &&
            t isa ForwardDiff.Dual && !(ForwardDiff.value(t) isa ForwardDiff.Dual) && W === nothing &&
            dgrad isa AbstractArray{<:ForwardDiff.Dual} && p isa AbstractArray{<:AbstractFloat}
        # The plain Enzyme pullback accumulates into a primal parameter shadow.
        # Differentiate the scalar pairing's partials to retain the time direction.
        _enzyme_mixed_dual_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W)
        return nothing
    end
    if eltype(λ) <: ForwardDiff.Dual &&
            !(eltype(y) <: ForwardDiff.Dual) &&
            !(p isa AbstractArray && eltype(p) <: ForwardDiff.Dual) &&
            !(t isa ForwardDiff.Dual)
        return _enzyme_dual_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W)
    end
    (; sensealg) = S
    # the bare rhs, matching the shadow built in `adjointdiffcache` (see `enzyme_rhs`);
    # `enzyme_rhs` unwraps itself, so no per-call container rebuild here
    f = enzyme_rhs(S.f)

    prob = getprob(S)

    if TS <: Union{CallbackSensitivityFunction, CallbackSensitivityFunctionPSwap}
        _p = p
        if _p === nothing || _p isa SciMLBase.NullParameters
            tunables, repack, trivial_repack = _p, identity, true
        elseif isscimlstructure(_p) && !(_p isa AbstractArray)
            tunables, repack, aliases = canonicalize(Tunable(), _p)
            trivial_repack = aliases && _p isa AbstractVector
        elseif isfunctor(_p)
            tunables, repack = Functors.functor(_p)
            trivial_repack = false
        else
            tunables, repack, trivial_repack = _p, identity, true
        end
    else
        _p = parameter_values(prob)
        (; tunables, repack) = S.diffcache
        trivial_repack = _p === nothing || _p isa SciMLBase.NullParameters ||
            (_p isa AbstractVector)
    end

    # `OptimizationAdjointSensitivityFunction` captures mutable caches inside its
    # callable (`OptimizationEnzymeExt`), so it uses the `Duplicated(f, shadow)`
    # `gclosure` path below rather than `Enzyme.Const(f_oop)` in `Enzyme.gradient`.
    if !inplace_sensitivity(S) && !(TS <: OptimizationAdjointSensitivityFunction)
        f_oop = unwrapped_f(S.f)
        enzyme_mode = isautojacvec.mode
        has_p = !(p === nothing || p isa SciMLBase.NullParameters)
        need_p = dgrad !== nothing && has_p
        oop_direct_p = !has_p || p isa AbstractArray
        y_arg = dλ === nothing ? Enzyme.Const(y) : y
        if !need_p
            if dλ !== nothing
                res = if W === nothing
                    Enzyme.gradient(
                        enzyme_mode, _enzyme_vecjac_dot, Enzyme.Const(f_oop), y_arg,
                        Enzyme.Const(p), Enzyme.Const(t), Enzyme.Const(λ)
                    )
                else
                    Enzyme.gradient(
                        enzyme_mode, _enzyme_vecjac_dot, Enzyme.Const(f_oop), y_arg,
                        Enzyme.Const(p), Enzyme.Const(t), Enzyme.Const(λ), Enzyme.Const(W)
                    )
                end
                recursive_copyto!(dλ, _enzyme_vec(res[2]))
            end
        elseif oop_direct_p
            res = if W === nothing
                Enzyme.gradient(
                    enzyme_mode, _enzyme_vecjac_dot, Enzyme.Const(f_oop), y_arg,
                    p, Enzyme.Const(t), Enzyme.Const(λ)
                )
            else
                Enzyme.gradient(
                    enzyme_mode, _enzyme_vecjac_dot, Enzyme.Const(f_oop), y_arg,
                    p, Enzyme.Const(t), Enzyme.Const(λ), Enzyme.Const(W)
                )
            end
            dλ !== nothing && recursive_copyto!(dλ, _enzyme_vec(res[2]))
            recursive_copyto!(dgrad, res[3])
        else
            if dλ !== nothing
                res_u = if W === nothing
                    Enzyme.gradient(
                        enzyme_mode, _enzyme_vecjac_dot, Enzyme.Const(f_oop), y,
                        Enzyme.Const(p), Enzyme.Const(t), Enzyme.Const(λ)
                    )
                else
                    Enzyme.gradient(
                        enzyme_mode, _enzyme_vecjac_dot, Enzyme.Const(f_oop), y,
                        Enzyme.Const(p), Enzyme.Const(t), Enzyme.Const(λ), Enzyme.Const(W)
                    )
                end
                recursive_copyto!(dλ, _enzyme_vec(res_u[2]))
            end
            res_p = if W === nothing
                Enzyme.gradient(
                    enzyme_mode, _enzyme_vecpjac_dot, Enzyme.Const(f_oop),
                    Enzyme.Const(repack), Enzyme.Const(y), tunables,
                    Enzyme.Const(t), Enzyme.Const(λ)
                )
            else
                Enzyme.gradient(
                    enzyme_mode, _enzyme_vecpjac_dot, Enzyme.Const(f_oop),
                    Enzyme.Const(repack), Enzyme.Const(y), tunables,
                    Enzyme.Const(t), Enzyme.Const(λ), Enzyme.Const(W)
                )
            end
            recursive_copyto!(dgrad, res_p[4])
        end
        if dy !== nothing
            out_ = W === nothing ? f_oop(y, p, t) : f_oop(y, p, t, W)
            recursive_copyto!(dy, _enzyme_vec(out_))
        end
        return nothing
    end

    _tmp1, tmp2, _tmp3, _tmp4, _tmp5, _tmp6, _cached_shadow = S.diffcache.paramjac_config

    if _tmp1 isa LazyBufferCache
        # Use a template that combines y's wrapper type (e.g., ComponentArray) with
        # dλ's element type (e.g., Float64 or ForwardDiff.Dual). This ensures the
        # LazyBufferCache creates buffers with the correct wrapper type for the user's
        # ODE function while supporting ForwardDiff Dual element types.
        _cache_tmpl = eltype(dλ) === eltype(y) ? y : similar(y, eltype(dλ))
        tmp1 = get_tmp(_tmp1, _cache_tmpl)
        tmp3 = get_tmp(_tmp3, _cache_tmpl)
        tmp4 = get_tmp(_tmp4, _cache_tmpl)
        ytmp = get_tmp(_tmp5, _cache_tmpl)
    else
        tmp1 = _tmp1
        tmp3 = _tmp3
        tmp4 = _tmp4
        ytmp = _tmp5
    end

    Enzyme.remake_zero!(tmp1; deduplicate = Val(false)) # should be removed for dλ
    vec(ytmp) .= vec(y)

    # When the caller does not request a parameter gradient (`dgrad === nothing`,
    # as in the Gauss/Quadrature adjoint rhs on every solver stage), mark `p`
    # `Const` so Enzyme skips the parameter-gradient accumulation entirely,
    # matching the out-of-place wrapper above. This is only sound when the mode
    # has runtime activity: under static activity analysis, an rhs that stores
    # `p`-derived array references into active computation (e.g. a Lux layer
    # reshaping a `ComponentArray`'s weights) raises `EnzymeRuntimeActivityError`
    # — or worse, silently drops gradient terms — once `p` is `Const`. So the
    # demotion is gated on runtime activity (already enabled on the automatically
    # selected `EnzymeVJP`) rather than forcing runtime activity
    # on, which measurably slows small right-hand sides.
    _skip_p_grad = dgrad === nothing &&
        Enzyme.runtime_activity(isautojacvec.mode)
    _shadow_p = nothing
    dup = if !_skip_p_grad && !(tmp2 isa SciMLBase.NullParameters)
        # tmp2 .= 0
        Enzyme.remake_zero!(tmp2; deduplicate = Val(false))
        if _cached_shadow isa EnzymeViewPrimalBuffer
            # p is a view-backed array (e.g. ComponentArray with SubArray data).
            # The shadow tmp2 = zero(tunables) is a dense array of a different
            # concrete type. Use the pre-allocated dense primal buffer, updating it
            # with the current p values, so that primal and shadow types match.
            copyto!(_cached_shadow.buf, p)
            _sp = tmp2
            _shadow_p = _sp
            Enzyme.Duplicated(_cached_shadow.buf, _sp)
        elseif _cached_shadow !== nothing
            Enzyme.remake_zero!(_cached_shadow; deduplicate = Val(false))
            _sp = _cached_shadow
            _shadow_p = _sp
            Enzyme.Duplicated(p, _sp)
        else
            _sp = trivial_repack ? tmp2 : repack(tmp2)
            _shadow_p = _sp
            Enzyme.Duplicated(p, _sp)
        end
    else
        Enzyme.Const(p)
    end
    #end

    #if dy !== nothing
    #      tmp3 = dy
    #else
    Enzyme.remake_zero!(tmp3; deduplicate = Val(false))
    #end

    vec(tmp4) .= vec(λ)
    enzyme_mode = isautojacvec.mode

    if inplace_sensitivity(S)
        vf = SciMLBase.Void(f)
        # `make_zero` hands the primal itself back when the function carries no
        # differentiable state (a singleton, or e.g. an MTK generated-function
        # wrapper once the `ODEFunction` container is peeled off by `enzyme_rhs`).
        # Enzyme then needs no shadow at all, so pass the function `Const` and skip
        # the per-call `remake_zero!`; only genuinely stateful closures pay for it.
        fdup = if _tmp6 === vf || Base.issingletontype(typeof(vf))
            Enzyme.Const(vf)
        else
            Enzyme.remake_zero!(_tmp6; deduplicate = Val(false))
            Enzyme.Duplicated(vf, _tmp6)
        end

        if W === nothing
            Enzyme.autodiff(
                enzyme_mode, fdup,
                Enzyme.Const, Enzyme.Duplicated(tmp3, tmp4),
                Enzyme.Duplicated(ytmp, tmp1),
                dup,
                Enzyme.Const(t)
            )
        else
            Enzyme.autodiff(
                enzyme_mode, fdup,
                Enzyme.Const, Enzyme.Duplicated(tmp3, tmp4),
                Enzyme.Duplicated(ytmp, tmp1),
                dup,
                Enzyme.Const(t), Enzyme.Const(W)
            )
        end
        dλ !== nothing && recursive_copyto!(dλ, tmp1)
        if dgrad !== nothing && !(tmp2 isa SciMLBase.NullParameters)
            if !trivial_repack && _shadow_p !== nothing
                grad_tunables, _, _ = canonicalize(Tunable(), _shadow_p)
                recursive_copyto!(dgrad, grad_tunables)
            else
                recursive_copyto!(dgrad, tmp2)
            end
        end
        dy !== nothing && recursive_copyto!(dy, tmp3)
    else
        # Out-of-place. Reuse the shadow cached in `adjointdiffcache` when it was
        # built for this very function (both sides go through `enzyme_rhs`), else
        # fall back to a fresh `make_zero`. A function without differentiable
        # state — a ghost/singleton, or one for which `make_zero` hands back the
        # primal (e.g. a bare MTK rhs once the container is peeled) — must be
        # passed `Const`: Enzyme rejects `Duplicated` for ghost types.
        shadow = if _tmp6 !== f && typeof(_tmp6) === typeof(f)
            Enzyme.remake_zero!(_tmp6; deduplicate = Val(false))
            _tmp6
        else
            Enzyme.make_zero(f)
        end
        fdup = if shadow === f || Base.issingletontype(typeof(f))
            Enzyme.Const(f)
        else
            Enzyme.Duplicated(f, shadow)
        end
        if W === nothing
            Enzyme.autodiff(
                enzyme_mode, Enzyme.Const(gclosure1), Enzyme.Const,
                fdup,
                Enzyme.Duplicated(tmp3, tmp4),
                Enzyme.Duplicated(ytmp, tmp1),
                dup, Enzyme.Const(t)
            )
        else
            Enzyme.autodiff(
                enzyme_mode, Enzyme.Const(gclosure2), Enzyme.Const,
                fdup,
                Enzyme.Duplicated(tmp3, tmp4),
                Enzyme.Duplicated(ytmp, tmp1),
                dup, Enzyme.Const(t), Enzyme.Const(W)
            )
        end
        if dy !== nothing
            out_ = if W === nothing
                f(y, p, t)
            else
                f(y, p, t, W)
            end
            recursive_copyto!(dy, out_)
        end
        dλ !== nothing && recursive_copyto!(dλ, tmp1)
        if dgrad !== nothing && !(tmp2 isa SciMLBase.NullParameters)
            if !trivial_repack && _shadow_p !== nothing
                grad_tunables, _, _ = canonicalize(Tunable(), _shadow_p)
                recursive_copyto!(dgrad, grad_tunables)
            else
                recursive_copyto!(dgrad, tmp2)
            end
        end
        dy !== nothing && recursive_copyto!(dy, tmp3)
    end
    return
end

# ---------------------------------------------------------------------------
# Fully implicit DAE residual vjps: F(du, u, p, t) with the vjps with respect to
# `du`, `u`, and `p` computed in a single reverse pass. `du` is the derivative
# evaluation point (from the forward solution's derivative interpolation) and
# `ddu` receives `(∂F/∂(du))'λ`.
# ---------------------------------------------------------------------------

function _dae_vecjacobian!(
        dλ, y, λ, p, t, S::TS, isautojacvec::ReverseDiffVJP, dgrad, dy,
        W, du, ddu
    ) where {TS <: SensitivityFunction}
    prob = getprob(S)
    f = dae_unwrapped_f(S.f)
    (; tunables, repack) = S.diffcache
    u0 = state_values(prob)

    if p === nothing || p isa SciMLBase.NullParameters
        _p = similar(y, (0,))
        _p .= false
        _tunables = _p
    else
        _p = tunables
        _tunables = tunables
    end

    if eltype(λ) <: eltype(u0) && t isa eltype(u0) && compile_tape(isautojacvec)
        tape = S.diffcache.paramjac_config
    else
        # Dual numbers from the (stiff) adjoint solver's AD require retaping with
        # promoted element types, mirroring the ODE path above.
        _y = eltype(y) === eltype(λ) ? y : convert.(promote_type(eltype(y), eltype(λ)), y)
        _du = eltype(du) === eltype(λ) ? du :
            convert.(promote_type(eltype(du), eltype(λ)), du)
        tape = if inplace_sensitivity(S)
            ReverseDiff.GradientTape((_du, _y, _p, [t])) do du, u, p, t
                res = similar(u, size(u))
                res .= false
                f(res, du, u, repack(p), first(t))
                return vec(res)
            end
        else
            ReverseDiff.GradientTape((_du, _y, _p, [t])) do du, u, p, t
                vec(f(du, u, repack(p), first(t)))
            end
        end
    end

    tdu, tu, tp, tt = ReverseDiff.input_hook(tape)
    output = ReverseDiff.output_hook(tape)
    ReverseDiff.unseed!(tdu)
    ReverseDiff.unseed!(tu)
    ReverseDiff.unseed!(tp)
    ReverseDiff.unseed!(tt)
    ReverseDiff.value!(tdu, du)
    ReverseDiff.value!(tu, y)
    p isa SciMLBase.NullParameters || ReverseDiff.value!(tp, _tunables)
    ReverseDiff.value!(tt, [t])
    ReverseDiff.forward_pass!(tape)
    ReverseDiff.increment_deriv!(output, λ)
    ReverseDiff.reverse_pass!(tape)
    ddu !== nothing && copyto!(vec(ddu), ReverseDiff.deriv(tdu))
    dλ !== nothing && copyto!(vec(dλ), ReverseDiff.deriv(tu))
    dgrad !== nothing && !isempty(dgrad) && copyto!(vec(dgrad), ReverseDiff.deriv(tp))
    return nothing
end

function _dae_vecjacobian!(
        dλ, y, λ, p, t, S::TS, isautojacvec::ZygoteVJP, dgrad, dy,
        W, du, ddu
    ) where {TS <: SensitivityFunction}
    inplace_sensitivity(S) &&
        error("`ZygoteVJP` requires an out-of-place DAE residual `f(du, u, p, t)`. Use `ReverseDiffVJP()` or `EnzymeVJP()` for in-place residuals.")
    f = dae_unwrapped_f(S.f)
    (; tunables, repack) = S.diffcache

    if p === nothing || p isa SciMLBase.NullParameters
        _, back = Zygote.pullback(du, y) do du, u
            vec(f(du, u, p, t))
        end
        tmp_du, tmp_u = back(λ)
        tmp_p = nothing
    else
        _, back = Zygote.pullback(du, y, tunables) do du, u, _tunables
            vec(f(du, u, repack(_tunables), t))
        end
        tmp_du, tmp_u, tmp_p = back(λ)
    end

    if ddu !== nothing
        if tmp_du !== nothing
            copyto!(vec(ddu), vec(tmp_du))
        elseif isautojacvec.allow_nothing
            ddu .= false
        else
            throw(ZygoteVJPNothingError())
        end
    end
    if dλ !== nothing
        if tmp_u !== nothing
            copyto!(vec(dλ), vec(tmp_u))
        elseif isautojacvec.allow_nothing
            dλ .= false
        else
            throw(ZygoteVJPNothingError())
        end
    end
    if dgrad !== nothing && !isempty(dgrad)
        if tmp_p !== nothing
            copyto!(vec(dgrad), vec(tmp_p))
        elseif isautojacvec.allow_nothing
            dgrad .= false
        else
            throw(ZygoteVJPNothingError())
        end
    end
    return nothing
end

function _dae_vecjacobian!(
        dλ, y, λ, p, t, S::TS, isautojacvec::TrackerVJP, dgrad, dy,
        W, du, ddu
    ) where {TS <: SensitivityFunction}
    (; sensealg) = S
    f = dae_unwrapped_f(S.f)

    if inplace_sensitivity(S)
        _res, back = Tracker.forward(du, y, p) do du, u, p
            out_ = map(zero, u)
            f(out_, du, u, p, t)
            Tracker.collect(out_)
        end
    else
        _res, back = Tracker.forward(du, y, p) do du, u, p
            Tracker.collect(f(du, u, p, t))
        end
    end

    if !(typeof(_res) isa TrackedArray) && !(eltype(_res) <: Tracker.TrackedReal) &&
            !sensealg.autojacvec.allow_nothing
        throw(TrackerVJPNothingError())
    end

    tmp_du, tmp_u, tmp_p = Tracker.data.(back(λ))
    ddu !== nothing && recursive_copyto!(ddu, tmp_du)
    dλ !== nothing && recursive_copyto!(dλ, tmp_u)
    dgrad !== nothing && !isempty(dgrad) && recursive_copyto!(dgrad, tmp_p)
    return nothing
end

_enzyme_dae_vecjac_dot(f, du, u, p, t, λ) = _enzyme_dot(λ, f(du, u, p, t))

function _dae_vecjacobian!(
        dλ, y, λ, p, t, S::TS, isautojacvec::EnzymeVJP, dgrad, dy,
        W, du, ddu
    ) where {TS <: SensitivityFunction}
    if eltype(λ) <: ForwardDiff.Dual &&
            !(eltype(y) <: ForwardDiff.Dual) &&
            !(p isa AbstractArray && eltype(p) <: ForwardDiff.Dual) &&
            !(eltype(du) <: ForwardDiff.Dual) &&
            !(t isa ForwardDiff.Dual)
        return _enzyme_dual_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W, du, ddu)
    end
    f = dae_unwrapped_f(S.f)
    enzyme_mode = isautojacvec.mode

    if !inplace_sensitivity(S)
        # Out-of-place residual: form the vjps as the reverse-mode gradient of
        # `λ ⋅ F(du, u, p, t)` with respect to `(du, u, p)`.
        _p = (dgrad === nothing || isempty(dgrad)) ? Enzyme.Const(p) : p
        res = Enzyme.gradient(
            enzyme_mode, _enzyme_dae_vecjac_dot, Enzyme.Const(f), du, y, _p,
            Enzyme.Const(t), Enzyme.Const(λ)
        )
        ddu !== nothing && recursive_copyto!(ddu, res[2])
        dλ !== nothing && recursive_copyto!(dλ, res[3])
        dgrad !== nothing && !isempty(dgrad) && recursive_copyto!(dgrad, res[4])
        return nothing
    end

    p isa Union{AbstractArray, SciMLBase.NullParameters} ||
        error("`EnzymeVJP` currently requires `AbstractArray` parameters for DAEProblem adjoints. Use `ReverseDiffVJP()` for structured parameters.")

    # In-place residual F(res, du, u, p, t): one autodiff call with `Duplicated`
    # buffers for the residual, `du`, `u`, and `p` yields all three vjps. The
    # config layout is the standard Enzyme config extended with (du primal,
    # du shadow) buffers; see `adjointdiffcache`.
    _tmp1, tmp2, _tmp3, _tmp4, _tmp5, _dutmp, _dushadow, _tmp6,
        _cached_shadow = S.diffcache.paramjac_config

    if _tmp1 isa LazyBufferCache
        _cache_tmpl = eltype(λ) === eltype(y) ? y : similar(y, eltype(λ))
        tmp1 = get_tmp(_tmp1, _cache_tmpl)
        tmp3 = get_tmp(_tmp3, _cache_tmpl)
        tmp4 = get_tmp(_tmp4, _cache_tmpl)
        ytmp = get_tmp(_tmp5, _cache_tmpl)
        dutmp = get_tmp(_dutmp, _cache_tmpl)
        dushadow = get_tmp(_dushadow, _cache_tmpl)
    else
        tmp1 = _tmp1
        tmp3 = _tmp3
        tmp4 = _tmp4
        ytmp = _tmp5
        dutmp = _dutmp
        dushadow = _dushadow
    end

    Enzyme.remake_zero!(tmp1; deduplicate = Val(false))
    Enzyme.remake_zero!(dushadow; deduplicate = Val(false))
    vec(ytmp) .= vec(y)
    vec(dutmp) .= vec(du)

    _skip_p_grad = (dgrad === nothing || isempty(dgrad)) ||
        tmp2 isa SciMLBase.NullParameters
    dup = if !_skip_p_grad
        Enzyme.remake_zero!(tmp2; deduplicate = Val(false))
        Enzyme.Duplicated(p, tmp2)
    else
        Enzyme.Const(p)
    end

    Enzyme.remake_zero!(tmp3; deduplicate = Val(false))
    vec(tmp4) .= vec(λ)

    # A residual with no captured state is a ghost type that Enzyme rejects in
    # `Duplicated`; pass it as `Const` instead.
    vf = SciMLBase.Void(f)
    fdup = if Base.issingletontype(typeof(vf))
        Enzyme.Const(vf)
    else
        Enzyme.remake_zero!(_tmp6; deduplicate = Val(false))
        Enzyme.Duplicated(vf, _tmp6)
    end

    Enzyme.autodiff(
        enzyme_mode, fdup,
        Enzyme.Const, Enzyme.Duplicated(tmp3, tmp4),
        Enzyme.Duplicated(dutmp, dushadow),
        Enzyme.Duplicated(ytmp, tmp1),
        dup,
        Enzyme.Const(t)
    )
    ddu !== nothing && recursive_copyto!(ddu, dushadow)
    dλ !== nothing && recursive_copyto!(dλ, tmp1)
    if dgrad !== nothing && !isempty(dgrad) && !(tmp2 isa SciMLBase.NullParameters)
        recursive_copyto!(dgrad, tmp2)
    end
    return nothing
end

function _dae_vecjacobian!(
        dλ, y, λ, p, t, S::TS, isautojacvec::Bool, dgrad, dy,
        W, du, ddu
    ) where {TS <: SensitivityFunction}
    isautojacvec &&
        error("`autojacvec = true` is not supported for DAEProblem adjoints. Use `ReverseDiffVJP()`, `EnzymeVJP()`, `ZygoteVJP()`, `TrackerVJP()`, or `autojacvec = false`.")
    f = dae_unwrapped_f(S.f)
    isinplace = inplace_sensitivity(S)
    (; tunables, repack) = S.diffcache
    if ddu !== nothing
        J_du = dae_du_jacobian(f, isinplace, du, y, p, t)
        mul!(vec(ddu), J_du', λ)
    end
    if dλ !== nothing
        J_u = dae_u_jacobian(f, isinplace, du, y, p, t)
        mul!(vec(dλ), J_u', λ)
    end
    if dgrad !== nothing && !isempty(dgrad)
        pJ = dae_p_jacobian(f, isinplace, du, y, p, t, tunables, repack)
        mul!(vec(dgrad), pJ', λ)
    end
    return nothing
end

function _vecjacobian!(
        dλ, y, λ, p, t, S::SensitivityFunction, isautojacvec::MooncakeVJP, dgrad, dy, W,
        du = nothing, ddu = nothing
    )
    du === nothing ||
        return _dae_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W, du, ddu)
    _dy, y_grad, p_grad = mooncake_run_ad(S.diffcache.paramjac_config, y, p, t, λ)
    dy !== nothing && recursive_copyto!(dy, _dy)
    dλ !== nothing && recursive_copyto!(dλ, y_grad)
    dgrad !== nothing && recursive_copyto!(dgrad, p_grad)
    return
end

function _vecjacobian!(
        dλ, y, λ, p, t, S::SensitivityFunction, isautojacvec::ReactantVJP, dgrad, dy, W,
        du = nothing, ddu = nothing
    )
    du === nothing ||
        return _dae_vecjacobian!(dλ, y, λ, p, t, S, isautojacvec, dgrad, dy, W, du, ddu)
    if S isa Union{CallbackSensitivityFunction, CallbackSensitivityFunctionPSwap}
        tprev = S.f.tprev
        reactant_run_cb_ad!(dλ, dgrad, dy, S.diffcache.paramjac_config, y, p, t, tprev, λ)
    else
        reactant_run_ad!(dλ, dgrad, dy, S.diffcache.paramjac_config, y, p, t, λ)
    end
    return
end

function jacNoise!(
        λ, y, p, t, S::SensitivityFunction;
        dgrad = nothing, dλ = nothing, dy = nothing
    )
    _jacNoise!(λ, y, p, t, S, S.sensealg.autojacvec, dgrad, dλ, dy)
    return
end

function _jacNoise!(
        λ, y, p, t, S::TS, isnoise::Bool, dgrad, dλ,
        dy
    ) where {TS <: SensitivityFunction}
    (; sensealg, f) = S
    prob = getprob(S)
    diagonal_noise = SciMLBase.is_diagonal_noise(prob)
    n = length(y)
    m = diagonal_noise ? n : size(prob.noise_rate_prototype)[2]

    if dgrad !== nothing
        (; pJ, pf, f_cache, paramjac_noise_config) = S.diffcache
        if SciMLBase.has_paramjac(f)
            # Calculate the parameter Jacobian into pJ
            f.paramjac(pJ, y, p, t)
        else
            pf.t = t
            pf.u = y
            if inplace_sensitivity(S)
                jacobian!(pJ, pf, p, nothing, sensealg, nothing)
                #jacobian!(pJ, pf, p, f_cache, sensealg, paramjac_noise_config)
            else
                temp = jacobian(pf, p, sensealg)
                pJ .= temp
            end
        end

        if diagonal_noise
            pJt = transpose(λ) .* transpose(pJ)
            recursive_copyto!(dgrad, pJt)
        else
            for i in 1:m
                tmp = λ' * pJ[((i - 1) * n + 1):(i * n), :]
                if tmp !== nothing
                    !isempty(dgrad) && (dgrad[:, i] .= vec(tmp))
                end
            end
        end
    end

    if dλ !== nothing &&
            (isnoisemixing(sensealg) || !diagonal_noise)
        (; J, uf, f_cache, jac_noise_config) = S.diffcache
        if dy !== nothing
            if inplace_sensitivity(S)
                f(dy, y, p, t)
            else
                dy .= f(y, p, t)
            end
        end

        if SciMLBase.has_jac(f)
            f.jac(J, y, p, t) # Calculate the Jacobian into J
        else
            if inplace_sensitivity(S)
                if dy !== nothing
                    ForwardDiff.jacobian!(J, uf, dy, y)
                else
                    if diagonal_noise
                        dy = similar(y)
                    else
                        dy = similar(prob.noise_rate_prototype)
                        f(dy, y, p, t)
                        ForwardDiff.jacobian!(J, uf, dy, y)
                    end
                    f(dy, y, p, t)
                    ForwardDiff.jacobian!(J, uf, dy, y)
                end
            else
                tmp = ForwardDiff.jacobian(uf, y)
                J .= tmp
            end
            #  uf.t = t
            #  uf.p = p
            #  jacobian!(J, uf, y, nothing, sensealg, nothing)
        end

        if diagonal_noise
            Jt = transpose(λ) .* transpose(J)
            recursive_copyto!(dλ, Jt)
        else
            for i in 1:m
                tmp = λ' * J[((i - 1) * n + 1):(i * n), :]
                dλ[:, i] .= vec(tmp)
            end
        end
    end
    return
end

function _jacNoise!(
        λ, y, p, t, S::TS, isnoise::ReverseDiffVJP, dgrad, dλ,
        dy
    ) where {TS <: SensitivityFunction}
    (; sensealg) = S
    prob = getprob(S)
    f = unwrapped_f(S.f)

    # number of Wiener processes
    noise_rate_prototype = prob.noise_rate_prototype
    m = noise_rate_prototype === nothing ? length(y) : size(noise_rate_prototype)[2]

    for i in 1:m
        tapei = S.diffcache.paramjac_noise_config[i]
        tu, tp, tt = ReverseDiff.input_hook(tapei)
        output = ReverseDiff.output_hook(tapei)
        ReverseDiff.unseed!(tu) # clear any "leftover" derivatives from previous calls
        ReverseDiff.unseed!(tp)
        ReverseDiff.unseed!(tt)
        ReverseDiff.value!(tu, y)
        ReverseDiff.value!(tp, p)
        ReverseDiff.value!(tt, [t])
        ReverseDiff.forward_pass!(tapei)
        if SciMLBase.is_diagonal_noise(prob)
            ReverseDiff.increment_deriv!(output, λ[i])
        else
            ReverseDiff.increment_deriv!(output, λ)
        end
        ReverseDiff.reverse_pass!(tapei)

        deriv = ReverseDiff.deriv(tp)
        if dgrad !== nothing
            if deriv !== nothing
                !isempty(dgrad) && (dgrad[:, i] .= vec(deriv))
            end
        end
        ReverseDiff.pull_value!(output)

        if SciMLBase.is_diagonal_noise(prob)
            dλ !== nothing && (dλ[:, i] .= vec(ReverseDiff.deriv(tu)))
            dy !== nothing && (dy[i] = ReverseDiff.value(output))
        else
            dλ !== nothing && (dλ[:, i] .= vec(ReverseDiff.deriv(tu)))
            dy !== nothing && (dy[:, i] .= vec(ReverseDiff.value(output)))
        end
    end
    return
end

function _jacNoise!(
        λ, y, p, t, S::TS, isnoise::ZygoteVJP, dgrad, dλ,
        dy
    ) where {TS <: SensitivityFunction}
    (; sensealg) = S
    prob = getprob(S)
    (; tunables, repack) = S.diffcache
    f = unwrapped_f(S.f)

    # number of Wiener processes
    noise_rate_prototype = prob.noise_rate_prototype
    m = noise_rate_prototype === nothing ? length(y) : size(noise_rate_prototype)[2]

    if SciMLBase.is_diagonal_noise(prob)
        if VERSION < v"1.9" # pre "stack" function
            for i in 1:m
                if inplace_sensitivity(S)
                    _dy, back = Zygote.pullback(y, p) do u, p
                        out_ = Zygote.Buffer(zero(u))
                        f(out_, u, repack(p), t)
                        copy(out_[i])
                    end
                else
                    _dy, back = Zygote.pullback(y, p) do u, p
                        f(u, repack(p), t)[i]
                    end
                end
                tmp1, tmp2 = back(λ[i]) #issue: tmp2 = zeros(p)
                if dgrad !== nothing
                    if tmp2 !== nothing
                        !isempty(dgrad) && (dgrad[:, i] .= vec(tmp2))
                    end
                end
                dλ !== nothing && (dλ[:, i] .= vec(tmp1))
                dy !== nothing && (dy[i] = _dy)
            end
        else
            if inplace_sensitivity(S)
                _dy, back = Zygote.pullback(y, p) do u, p
                    out_ = Zygote.Buffer(zero(u))
                    f(out_, u, repack(p), t)
                    copy(out_)
                end
            else
                _dy, back = Zygote.pullback(y, p) do u, p
                    f(u, repack(p), t)
                end
            end
            out = [back(x) for x in eachcol(Diagonal(λ))]
            if dgrad !== nothing
                tmp2 = last.(out)
                if !(eltype(tmp2) isa Nothing)
                    !isempty(dgrad) && (dgrad .= stack(tmp2))
                end
            end
            dλ !== nothing && (dλ .= stack(first.(out)))
            dy !== nothing && (dy .= _dy)
        end
    else
        if inplace_sensitivity(S)
            for i in 1:m
                _dy, back = Zygote.pullback(y, p) do u, p
                    out_ = Zygote.Buffer(zero(prob.noise_rate_prototype))
                    f(out_, u, repack(p), t)
                    copy(out_[:, i])
                end
                tmp1, tmp2 = back(λ) #issue with Zygote.Buffer
                if dgrad !== nothing
                    if tmp2 !== nothing
                        !isempty(dgrad) && (dgrad[:, i] .= vec(tmp2))
                    end
                end
                dλ !== nothing && (dλ[:, i] .= vec(tmp1))
                dy !== nothing && (dy[:, i] .= vec(_dy))
            end
        else
            for i in 1:m
                _dy, back = Zygote.pullback(y, p) do u, p
                    f(u, repack(p), t)[:, i]
                end
                tmp1, tmp2 = back(λ)
                if dgrad !== nothing
                    if tmp2 !== nothing
                        !isempty(dλ) && (dgrad[:, i] .= vec(tmp2))
                    end
                end
                if tmp1 === nothing
                    # if a column of the noise matrix is zero, Zygote returns nothing.
                    dλ !== nothing && (dλ[:, i] .= false)
                else
                    dλ !== nothing && (dλ[:, i] .= vec(tmp1))
                end
                dy !== nothing && (dy[:, i] .= vec(_dy))
            end
        end
    end
    return
end

function _jacNoise!(
        λ, y, p, t, S::TS, isnoise::EnzymeVJP, dgrad, dλ,
        dy
    ) where {TS <: SensitivityFunction}
    prob = getprob(S)
    f = unwrapped_f(S.f)
    enzyme_mode = isnoise.mode
    inplace = inplace_sensitivity(S)

    noise_rate_prototype = prob.noise_rate_prototype
    diag = SciMLBase.is_diagonal_noise(prob)
    # number of Wiener processes / noise columns
    m = noise_rate_prototype === nothing ? length(y) : size(noise_rate_prototype, 2)

    # The Gauss/Quadrature-style adjoint rhs may call with `dgrad === nothing`; in
    # that case skip the parameter-gradient accumulation entirely (Const `p`).
    want_pgrad = dgrad !== nothing && !(p === nothing || p isa SciMLBase.NullParameters)

    _p_scimlstruct = false
    if want_pgrad
        _p_scimlstruct = isscimlstructure(p) && !(p isa AbstractArray)
    end

    # Buffers pre-allocated once in the diffcache (see the EnzymeVJP branch in
    # `adjointdiffcache`), reused and re-zeroed per reverse-solver step × column.
    cfg = S.diffcache.paramjac_noise_config
    du_out = cfg.du_out
    du_seed = cfg.du_seed
    u_buf = cfg.u_buf
    du_u = cfg.du_u
    func_shadow = cfg.func_shadow
    dp_dense = cfg.dp_dense
    cached_shadow = cfg.shadow_p

    func = SciMLBase.Void(f)

    for i in 1:m
        # Zero the reused output buffer and its cotangent seed, then seed column
        # `i` with `λ`: computes the vjp of the `i`-th Wiener column of the noise
        # term. For diagonal noise a single scalar `λ[i]` at component `i`
        # computes the vjp of the `i`-th diagonal noise component.
        Enzyme.remake_zero!(du_out; deduplicate = Val(false))
        Enzyme.remake_zero!(du_seed; deduplicate = Val(false))
        if diag
            du_seed[i] = λ[i]
        else
            @views du_seed[:, i] .= λ
        end

        vec(u_buf) .= vec(y)
        Enzyme.remake_zero!(du_u; deduplicate = Val(false))

        _shadow_p = nothing
        dup_p = if want_pgrad
            if cached_shadow isa EnzymeViewPrimalBuffer
                # view-backed p: dense primal buffer + dense shadow, both re-zeroed.
                copyto!(cached_shadow.buf, p)
                Enzyme.remake_zero!(dp_dense; deduplicate = Val(false))
                _shadow_p = dp_dense
                Enzyme.Duplicated(cached_shadow.buf, dp_dense)
            elseif cached_shadow !== nothing
                # SciMLStructures p: disjoint `make_zero(p)` shadow (see #1470).
                Enzyme.remake_zero!(cached_shadow; deduplicate = Val(false))
                _shadow_p = cached_shadow
                Enzyme.Duplicated(p, cached_shadow)
            else
                # plain-array p: the dense shadow buffer is the gradient.
                Enzyme.remake_zero!(dp_dense; deduplicate = Val(false))
                _shadow_p = dp_dense
                Enzyme.Duplicated(p, dp_dense)
            end
        else
            Enzyme.Const(p)
        end

        Enzyme.remake_zero!(func_shadow; deduplicate = Val(false))
        if inplace
            Enzyme.autodiff(
                enzyme_mode, Enzyme.Duplicated(func, func_shadow), Enzyme.Const,
                Enzyme.Duplicated(du_out, du_seed),
                Enzyme.Duplicated(u_buf, du_u),
                dup_p, Enzyme.Const(t)
            )
        else
            Enzyme.autodiff(
                enzyme_mode, Enzyme.Const(gclosure1), Enzyme.Const,
                Enzyme.Duplicated(f, func_shadow),
                Enzyme.Duplicated(du_out, du_seed),
                Enzyme.Duplicated(u_buf, du_u),
                dup_p, Enzyme.Const(t)
            )
        end

        dλ !== nothing && (dλ[:, i] .= vec(du_u))
        if want_pgrad && !isempty(dgrad)
            if _p_scimlstruct
                grad_tunables, _, _ = canonicalize(Tunable(), _shadow_p)
                dgrad[:, i] .= vec(grad_tunables)
            else
                dgrad[:, i] .= vec(_shadow_p)
            end
        end
        if dy !== nothing
            if diag
                dy[i] = du_out[i]
            else
                @views dy[:, i] .= vec(du_out[:, i])
            end
        end
    end
    return
end

function accumulate_cost!(
        dλ, y, p, t, S::TS,
        dgrad = nothing
    ) where {TS <: SensitivityFunction}
    (; dgdu, dgdp, dg_val, g, g_grad_config) = S.diffcache

    if dgdu !== nothing
        if dgdp === nothing
            dgdu(dg_val, y, p, t)
            dλ .-= vec(dg_val)
        else
            dgdu(dg_val[1], y, p, t)
            dλ .-= vec(dg_val[1])
            if dgrad !== nothing
                dgdp(dg_val[2], y, p, t)
                dgrad .-= vec(dg_val[2])
            end
        end
    else
        g[1].t = t
        g[1].p = p
        gradient!(dg_val[1], g[1], y, S.sensealg, g_grad_config[1])
        dλ .-= vec(dg_val[1])
        if dgrad !== nothing
            g[2].t = t
            g[2].u = y
            gradient!(dg_val[2], g[2], p, S.sensealg, g_grad_config[2])
            dgrad .-= vec(dg_val[2])
        end
    end
    return nothing
end

function accumulate_cost(
        dλ, y, p, t, S::TS,
        dgrad = nothing
    ) where {TS <: SensitivityFunction}
    (; dgdu, dgdp) = S.diffcache

    dλ -= dgdu(y, p, t)
    if dgdp !== nothing
        if dgrad !== nothing
            dgrad -= dgdp(y, p, t)
        end
    end
    return dλ, dgrad
end

build_jac_config(alg, uf, u::Nothing) = nothing
function build_jac_config(alg, uf, u)
    if alg_autodiff(alg)
        jac_config = ForwardDiff.JacobianConfig(
            uf, u, u,
            ForwardDiff.Chunk{
                determine_chunksize(
                    u,
                    alg
                ),
            }()
        )
    else
        if diff_type(alg) != Val{:complex}
            jac_config = FiniteDiff.JacobianCache(
                zero(u), zero(u),
                zero(u), diff_type(alg)
            )
        else
            tmp = Complex{eltype(u)}.(u)
            du1 = Complex{eltype(u)}.(du1)
            jac_config = FiniteDiff.JacobianCache(tmp, du1, nothing, diff_type(alg))
        end
    end
    return jac_config
end

function build_param_jac_config(alg, pf, u, p)
    if alg_autodiff(alg)
        tunables, repack, aliases = canonicalize(Tunable(), p)
        jac_config = ForwardDiff.JacobianConfig(
            pf, u, tunables,
            ForwardDiff.Chunk{
                determine_chunksize(
                    tunables,
                    alg
                ),
            }()
        )
    else
        if diff_type(alg) != Val{:complex}
            jac_config = FiniteDiff.JacobianCache(
                similar(p), similar(u),
                similar(u), diff_type(alg)
            )
        else
            tmp = Complex{eltype(p)}.(p)
            du1 = Complex{eltype(u)}.(u)
            jac_config = FiniteDiff.JacobianCache(tmp, du1, nothing, diff_type(alg))
        end
    end
    return jac_config
end

function build_grad_config(alg, tf, du1, t)
    if alg_autodiff(alg)
        grad_config = ForwardDiff.GradientConfig(
            tf, du1,
            ForwardDiff.Chunk{
                determine_chunksize(
                    du1,
                    alg
                ),
            }()
        )
    else
        grad_config = FiniteDiff.GradientCache(du1, t, diff_type(alg))
    end
    return grad_config
end

function build_deriv_config(alg, tf, du1, t)
    if alg_autodiff(alg)
        grad_config = ForwardDiff.DerivativeConfig(tf, du1, t)
    else
        grad_config = FiniteDiff.DerivativeCache(du1, t, diff_type(alg))
    end
    return grad_config
end
