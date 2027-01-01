mutable struct GaussIntegrand{
        pType, uType, lType, rateType, S, PF, PJC, PJT, DGP,
        G, SAlg <: AbstractGAdjoint, tType, rType, UF, DUT,
    }
    sol::S
    p::pType
    y::uType
    λ::lType
    pf::PF
    f_cache::rateType
    pJ::PJT
    paramjac_config::PJC
    sensealg::SAlg
    dgdp_cache::DGP
    dgdp::G
    tunables::tType
    repack::rType
    # `unwrapped_f(sol.prob.f)` hoisted to construction: digging the function
    # out of a FunctionWrappersWrapper is dynamic and would otherwise dominate
    # every `vec_pjac!` call.
    unwrappedf::UF
    # Derivative interpolation buffer for fully implicit DAE residuals; `nothing`
    # for ODE problems.
    dy::DUT
end

struct ODEGaussAdjointSensitivityFunction{
        C <: AdjointDiffCache,
        Alg <: AbstractGAdjoint,
        uType, SType, CPS, pType,
        fType,
        GI <: GaussIntegrand,
        ICB,
    } <: SensitivityFunction
    diffcache::C
    sensealg::Alg
    discrete::Bool
    y::uType
    sol::SType
    checkpoint_sol::CPS
    prob::pType
    f::fType
    GaussInt::GI
    integrating_cb::ICB
end

mutable struct GaussCheckpointSolution{S, I, T, T2, K}
    cpsol::S # solution in a checkpoint interval
    intervals::I # checkpoint intervals
    cursor::Int # sol.prob.tspan = intervals[cursor]
    tols::T
    tstops::T2 # for callbacks
    forward_stepkw::K # `dt`/`adaptive` given to the forward `solve`, or `nothing` if unknown
end

function solve_gauss_checkpoint(prob, alg; kwargs...)
    return solve(
        prob, alg; kwargs..., dense = true, save_everystep = true,
        save_start = true, save_end = true, saveat = (), save_on = true,
        save_idxs = nothing, wrap = Val(false)
    )
end

# The largest gap among the steps overlapping `interval`: a step can be clipped by an
# end point or a `tstop`.
function gauss_max_step(ts, interval)
    rev = last(ts) < first(ts)
    t0, t1 = rev ? reverse(minmax(interval...)) : minmax(interval...)
    lo = max(searchsortedlast(ts, t0; rev), firstindex(ts))
    hi = min(searchsortedfirst(ts, t1; rev), lastindex(ts))
    return maximum(i -> abs(ts[i] - ts[i - 1]), (lo + 1):hi; init = zero(eltype(ts)))
end

# `forward_stepkw === nothing` means a direct call, where `sol.prob` may hold a `dt`
# that the forward `solve` overrode.
function gauss_replay_stepkw(sol, forward_stepkw, interval, prev_cpsol = nothing)
    kw = forward_stepkw === nothing ? (;) : forward_stepkw
    adaptive = get(kw, :adaptive) do
        get(sol.prob.kwargs, :adaptive, SciMLBase.isadaptive(sol.alg))
    end
    if !adaptive
        if sol.dense
            dt = gauss_max_step(current_time(sol), interval)
            iszero(dt) || return (; kw..., dt)
        end
        if forward_stepkw !== nothing
            dt = get(() -> get(sol.prob.kwargs, :dt, nothing), kw, :dt)
            dt === nothing || iszero(dt) || return (; kw..., dt)
        end
        if !sol.dense && hasproperty(sol, :stats) && hasproperty(sol.stats, :naccept)
            ts = current_time(sol)
            t0, t1 = sol.prob.tspan
            naccept = sol.stats.naccept
            if naccept > 0 && !isempty(ts) && first(ts) == t0 && last(ts) == t1
                mean_dt = abs(t1 - t0) / naccept
                problem_dt = get(sol.prob.kwargs, :dt, nothing)
                dt = problem_dt === nothing || iszero(problem_dt) ?
                    mean_dt : min(abs(problem_dt), mean_dt)
                dt > zero(dt) && return (; kw..., dt)
            end
        end
    end
    prev_cpsol === nothing && return kw
    ts = current_time(prev_cpsol)
    length(ts) > 1 || return kw
    for i in lastindex(ts):-1:(firstindex(ts) + 1)
        gap = abs(ts[i] - ts[i - 1])
        gap > zero(gap) && return (; kw..., dt = gap)
    end
    return kw
end

function ODEGaussAdjointSensitivityFunction(
        g, sensealg, gaussint, discrete, sol, dgdu, dgdp,
        f, alg,
        checkpoints, integrating_cb, tols, tstops = nothing;
        tspan = reverse(sol.prob.tspan), forward_stepkw = nothing
    )
    checkpointing = ischeckpointing(sensealg, sol)
    (checkpointing && checkpoints === nothing) &&
        error("checkpoints must be passed when checkpointing is enabled.")
    checkpoint_sol = if checkpointing
        intervals = map(tuple, @view(checkpoints[1:(end - 1)]), @view(checkpoints[2:end]))
        interval_end = intervals[end][end]
        tspan[1] > interval_end && push!(intervals, (interval_end, tspan[1]))
        cursor = lastindex(intervals)
        interval = intervals[cursor]
        stepkw = gauss_replay_stepkw(sol, forward_stepkw, interval)
        if tstops === nothing
            cpsol = solve_gauss_checkpoint(
                remake(sol.prob, tspan = interval, u0 = sol(interval[1])),
                sol.alg; stepkw..., tols...
            )
            gaussint.sol = cpsol
        else
            if maximum(interval[1] .< tstops .< interval[2])
                # callback might have changed p
                _p = reset_p(
                    get(sol.prob.kwargs, :callback, nothing), interval,
                    parameter_values(sol.prob)
                )
                #cpsol = solve(remake(sol.prob; tspan = interval, u0 = sol(interval[1])),
                #    tstops, p = _p, sol.alg; tols...)

                cpsol = solve_gauss_checkpoint(
                    remake(sol.prob, tspan = interval, u0 = sol(interval[1])),
                    sol.alg; p = _p, stepkw..., tols...
                )
                gaussint.sol = cpsol
            else
                #cpsol = solve(remake(sol.prob; tspan = interval, u0 = sol(interval[1])),
                #    tstops, sol.alg; tols...)
                cpsol = solve_gauss_checkpoint(
                    remake(sol.prob, tspan = interval, u0 = sol(interval[1])),
                    sol.alg; stepkw..., tols...
                )
                gaussint.sol = cpsol
            end
        end
        GaussCheckpointSolution(cpsol, intervals, cursor, tols, tstops, forward_stepkw)
    else
        nothing
    end
    p = sol.prob.p
    _use_full_p = hasproperty(sensealg, :diff_tunables) &&
        sensealg.diff_tunables isa Val{false} &&
        isscimlstructure(p) && !(p isa AbstractArray)
    diffcache,
        y = adjointdiffcache(
        g, sensealg, discrete, sol, dgdu, dgdp, f, alg;
        quad = true, use_full_p = _use_full_p
    )
    return ODEGaussAdjointSensitivityFunction(
        diffcache, sensealg, discrete,
        y, sol, checkpoint_sol, sol.prob, f, gaussint, integrating_cb
    )
end

function Gaussfindcursor(intervals, t)
    # equivalent with `findfirst(x->x[1] <= t <= x[2], intervals)`
    lt(x, t) = <(x[2], t)
    return searchsortedfirst(intervals, SciMLBase.value(t); lt)
end

# u = λ'
function (S::ODEGaussAdjointSensitivityFunction)(du, u, p, t)
    (; sol, checkpoint_sol, discrete, prob, f) = S
    #f = sol.prob.f
    λ, grad, y, dλ, dgrad, dy = split_states(du, u, t, S)

    vecjacobian!(dλ, y, λ, p, t, S)

    dλ .*= -one(eltype(λ))
    discrete || accumulate_cost!(dλ, y, p, t, S)
    return nothing
end

function (S::ODEGaussAdjointSensitivityFunction)(du, u, p, t, W)
    (; sol, checkpoint_sol, discrete, prob, f) = S

    λ, grad, y, dλ, dgrad, dy = split_states(du, u, t, S)

    vecjacobian!(dλ, y, λ, p, t, S; W)

    dλ .*= -one(eltype(λ))

    discrete || accumulate_cost!(dλ, y, p, t, S)
    return nothing
end

function (S::ODEGaussAdjointSensitivityFunction)(u, p, t)
    (; sol, checkpoint_sol, discrete, prob) = S
    f = sol.prob.f

    λ, grad, y, dgrad, dy = split_states(u, t, S)

    dy, dλ, dgrad = vecjacobian(y, λ, p, t, S; dgrad, dy)
    dλ *= (-one(eltype(λ)))

    if !discrete
        dλ, dgrad = accumulate_cost(dλ, y, p, t, S, dgrad)
    end
    return dλ
end

function split_states(du, u, t, S::ODEGaussAdjointSensitivityFunction; update = true)
    (; sol, y, checkpoint_sol, discrete, prob, f, GaussInt) = S
    if update
        if checkpoint_sol === nothing
            if t isa ForwardDiff.Dual && eltype(S.y) <: AbstractFloat
                y = sol(t, continuity = :right)
            else
                sol(y, t, continuity = :right)
            end
        else
            intervals = checkpoint_sol.intervals
            interval = intervals[checkpoint_sol.cursor]
            if !(interval[1] <= SciMLBase.value(t) <= interval[2])
                cursor′ = Gaussfindcursor(intervals, t)
                interval = intervals[cursor′]
                stepkw = gauss_replay_stepkw(
                    sol, checkpoint_sol.forward_stepkw, interval, checkpoint_sol.cpsol
                )
                if t isa ForwardDiff.Dual && eltype(S.y) <: AbstractFloat
                    y = sol(interval[1])
                else
                    sol(y, interval[1])
                end
                if checkpoint_sol.tstops === nothing
                    prob′ = remake(prob, tspan = intervals[cursor′], u0 = y)
                    cpsol′ = solve_gauss_checkpoint(
                        prob′, sol.alg; stepkw..., checkpoint_sol.tols...
                    )
                else
                    if maximum(interval[1] .< checkpoint_sol.tstops .< interval[2])
                        # callback might have changed p
                        _p = reset_p(
                            get(prob.kwargs, :callback, nothing), interval,
                            parameter_values(prob)
                        )
                        prob′ = remake(prob, tspan = intervals[cursor′], u0 = y, p = _p)
                        cpsol′ = solve_gauss_checkpoint(
                            prob′, sol.alg; stepkw...,
                            tstops = checkpoint_sol.tstops, checkpoint_sol.tols...
                        )
                    else
                        prob′ = remake(prob, tspan = intervals[cursor′], u0 = y)
                        cpsol′ = solve_gauss_checkpoint(
                            prob′, sol.alg; stepkw...,
                            tstops = checkpoint_sol.tstops, checkpoint_sol.tols...
                        )
                    end
                end
                checkpoint_sol.cpsol = cpsol′
                checkpoint_sol.cursor = cursor′
                GaussInt.sol = cpsol′
            end
            if t isa ForwardDiff.Dual && eltype(S.y) <: AbstractFloat
                y = checkpoint_sol.cpsol(t, continuity = :right)
            else
                checkpoint_sol.cpsol(y, t, continuity = :right)
            end
        end
    end
    λ = u
    dλ = du
    return λ, nothing, y, dλ, nothing, nothing
end

# Re-solve the checkpoint interval containing `t` if the current checkpoint
# solution does not cover it, updating `checkpoint_sol` and `GaussInt.sol`.
function Gaussupdate_checkpoint_sol!(S::ODEGaussAdjointSensitivityFunction, t)
    (; sol, checkpoint_sol, prob, GaussInt) = S
    intervals = checkpoint_sol.intervals
    interval = intervals[checkpoint_sol.cursor]
    if !(interval[1] <= SciMLBase.value(t) <= interval[2])
        cursor′ = Gaussfindcursor(intervals, t)
        interval = intervals[cursor′]
        y₀ = sol(interval[1])
        stepkw = gauss_replay_stepkw(
            sol, checkpoint_sol.forward_stepkw, interval, checkpoint_sol.cpsol
        )
        if checkpoint_sol.tstops === nothing
            prob′ = remake(prob, tspan = intervals[cursor′], u0 = y₀)
            cpsol′ = solve_gauss_checkpoint(
                prob′, sol.alg; stepkw..., checkpoint_sol.tols...,
            )
        else
            if maximum(interval[1] .< checkpoint_sol.tstops .< interval[2])
                # callback might have changed p
                _p = reset_p(
                    get(prob.kwargs, :callback, nothing), interval,
                    parameter_values(prob)
                )
                prob′ = remake(prob, tspan = intervals[cursor′], u0 = y₀, p = _p)
                cpsol′ = solve_gauss_checkpoint(
                    prob′, sol.alg; stepkw...,
                    tstops = checkpoint_sol.tstops, checkpoint_sol.tols...,
                )
            else
                prob′ = remake(prob, tspan = intervals[cursor′], u0 = y₀)
                cpsol′ = solve_gauss_checkpoint(
                    prob′, sol.alg; stepkw...,
                    tstops = checkpoint_sol.tstops, checkpoint_sol.tols...
                )
            end
        end
        checkpoint_sol.cpsol = cpsol′
        checkpoint_sol.cursor = cursor′
        GaussInt.sol = cpsol′
    end
    return nothing
end

function split_states(u, t, S::ODEGaussAdjointSensitivityFunction; update = true)
    (; y, sol, checkpoint_sol) = S

    if update
        if checkpoint_sol === nothing
            y = sol(t, continuity = :right)
        else
            Gaussupdate_checkpoint_sol!(S, t)
            y = checkpoint_sol.cpsol(t, continuity = :right)
        end
    end

    λ = u

    return λ, nothing, y, nothing, nothing
end

@noinline function ODEAdjointProblem(
        sol, sensealg::AbstractGAdjoint, alg,
        GaussInt::GaussIntegrand, integrating_cb,
        t = nothing,
        dgdu_discrete::DG1 = nothing,
        dgdp_discrete::DG2 = nothing,
        dgdu_continuous::DG3 = nothing,
        dgdp_continuous::DG4 = nothing,
        g::G = nothing,
        ::Val{RetCB} = Val(false);
        checkpoints = current_time(sol),
        callback = CallbackSet(), no_start = false,
        dgdt_discrete = nothing,
        reltol = nothing, abstol = nothing, forward_stepkw = nothing, kwargs...
    ) where {
        DG1, DG2, DG3, DG4, G,
        RetCB,
    }
    dgdu_discrete === nothing && dgdu_continuous === nothing && g === nothing &&
        error("Either `dgdu_discrete`, `dgdu_continuous`, or `g` must be specified.")
    t !== nothing && dgdu_discrete === nothing && dgdp_discrete === nothing &&
        error("It looks like you're using the direct `adjoint_sensitivities` interface
               with a discrete cost function but no specified `dgdu_discrete` or `dgdp_discrete`.
               Please use the higher level `solve` interface or specify these two contributions.")

    (; p, u0, tspan) = sol.prob

    ## Force recompile mode until vjps are specialized to handle this!!!
    f = _despecialized_f(sol.prob.f)

    terminated = false
    if hasfield(typeof(sol), :retcode)
        if sol.retcode == ReturnCode.Terminated
            tspan = (tspan[1], last(current_time(sol)))
            terminated = true
        end
    end
    tspan = reverse(tspan)

    discrete = (
        t !== nothing &&
            (
            dgdu_continuous === nothing && dgdp_continuous === nothing ||
                g !== nothing
        )
    )

    # remove duplicates from checkpoints
    if ischeckpointing(sensealg, sol) &&
            (length(unique(checkpoints)) != length(checkpoints))
        _checkpoints, duplicate_iterator_times = separate_nonunique(checkpoints)
        tstops = duplicate_iterator_times[1]
        checkpoints = filter(x -> x ∉ tstops, _checkpoints)
        # check if start is in checkpoints. Otherwise first interval is missed.
        if checkpoints[1] != tspan[2]
            pushfirst!(checkpoints, tspan[2])
        end

        if haskey(kwargs, :tstops)
            (tstops !== kwargs[:tstops]) && unique!(push!(tstops, kwargs[:tstops]...))
        end

        # check if end is in checkpoints.
        if checkpoints[end] != tspan[1]
            push!(checkpoints, tspan[1])
        end
    else
        tstops = nothing
    end

    if ArrayInterface.ismutable(u0)
        len = length(u0)
        λ = similar(u0, len)
        λ .= false
    else
        λ = zero(u0)
    end
    sense = ODEGaussAdjointSensitivityFunction(
        g, sensealg, GaussInt, discrete, sol,
        dgdu_continuous, dgdp_continuous, f, alg, checkpoints, integrating_cb,
        (; reltol, abstol), tstops; tspan, forward_stepkw
    )

    init_cb = (discrete || dgdu_discrete !== nothing) # && tspan[1] == t[end]
    z0 = vec(zero(λ))
    cb, rcb,
        _ = generate_callbacks(
        sense, dgdu_discrete, dgdp_discrete,
        λ, t, tspan[2],
        callback, init_cb, terminated, no_start;
        dgdt_discrete
    )

    jac_prototype = sol.prob.f.jac_prototype
    # The adjoint state is just λ, so the transposed forward prototype is the
    # adjoint rhs sparsity for continuous costs too (the dgdu forcing term is
    # λ-independent).
    adjoint_jac_prototype = jac_prototype === nothing ? nothing :
        copy(jac_prototype')

    # The adjoint rhs is linear in λ, so its Jacobian is exactly -(df/du)^T at
    # the interpolated forward solution: evaluate it from the user's analytical
    # Jacobian when given, or by ForwardDiff/FiniteDiff of the forward rhs.
    # This avoids differentiating the vjp-based adjoint rhs in the implicit
    # adjoint solver.
    adjoint_jac = build_adjoint_jac(sol, sensealg, alg, f, tspan)

    original_mm = sol.prob.f.mass_matrix
    if original_mm === I || original_mm === (I, I)
        odefun = ODEFunction{ArrayInterface.ismutable(z0), true}(
            sense,
            jac_prototype = adjoint_jac_prototype,
            jac = adjoint_jac
        )
    else
        odefun = ODEFunction{ArrayInterface.ismutable(z0), true}(
            sense,
            mass_matrix = sol.prob.f.mass_matrix',
            jac_prototype = adjoint_jac_prototype,
            jac = adjoint_jac
        )
    end
    if RetCB
        return ODEProblem(odefun, z0, tspan, p), cb, rcb
    else
        return ODEProblem(odefun, z0, tspan, p, callback = cb), cb, rcb
    end
end

function GaussIntegrand(sol, sensealg, checkpoints, dgdp = nothing)
    prob = sol.prob
    (; f, tspan) = prob
    u0 = state_values(prob)
    p = parameter_values(prob)

    _use_full_p = hasproperty(sensealg, :diff_tunables) &&
        sensealg.diff_tunables isa Val{false} &&
        isscimlstructure(p) && !(p isa AbstractArray)
    if _use_full_p
        tunables, repack = p, identity
    elseif p === nothing || p isa SciMLBase.NullParameters
        tunables, repack = p, identity
    elseif isscimlstructure(p)
        tunables, repack, _ = canonicalize(Tunable(), p)
    elseif isfunctor(p)
        if !supports_structured_vjp(sensealg.autojacvec)
            error(
                "$(typeof(sensealg.autojacvec)) does not support Functors.jl parameter structs. " *
                    "Use ZygoteVJP() instead, e.g., GaussAdjoint(autojacvec=ZygoteVJP())" *
                    "or make `p` a SciMLStructure. See SciMLStructures.jl."
            )
        end
        tunables, repack = Functors.functor(p)
    else
        error(
            "Parameter type $(typeof(p)) is not supported by GaussAdjoint. " *
                "Use an AbstractArray, SciMLStructures, or Functors.jl functor. See SciMLStructures.jl"
        )
    end

    numparams = length(tunables)
    y = zero(state_values(prob))
    λ = zero(state_values(prob))
    # we need to alias `y`
    f_cache = zero(y)
    isautojacvec = get_jacvec(sensealg)

    unwrappedf = prob isa SciMLBase.AbstractDAEProblem ? dae_unwrapped_f(f) :
        unwrapped_f(f)

    dgdp_cache = dgdp === nothing ? nothing : mutable_zeros(tunables)

    if prob isa SciMLBase.AbstractDAEProblem
        dy = zero(y)
        pf, pJ, paramjac_config = dae_integrand_paramjac_config(
            sensealg, prob, unwrappedf, y, dy, tunables, repack, tspan[2]
        )
        return GaussIntegrand(
            sol, p, y, λ, pf, f_cache, pJ, paramjac_config,
            sensealg, dgdp_cache, dgdp, tunables, repack, unwrappedf, dy
        )
    end

    if sensealg.autojacvec isa ReverseDiffVJP
        tape = if DiffEqBase.isinplace(prob)
            ReverseDiff.GradientTape((y, tunables, [tspan[2]])) do u, tunables, t
                du1 = similar(tunables, size(u))
                du1 .= false
                unwrappedf(du1, u, repack(tunables), first(t))
                return vec(du1)
            end
        else
            ReverseDiff.GradientTape((y, tunables, [tspan[2]])) do u, tunables, t
                vec(unwrappedf(u, repack(tunables), first(t)))
            end
        end
        if compile_tape(sensealg.autojacvec)
            paramjac_config = ReverseDiff.compile(tape)
        else
            paramjac_config = tape
        end
        pf = nothing
        pJ = nothing
    elseif sensealg.autojacvec isa EnzymeVJP
        # Differentiate w.r.t. the flat `tunables` and `repack` to the full
        # parameter object inside `pf` (as the ReverseDiff/Mooncake branches do).
        # Otherwise `vec_pjac!` would build `Duplicated(p, out)` with a structured
        # `p` (e.g. MTKParameters) and a flat-vector shadow `out`, which has no
        # matching `Enzyme.Duplicated` constructor.
        _needs_repack = isscimlstructure(p) && !(p isa AbstractArray)
        # Differentiate the bare rhs (see `enzyme_rhs`): with the `ODEFunction`
        # container captured here, `make_zero(pf)` shadows `sys`/`observed`/
        # `initialization_data` too and `vec_pjac!` re-zeroes all of it on every
        # quadrature node.
        pf = if SciMLBase.isinplace(sol.prob.f)
            if _needs_repack
                # concrete parameters: a `DespecializedParameters` call needs runtime activity
                _repack = p isa SciMLBase.DespecializedParameters ?
                    canonicalize(Tunable(), SciMLBase.unwrap_parameters(p))[2] : repack
                let _f = enzyme_rhs(unwrappedf), repack = _repack
                    SciMLBase.Void((du, u, tunables, t) -> _f(du, u, repack(tunables), t))
                end
            else
                SciMLBase.Void(enzyme_rhs(unwrappedf))
            end
        else
            unwrappedf
        end
        paramjac_config = zero(y), zero(y), Enzyme.make_zero(pf)
        pJ = nothing
    elseif sensealg.autojacvec isa MooncakeVJP
        _pf = get_pf(sensealg.autojacvec, prob, f)
        # Wrap pf to accept flat tunables and repack to full parameter struct
        _needs_repack = isscimlstructure(p) && !(p isa AbstractArray)
        pf = if _needs_repack
            let _pf = _pf, repack = repack
                (out, u, _tunables, t) -> _pf(out, u, repack(_tunables), t)
            end
        else
            _pf
        end
        paramjac_config = get_paramjac_config(
            MooncakeLoaded(), sensealg.autojacvec, pf, tunables, f, y, tspan[2]
        )
        pJ = nothing
    elseif sensealg.autojacvec isa ReactantVJP
        pf = get_pf(sensealg.autojacvec, prob, f)
        paramjac_config = get_paramjac_config(
            ReactantLoaded(), sensealg.autojacvec, pf, tunables, f, y, tspan[2]
        )
        pJ = nothing
    elseif isautojacvec # Zygote
        paramjac_config = nothing
        pf = nothing
        pJ = nothing
    else
        _needs_repack = isscimlstructure(p) && !(p isa AbstractArray)
        _pjac_f = if _needs_repack && SciMLBase.isinplace(sol.prob.f)
            (du, u, p, t) -> unwrappedf(du, u, repack(p), t)
        elseif _needs_repack
            (u, p, t) -> unwrappedf(u, repack(p), t)
        else
            unwrappedf
        end
        pf = SciMLBase.ParamJacobianWrapper(_pjac_f, tspan[1], y)
        pJ = similar(u0, length(u0), numparams)
        paramjac_config = build_param_jac_config(sensealg, pf, y, tunables)
    end

    cpsol = sol

    return GaussIntegrand(
        cpsol, p, y, λ, pf, f_cache, pJ, paramjac_config,
        sensealg, dgdp_cache, dgdp, tunables, repack, unwrappedf, nothing
    )
end

function g(f, du, u, p, t)
    Base.copyto!(du, f(u, p, t))
    return nothing
end

# out = λ df(u, p, t)/dp at u=y, p=p, t=t
function vec_pjac!(out, λ, y, t, S::GaussIntegrand)
    # Fully implicit DAE residuals take the p-vjp of F(du, u, p, t) instead.
    S.dy === nothing || return dae_vec_pjac!(out, λ, y, t, S)
    (; pJ, pf, p, f_cache, dgdp_cache, paramjac_config, sensealg, sol, tunables, repack) = S
    _odef = sol.prob.f
    f = S.unwrappedf
    isautojacvec = get_jacvec(sensealg)

    # Priority: vjp_p > paramjac > autojacvec dispatch.
    if SciMLBase.has_vjp_p(_odef)
        _odef.vjp_p(out, λ, y, p, t)
        return out
    elseif SciMLBase.has_paramjac(_odef)
        _pJ = pJ
        if _pJ === nothing
            _pJ = similar(y, length(y), length(out))
        end
        _odef.paramjac(_pJ, y, p, t)
        # Use _pJ' * λ instead of out' = λ' * _pJ to avoid GPU scalar indexing
        mul!(vec(out), _pJ', λ)
        return out
    end

    if !isautojacvec
        if SciMLBase.has_paramjac(f)
            f.paramjac(pJ, y, p, t) # Calculate the parameter Jacobian into pJ
        else
            pJ = _adjoint_param_jacobian(S, y, t)
        end
        # Use pJ' * λ instead of out' = λ' * pJ to avoid GPU scalar indexing
        mul!(vec(out), pJ', λ)
    elseif sensealg.autojacvec isa ReverseDiffVJP
        # Re-trace for `compile=false` (see quadrature_adjoint.jl).
        tape = if compile_tape(sensealg.autojacvec)
            paramjac_config
        else
            if DiffEqBase.isinplace(sol.prob)
                ReverseDiff.GradientTape((y, tunables, [t])) do u_, p_, t_
                    du1 = similar(p_, size(u_))
                    du1 .= false
                    f(du1, u_, repack(p_), first(t_))
                    return vec(du1)
                end
            else
                ReverseDiff.GradientTape((y, tunables, [t])) do u_, p_, t_
                    vec(f(u_, repack(p_), first(t_)))
                end
            end
        end
        tu, tp, tt = ReverseDiff.input_hook(tape)
        output = ReverseDiff.output_hook(tape)
        ReverseDiff.unseed!(tu) # clear any "leftover" derivatives from previous calls
        ReverseDiff.unseed!(tp)
        ReverseDiff.unseed!(tt)
        ReverseDiff.value!(tu, y)
        ReverseDiff.value!(tp, tunables)
        ReverseDiff.value!(tt, [t])
        ReverseDiff.forward_pass!(tape)
        ReverseDiff.increment_deriv!(output, λ)
        ReverseDiff.reverse_pass!(tape)
        copyto!(vec(out), ReverseDiff.deriv(tp))
    elseif sensealg.autojacvec isa ZygoteVJP
        if SciMLBase.isinplace(sol.prob.f)
            # For in-place functions, create an out-of-place wrapper using Zygote.Buffer
            # to allow mutation during the forward pass while remaining differentiable
            _dy, back = Zygote.pullback(tunables) do tunables
                du_buf = Zygote.Buffer(y)
                f(du_buf, y, repack(tunables), t)
                vec(copy(du_buf))
            end
        else
            _dy, back = Zygote.pullback(tunables) do tunables
                vec(f(y, repack(tunables), t))
            end
        end
        tmp = back(λ)
        if tmp[1] === nothing
            recursive_copyto!(out, 0)
        else
            recursive_copyto!(out, tmp[1])
        end
    elseif sensealg.autojacvec isa EnzymeVJP
        if SciMLBase.isinplace(sol.prob.f)
            tmp3, tmp4, tmp6 = paramjac_config
            vtmp4 = vec(tmp4)
            vtmp4 .= λ
            Enzyme.remake_zero!(tmp3; deduplicate = Val(false))
            Enzyme.remake_zero!(out; deduplicate = Val(false))
            # same fast path as `_vecjacobian!`: no differentiable state in `pf`
            # (`make_zero` returned the primal) ⇒ `Const`, no shadow to re-zero
            fdup = if tmp6 === pf || Base.issingletontype(typeof(pf))
                Enzyme.Const(pf)
            else
                Enzyme.remake_zero!(tmp6; deduplicate = Val(false))
                Enzyme.Duplicated(pf, tmp6)
            end

            Enzyme.autodiff(
                sensealg.autojacvec.mode, fdup, Enzyme.Const,
                Enzyme.Duplicated(tmp3, tmp4),
                Enzyme.Const(y), Enzyme.Duplicated(tunables, out), Enzyme.Const(t)
            )
        else
            # Out-of-place: form the parameter vjp `(∂f/∂p)^T λ` as the gradient of
            # `λ ⋅ f(y, repack(tunables), t)` with respect to the tunables, holding
            # `f`, `repack`, `y`, `t`, `λ` constant. This avoids the mutable
            # `Duplicated` buffers the in-place path needs (and does not depend on
            # mutability of the state), mirroring the `QuadratureAdjoint` fix.
            if out isa typeof(tunables) && ArrayInterface.ismutable(out)
                # Write the gradient directly into `out` instead of allocating a
                # fresh gradient (and result tuple) on every quadrature node.
                Enzyme.remake_zero!(out; deduplicate = Val(false))
                Enzyme.autodiff(
                    sensealg.autojacvec.mode, Enzyme.Const(_enzyme_vecpjac_dot),
                    Enzyme.Active, Enzyme.Const(f), Enzyme.Const(repack),
                    Enzyme.Const(y), Enzyme.Duplicated(tunables, out),
                    Enzyme.Const(t), Enzyme.Const(λ)
                )
            else
                res = Enzyme.gradient(
                    sensealg.autojacvec.mode, _enzyme_vecpjac_dot, Enzyme.Const(f),
                    Enzyme.Const(repack), Enzyme.Const(y), tunables,
                    Enzyme.Const(t), Enzyme.Const(λ)
                )
                recursive_copyto!(out, res[4])
            end
        end
    elseif sensealg.autojacvec isa MooncakeVJP
        _, _, p_grad = mooncake_run_ad(paramjac_config, y, p, t, λ)
        out .= p_grad
    elseif sensealg.autojacvec isa ReactantVJP
        reactant_run_ad!(nothing, out, nothing, paramjac_config, y, p, t, λ)
    else
        error("autojacvec choice $(sensealg.autojacvec) is not supported by GaussAdjoint")
    end
    # TODO: Add tracker?
    return out
end

function (S::GaussIntegrand)(out, t, λ)
    (; y, pJ, pf, p, f_cache, dgdp_cache, paramjac_config, sensealg, sol) = S
    if ArrayInterface.ismutable(y)
        sol(y, t)
    else
        y = sol(t)
    end
    vec_pjac!(out, λ, y, t, S)
    # For the residual convention F(du, u, p, t) = 0 the raw p-vjp +F_p'λ already
    # carries the sign that the ODE convention obtains from this negation.
    S.dy === nothing && (out = recursive_neg!(out))
    if S.dgdp !== nothing
        S.dgdp(dgdp_cache, y, p, t)
        out .+= dgdp_cache
    end
    return out
end

function (S::GaussIntegrand)(t, λ)
    out = mutable_zeros(S.tunables)
    return S(out, t, λ)
end

function _adjoint_sensitivities(
        sol, sensealg::AbstractGAdjoint, alg; t = nothing,
        dgdu_discrete = nothing,
        dgdp_discrete = nothing,
        dgdu_continuous = nothing,
        dgdp_continuous = nothing,
        dgdt_discrete = nothing,
        g = nothing,
        abstol = 1.0e-6, reltol = 1.0e-3,
        checkpoints = current_time(sol),
        corfunc_analytical = false,
        callback = CallbackSet(), no_start = false,
        forward_stepkw = nothing,
        kwargs...
    )
    p = SymbolicIndexingInterface.parameter_values(sol)
    if !isscimlstructure(p) && !isfunctor(p) &&
            !(p isa Union{Nothing, SciMLBase.NullParameters, AbstractArray})
        throw(SciMLStructuresCompatibilityError())
    end

    _use_full_p = hasproperty(sensealg, :diff_tunables) &&
        sensealg.diff_tunables isa Val{false} &&
        isscimlstructure(p) && !(p isa AbstractArray)
    if _use_full_p
        tunables, repack = p, identity
    elseif p === nothing || p isa SciMLBase.NullParameters
        tunables, repack = p, identity
    elseif isscimlstructure(p)
        tunables, repack, _ = canonicalize(Tunable(), p)
    elseif isfunctor(p)
        if !supports_structured_vjp(sensealg.autojacvec)
            error(
                "$(typeof(sensealg.autojacvec)) does not support Functors.jl parameter structs. " *
                    "Use ZygoteVJP() instead, e.g., GaussAdjoint(autojacvec=ZygoteVJP())" *
                    "or make `p` a SciMLStructure. See SciMLStructures.jl."
            )
        end
        tunables, repack = Functors.functor(p)
    else
        tunables, repack = p, identity
    end
    integrand = GaussIntegrand(sol, sensealg, checkpoints, dgdp_continuous)
    # The integrating callbacks mutate their accumulation buffers, so immutable
    # (e.g. SVector) tunables need mutable counterparts for the quadrature.
    integrand_values = IntegrandValuesSum(mutable_zeros(tunables))
    # The integrand output is parameter-shaped and hence mutable even for
    # immutable (e.g. SVector) state, so always use the in-place integrand form
    # rather than the allocating one the callbacks default to for out-of-place
    # adjoint problems.
    integrand_func = (out, u, t, integrator) -> integrand(out, t, u)
    if sensealg isa GaussAdjoint
        cb = IntegratingSumCallback(
            integrand_func, integrand_values, mutable_zeros(tunables);
            integrand_inplace = true
        )
    elseif sensealg isa GaussKronrodAdjoint
        cb = IntegratingGKSumCallback(
            integrand_func, integrand_values, mutable_zeros(tunables);
            integrand_inplace = true
        )
    end
    rcb = nothing
    cb2 = nothing
    adj_prob = nothing

    if sol.prob isa ODEProblem
        adj_prob, cb2,
            rcb = ODEAdjointProblem(
            sol, sensealg, alg, integrand, cb,
            t, dgdu_discrete,
            dgdp_discrete,
            dgdu_continuous, dgdp_continuous, g, Val(true);
            checkpoints,
            callback, no_start, dgdt_discrete,
            abstol, reltol, forward_stepkw, kwargs...
        )
    elseif sol.prob isa SciMLBase.AbstractDAEProblem
        adj_prob, cb2,
            rcb = DAEAdjointProblem(
            sol, sensealg, alg, integrand, cb,
            t, dgdu_discrete,
            dgdp_discrete,
            dgdu_continuous, dgdp_continuous, g, Val(true);
            checkpoints,
            callback, no_start, dgdt_discrete,
            abstol, reltol, kwargs...
        )
    else
        error("Continuous adjoint sensitivities are only supported for ODE/DAE problems.")
    end

    tstops = ischeckpointing(sensealg, sol) ? checkpoints : similar(current_time(sol), 0)

    if sol.prob isa SciMLBase.AbstractDAEProblem
        # The DAE adjoint state is z = [w; λ]: the integrating callback must read
        # the λ block.
        numstates = length(state_values(sol.prob))
        _integrand_func = let integrand = integrand, numstates = numstates
            (out, u, t, integrator) -> integrand(
                out, t, @view(u[(numstates + 1):(2 * numstates)])
            )
        end
        if sensealg isa GaussAdjoint
            cb = IntegratingSumCallback(
                _integrand_func, integrand_values, mutable_zeros(tunables);
                integrand_inplace = true
            )
        elseif sensealg isa GaussKronrodAdjoint
            cb = IntegratingGKSumCallback(
                _integrand_func, integrand_values, mutable_zeros(tunables);
                integrand_inplace = true
            )
        end
    end

    adj_sol = solve(
        adj_prob, alg; abstol, reltol, save_everystep = false,
        save_start = false, save_end = true, saveat = eltype(state_values(sol, 1))[], tstops,
        callback = CallbackSet(cb, cb2), kwargs...
    )
    res = integrand_values.integrand

    if rcb !== nothing && !isempty(rcb.Δλas)
        iλ = zero(rcb.λ)
        out = zero(res)
        yy = similar(rcb.y)
        yy .= 0
        for (Δλa, tt) in rcb.Δλas
            (; algeeq_idxs) = rcb.diffcache
            iλ[algeeq_idxs] .= Δλa
            sol(yy, tt)
            vec_pjac!(out, iλ, yy, tt, integrand)
            res .+= out
            iλ .= zero(eltype(iλ))
        end
    end

    du0 = if sol.prob isa SciMLBase.AbstractDAEProblem
        state_values(adj_sol)[end][1:length(state_values(sol.prob))]
    else
        state_values(adj_sol)[end]
    end

    return du0, __maybe_adjoint(res)
end

__maybe_adjoint(x::AbstractArray) = x'
__maybe_adjoint(x) = x
