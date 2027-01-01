# Allocation regression tests for the continuous adjoints.
#
# Guards three properties measured on Julia 1.10 / Enzyme 0.13:
#   1. The per-call allocation ceiling of the GaussAdjoint inner loop
#      (`vec_pjac!`) with EnzymeVJP.
#   2. The per-step allocation slope of full adjoint solves: allocations must
#      not grow faster than the recorded slope with integration length —
#      catches any accidentally introduced per-step/per-stage allocation.
#   3. With `dgrad === nothing` (Gauss/Quadrature adjoint rhs) and a
#      runtime-activity mode, the parameter shadow buffer must remain
#      untouched — proves Enzyme receives `Const(p)` and is not computing a
#      discarded parameter gradient on every stage. With the default static
#      mode the shadow must be written (`Duplicated` kept; the demotion is
#      unsound there).
#
# 1 and 2 count allocations, which is meaningless under coverage
# instrumentation, so they are skipped when coverage is active. 3 is a
# behavioral check and always runs.
using SciMLSensitivity, OrdinaryDiffEq, LinearAlgebra, Test
using OrdinaryDiffEqRosenbrock: Rodas4
using Enzyme
using ForwardDiff

coverage_on = Base.JLOptions().code_coverage != 0

function lv!(du, u, p, t)
    du[1] = p[1] * u[1] - p[2] * u[1] * u[2]
    du[2] = -p[3] * u[2] + p[4] * u[1] * u[2]
    return nothing
end

function mixed_time_allocations(mode, n)
    f!(du, u, p, t) = (du .= (p[1] + t) .* u; nothing)
    u0 = fill(0.5, n)
    p = [0.2]
    times = 0.0:0.1:1.0
    tol = (; abstol = 1.0e-11, reltol = 1.0e-11)
    sol = solve(ODEProblem(f!, u0, (0.0, 1.0), p), Tsit5(); saveat = times, dense = false, tol...)
    vjp = EnzymeVJP(; mode)
    sensealg = InterpolatingAdjoint(; checkpointing = true, autojacvec = vjp)
    dgdu!(out, u, p, t, i) = (out .= 2 .* u; nothing)
    adj = ODEAdjointProblem(sol, sensealg, Rodas4(), times, dgdu!; tol...)
    S = adj.f.f
    t = 0.95
    dual = ForwardDiff.Dual{:time}
    td = dual(t, 1.0)
    z = ones(n + 1)
    dz = similar(z, typeof(td))
    dλ, dgrad = @view(dz[1:n]), @view(dz[(n + 1):end])
    λ = @view z[1:n]
    u = u0 .* exp(p[1] * t + t^2 / 2)
    y = dual.(u, (p[1] + t) .* u)
    dλ_expected = fill(dual(p[1] + t, 1.0), n)
    dgrad_expected = [dual(sum(u), (p[1] + t) * sum(u))]

    vjp!() = SciMLSensitivity._enzyme_mixed_dual_vecjacobian!(
        dλ, y, λ, p, td, S, vjp, dgrad, nothing, nothing
    )
    @test (@inferred vjp!()) === dλ
    @test dλ == dλ_expected
    @test ForwardDiff.value.(dgrad) ≈ ForwardDiff.value.(dgrad_expected)
    @test ForwardDiff.partials.(dgrad, 1) ≈ ForwardDiff.partials.(dgrad_expected, 1)

    # Keep the interpolation in the warmed RHS measurement.
    allocations = fetch(
        @async begin
            vjp!()
            direct_bytes = @allocated vjp!()
            adj.f(dz, z, p, td)
            return direct_bytes, @allocated(adj.f(dz, z, p, td))
        end
    )
    @test dλ == -dλ_expected
    # The saved forward state and the checkpoint interpolant both have solver error.
    @test ForwardDiff.value.(dgrad) ≈ -ForwardDiff.value.(dgrad_expected) rtol = 1.0e-5
    @test ForwardDiff.partials.(dgrad, 1) ≈ -ForwardDiff.partials.(dgrad_expected, 1) rtol = 1.0e-5

    dual_seed = fill(dual(1.0, 0.5), n)
    allocating = SciMLSensitivity._enzyme_mixed_dual_vecjacobian!(
        nothing, y, dual_seed, p, td, S, vjp, dgrad, nothing, nothing
    )
    # Alias the supplied destination with the seed and leave the allocating result live.
    p[1] = 0.4
    @test SciMLSensitivity._enzyme_mixed_dual_vecjacobian!(
        dual_seed, y, dual_seed, p, td, S, vjp, dgrad, nothing, nothing
    ) === dual_seed
    @test allocating !== dual_seed
    @test allocating == fill(dual(0.2 + t, 1.0 + 0.5 * (0.2 + t)), n)
    @test dual_seed == fill(dual(p[1] + t, 1.0 + 0.5 * (p[1] + t)), n)
    @test ForwardDiff.value.(dgrad) ≈ [sum(u)]
    @test ForwardDiff.partials.(dgrad, 1) ≈ [(0.5 + 0.2 + t) * sum(u)]
    @test y == dual.(u, (0.2 + t) .* u)
    @test p == [0.4]
    return allocations
end

@testset "Warmed mixed-dual Enzyme adjoint with supplied cotangents" begin
    n = 4096
    for mode in (Enzyme.Reverse, Enzyme.ReverseWithPrimal)
        direct_bytes, rhs_bytes = mixed_time_allocations(mode, n)
        @test direct_bytes <= n * sizeof(Float64)
        @test rhs_bytes <= n * sizeof(ForwardDiff.Dual{:time, Float64, 1}) + 4096
    end
end

@testset "Enzyme adjoint cache reuse and mixed-dual fallback" begin
    f!(du, u, p, t) = (du .= (p .+ t) .* u; nothing)
    dgdu!(out, u, p, t, i) = (out .= 2 .* u; nothing)
    u, p, λ = [1.0, 2.0], [0.5, -0.25], [1.0, -2.0]
    sol = solve(ODEProblem(f!, u, (0.0, 1.0), p), Tsit5())
    vjp = EnzymeVJP()
    sensealg = InterpolatingAdjoint(; autojacvec = vjp)
    S = ODEAdjointProblem(sol, sensealg, Rodas4(), [1.0], dgdu!).f.f
    t = 0.25
    dual = ForwardDiff.Dual{:time}
    td = dual(t, 1.0)
    y = dual.(u, [0.5, 1.5])

    # Equal state and parameter lengths reuse the real scratch across paths.
    for (time, state, params) in (
            (t, u, [0.5, -0.25]), (td, y, [0.75, 0.25]), (t, u, [-0.5, 1.0]),
        )
        copyto!(p, params)
        dλ, dgrad = similar(state), similar(state)
        SciMLSensitivity.vecjacobian!(dλ, state, λ, p, time, S; dgrad)
        @test dλ == (params .+ time) .* λ
        @test dgrad == state .* λ
        @test p == params
    end
    @test u == [1.0, 2.0]
    @test y == dual.([1.0, 2.0], [0.5, 1.5])
    @test λ == [1.0, -2.0]

    # Two time directions use the coefficient-wise fallback.
    td_wide = dual(t, 1.0, -2.0)
    y_wide = dual.(u, [0.5, 1.5], [2.0, -1.0])
    λ_wide = dual.(λ, [-0.5, 0.5], [2.0, -0.5])
    dλ, dgrad = similar(y_wide), similar(y_wide)
    @test SciMLSensitivity._enzyme_mixed_dual_vecjacobian!(
        dλ, y_wide, λ_wide, p, td_wide, S, vjp, dgrad, nothing, nothing
    ) === dλ
    @test dλ == (p .+ td_wide) .* λ_wide
    @test dgrad == y_wide .* λ_wide
end

struct _TwoMatRHS
    A::Matrix{Float64}
    B::Matrix{Float64}
end
function (f::_TwoMatRHS)(du, u, p, t)
    mul!(du, f.A, u, p[1], 0.0)
    mul!(du, f.B, u, p[2], 1.0)
    return nothing
end
dgdu(out, u, p, t, i) = (out .= 1.0)

fwdsol(T) = solve(
    ODEProblem(lv!, [1.0, 1.0], (0.0, T), [1.5, 1.0, 3.0, 1.0]),
    Tsit5(); abstol = 1.0e-8, reltol = 1.0e-8, dense = true
)

function adjoint_allocs(T, sa)
    sol = fwdsol(T)
    ts = collect(range(0.0, T, length = 21))
    f() = adjoint_sensitivities(
        sol, Tsit5(); t = ts, dgdu_discrete = dgdu,
        sensealg = sa, abstol = 1.0e-6, reltol = 1.0e-3
    )
    f(); f()  # compile + warm caches
    return minimum(@allocated(f()) for _ in 1:5), length(sol.t)
end

@testset "adjoint allocation regressions" begin
    @testset "per-call ceiling: GaussIntegrand vec_pjac! (EnzymeVJP)" begin
        if coverage_on
            @info "coverage active — skipping vec_pjac! allocation ceiling"
        else
            sol = fwdsol(10.0)
            sa = GaussAdjoint(autojacvec = EnzymeVJP())
            S = SciMLSensitivity.GaussIntegrand(sol, sa, collect(sol.t), nothing)
            out = zeros(4); λ = [1.0, 2.0]; y = copy(sol.u[10]); t = sol.t[10]
            SciMLSensitivity.vec_pjac!(out, λ, y, t, S)
            SciMLSensitivity.vec_pjac!(out, λ, y, t, S)
            a = minimum(@allocated(SciMLSensitivity.vec_pjac!(out, λ, y, t, S)) for _ in 1:5)
            # the warmed vec_pjac! inner loop is allocation-free: the Enzyme
            # call itself is 0 B and `unwrapped_f` is hoisted to construction.
            @test a == 0
        end
    end

    @testset "per-step slope of full adjoint solves" begin
        if coverage_on
            @info "coverage active — skipping adjoint allocation slope"
        else
            # slope = (allocs(T=100) - allocs(T=10)) / (fwd-steps difference).
            # Both inner loops are allocation-free; the ceiling only leaves
            # room for measurement noise.
            for (name, sa, ceiling) in [
                    ("Gauss+EnzymeVJP", GaussAdjoint(autojacvec = EnzymeVJP()), 8.0),
                    ("Interp+EnzymeVJP", InterpolatingAdjoint(autojacvec = EnzymeVJP()), 8.0),
                ]
                a10, n10 = adjoint_allocs(10.0, sa)
                a100, n100 = adjoint_allocs(100.0, sa)
                slope = (a100 - a10) / (n100 - n10)
                @test slope <= ceiling
            end
        end
    end

    @testset "dgrad === nothing skips the parameter gradient (EnzymeVJP)" begin
        # The Gauss/Quadrature adjoint rhs calls vecjacobian! without dgrad on
        # every solver stage. With a runtime-activity mode Enzyme must receive
        # `Const(p)` there: if the parameter shadow were passed as
        # `Duplicated`, it would be zeroed and written each call — the NaN
        # sentinel would not survive. With the default static mode the
        # demotion is unsound (p-derived array references stored into active
        # computation), so `Duplicated` must be kept and the shadow written.
        # Behavioral check, runs under coverage too.
        function sentinel_survives(vjp)
            sol = fwdsol(10.0)
            sa = GaussAdjoint(autojacvec = vjp)
            adj_prob, _, _ = SciMLSensitivity.ODEAdjointProblem(
                sol, sa, Tsit5(),
                SciMLSensitivity.GaussIntegrand(sol, sa, collect(sol.t), nothing),
                nothing, collect(range(0.0, 10.0, length = 21)), dgdu
            )
            S = adj_prob.f.f  # ODEGaussAdjointSensitivityFunction
            tmp2 = S.diffcache.paramjac_config[2]
            dλ = zeros(2); λ = [1.0, 2.0]; y = copy(sol.u[10])
            SciMLSensitivity.vecjacobian!(dλ, y, λ, sol.prob.p, sol.t[10], S)
            fill!(tmp2, NaN)
            SciMLSensitivity.vecjacobian!(dλ, y, λ, sol.prob.p, sol.t[10], S)
            return all(isnan, tmp2), all(isfinite, dλ)
        end
        surv_rta, finite_rta = sentinel_survives(
            EnzymeVJP(mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
        )
        @test surv_rta
        @test finite_rta
        surv_static, finite_static = sentinel_survives(EnzymeVJP())
        @test !surv_static  # static mode keeps Duplicated(p, shadow)
        @test finite_static
    end

    @testset "stateful callable with repeated mutable field types (deduplicate = Val(false))" begin
        # A callable holding two `Matrix{Float64}` fields (like `AddedOperator`
        # or a multi-layer closure) triggers `_can_alias_mutable` under the
        # default `remake_zero!`; passing `deduplicate = Val(false)` keeps both
        # `vec_pjac!` and `vecjacobian!` allocation-free while producing the
        # right gradient.
        rhs = _TwoMatRHS([-0.4 0.2; -0.1 -0.3], [0.0 0.5; -0.5 0.0])
        u0 = [1.0, -0.5]
        p = [0.7, 1.3]
        prob = ODEProblem(rhs, u0, (0.0, 2.0), p)
        sol = solve(prob, Tsit5(); abstol = 1.0e-10, reltol = 1.0e-10, dense = true)
        sa = GaussAdjoint(autojacvec = EnzymeVJP())
        S_p = SciMLSensitivity.GaussIntegrand(sol, sa, collect(sol.t), nothing)
        adj_prob, _, _ = SciMLSensitivity.ODEAdjointProblem(
            sol, sa, Tsit5(), S_p, nothing, collect(range(0.0, 2.0, length = 11)), dgdu
        )
        S_u = adj_prob.f.f
        out = zeros(2); dλ = zeros(2); λ = [1.0, 2.0]; y = copy(sol.u[end]); t = sol.t[end]

        SciMLSensitivity.vec_pjac!(out, λ, y, t, S_p)
        @test out ≈ [dot(λ, rhs.A * y), dot(λ, rhs.B * y)] rtol = 1.0e-12
        SciMLSensitivity.vecjacobian!(dλ, y, λ, p, t, S_u)
        @test dλ ≈ (p[1] * rhs.A' + p[2] * rhs.B') * λ rtol = 1.0e-12

        if coverage_on
            @info "coverage active — skipping stateful callable allocation check"
        else
            SciMLSensitivity.vec_pjac!(out, λ, y, t, S_p)
            SciMLSensitivity.vecjacobian!(dλ, y, λ, p, t, S_u)
            a_p = minimum(@allocated(SciMLSensitivity.vec_pjac!(out, λ, y, t, S_p)) for _ in 1:5)
            a_u = minimum(
                @allocated(SciMLSensitivity.vecjacobian!(dλ, y, λ, p, t, S_u)) for _ in 1:5
            )
            @test a_p == 0
            @test a_u == 0
        end
    end
end
