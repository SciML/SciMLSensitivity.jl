using ForwardDiff, OrdinaryDiffEqLowOrderRK, SciMLSensitivity, Test
using Sundials: CVODE_BDF
using Zygote: gradient

intervals = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
tag = ForwardDiff.Tag{typeof(intervals), Float64}

@test SciMLSensitivity.Gaussfindcursor(intervals, 3.0) == 3
@test SciMLSensitivity.Gaussfindcursor(
    intervals, ForwardDiff.Dual{tag}(3.0, 1.0),
) == 3
@test SciMLSensitivity.Gaussfindcursor(
    intervals, ForwardDiff.Dual{tag}(3.0, -1.0),
) == 3
@test SciMLSensitivity.Gaussfindcursor(
    intervals, ForwardDiff.Dual{tag}(2.5, 1.0),
) == 3
@test SciMLSensitivity.Gaussfindcursor(
    intervals, ForwardDiff.Dual{tag}(0.0, -1.0),
) == 1

@testset "One-point Gauss checkpoint" begin
    f(du, u, p, t) = (du .= p .* u)
    prob = ODEProblem(
        f, [1.0], (0.0, 1.0), [0.5]; save_everystep = false, save_end = false
    )
    tols = (; abstol = 1.0e-10, reltol = 1.0e-10)
    sol = solve(prob, DP5(); save_everystep = true, save_end = true, tols...)
    checkpoints = [0.0, 0.5, 1.0]
    sensealg = GaussAdjoint(checkpointing = true, autojacvec = false)
    dgdu(out, u, p, t, i) = fill!(out, 1.0)
    @testset "inplace=$inplace" for inplace in (true, false)
        integrand = SciMLSensitivity.GaussIntegrand(sol, sensealg, checkpoints, nothing)
        adj_prob = ODEAdjointProblem(
            sol, sensealg, DP5(), integrand, nothing,
            [1.0], dgdu; checkpoints, tols...
        )[1]
        S = adj_prob.f.f
        @test (first(S.checkpoint_sol.cpsol.t), last(S.checkpoint_sol.cpsol.t)) == (0.5, 1.0)
        S.checkpoint_sol.cpsol = solve(
            remake(prob; tspan = (0.5, 1.0), u0 = sol(0.5)), DP5();
            save_everystep = false, save_end = false
        )
        @test length(S.checkpoint_sol.cpsol.t) == 1
        y = if inplace
            SciMLSensitivity.split_states(zeros(1), zeros(1), 0.25, S)[3]
        else
            SciMLSensitivity.split_states(zeros(1), 0.25, S)[3]
        end
        @test only(y) ≈ exp(0.125) rtol = 1.0e-8
        @test S.checkpoint_sol.cursor == 1
        @test (first(S.checkpoint_sol.cpsol.t), last(S.checkpoint_sol.cpsol.t)) == (0.0, 0.5)
        @test S.GaussInt.sol === S.checkpoint_sol.cpsol
    end
    @testset "$Adjoint" for Adjoint in (GaussAdjoint, GaussKronrodAdjoint)
        _, dp = adjoint_sensitivities(
            sol, DP5(); sensealg = Adjoint(checkpointing = true, autojacvec = false),
            t = [1.0], dgdu_discrete = dgdu, checkpoints, tols...
        )
        @test only(dp) ≈ exp(0.5) rtol = 1.0e-8
    end
end

@testset "Fixed-step Gauss checkpoint replay ($case)" for case in (:problem_dt, :dense_sol, :sparse_sol)
    if case === :dense_sol
        f = (du, u, p, t) -> (du[1] = u[1]; du[2] = (5 * u[1] + p[1]) * u[2]; nothing)
        prob = ODEProblem(
            f, [1.0, 0.0], (0.0, 1.0), [0.0]; adaptive = false, tstops = [1.0]
        )
        sol = solve(prob, DP5(); dt = 0.01)
        checkpoints = sol.t[[1, end - 1, end]]
        t = checkpoints[2] / 2
        state = [exp(t), 0.0]
        expected_gradient = [0.0, exp(5 * expm1(1))]
    else
        f = (du, u, p, t) -> (du[1] = 1; du[2] = (u[1] + p[1]) * u[2]; nothing)
        fixedkw = case === :problem_dt ? (; dt = 0.1) : (; tstops = [0.99999, 1.0])
        prob = ODEProblem(
            f, [0.0, 0.0], (0.0, 1.0), [0.0];
            adaptive = false, save_everystep = false, maxiters = 1000, fixedkw...
        )
        sol = case === :problem_dt ? solve(prob, DP5()) : solve(prob, DP5(); dt = 1 / 512)
        checkpoints = [0.0, case === :problem_dt ? 0.89999 : 0.875, 1.0]
        t = 0.5
        state = [0.5, 0.0]
        expected_gradient = [0.0, exp(0.5)]
    end
    @test sol.retcode == ReturnCode.Success
    tols = (; abstol = 1.0e-10, reltol = 1.0e-10)
    sensealg = GaussAdjoint(checkpointing = true, autojacvec = false)
    dgdu(out, u, p, t, i) = (out[1] = 0; out[2] = 1)
    @testset "inplace=$inplace" for inplace in (true, false)
        integrand = SciMLSensitivity.GaussIntegrand(sol, sensealg, checkpoints, nothing)
        adj_prob = ODEAdjointProblem(
            sol, sensealg, DP5(), integrand, nothing,
            [1.0], dgdu; checkpoints, tols...
        )[1]
        S = adj_prob.f.f
        if case === :sparse_sol
            @test S.checkpoint_sol.cpsol.t[(end - 1):end] == [0.99999, 1.0]
        end
        y = if inplace
            SciMLSensitivity.split_states(zeros(2), zeros(2), t, S)[3]
        else
            SciMLSensitivity.split_states(zeros(2), t, S)[3]
        end
        @test S.checkpoint_sol.cpsol.retcode == ReturnCode.Success
        @test (first(S.checkpoint_sol.cpsol.t), last(S.checkpoint_sol.cpsol.t)) ==
            (checkpoints[1], checkpoints[2])
        @test y ≈ state rtol = 1.0e-8
    end
    @testset "$Adjoint" for Adjoint in (GaussAdjoint, GaussKronrodAdjoint)
        du0, _ = adjoint_sensitivities(
            sol, DP5(); sensealg = Adjoint(checkpointing = true, autojacvec = false),
            t = [1.0], dgdu_discrete = dgdu, checkpoints, tols...
        )
        @test du0 ≈ expected_gradient rtol = 1.0e-8
        if case === :dense_sol
            loss(u0) = solve(
                remake(prob; u0), DP5();
                dt = 1 / 512, saveat = [0.0, 0.875, 1.0], save_everystep = false,
                sensealg = Adjoint(checkpointing = true, autojacvec = false), tols...
            )[2, end]
            @test only(gradient(loss, prob.u0)) ≈ expected_gradient rtol = 1.0e-8
        end
    end
end

@testset "Gauss checkpoint replay with $(nameof(typeof(alg)))" for alg in (DP5(), CVODE_BDF())
    f(du, u, p, t) = (du .= p .* u)
    tols = (; abstol = 1.0e-10, reltol = 1.0e-10)
    checkpoints = [0.0, 0.5, 1.0]
    if alg isa DP5
        prob = ODEProblem(
            f, [1.0], (0.0, 1.0), [0.5];
            dense = false, calck = false, save_everystep = false
        )
        sol = solve(prob, alg; saveat = checkpoints, tstops = checkpoints, tols...)
        @test !sol.dense
        @test sol.t == checkpoints
    else
        prob = ODEProblem(f, [1.0], (0.0, 1.0), [0.5])
        sol = solve(prob, alg; tols...)
    end
    dgdu(out, u, p, t, i) = fill!(out, 1.0)
    @testset "$Adjoint" for Adjoint in (GaussAdjoint, GaussKronrodAdjoint)
        _, dp = adjoint_sensitivities(
            sol, DP5(); sensealg = Adjoint(checkpointing = true, autojacvec = false),
            t = [1.0], dgdu_discrete = dgdu, checkpoints, tols...
        )
        @test only(dp) ≈ exp(0.5) rtol = 1.0e-8
    end
end
