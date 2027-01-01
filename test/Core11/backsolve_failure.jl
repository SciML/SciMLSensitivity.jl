using ADTypes: AutoFiniteDiff
using OrdinaryDiffEqRosenbrock: Rodas5
using SciMLBase: ODEProblem, solve, successful_retcode
using SciMLSensitivity: BacksolveAdjoint, ReverseDiffVJP, adjoint_sensitivities
using Test

@testset "BacksolveAdjoint requires successful reverse integration" begin
    function decay!(du, u, p, t)
        du[1] = -p[1] * u[1]
        return nothing
    end
    function loss_derivative!(out, u, p, t, i)
        out[1] = u[1] - 1
        return nothing
    end
    observations = [0.25, 0.5, 1.0]
    p = [2.0]
    prob = ODEProblem(decay!, [1.0], (0.0, 1.0), p)
    alg = Rodas5(autodiff = AutoFiniteDiff())
    sol = solve(prob, alg; abstol = 1.0e-11, reltol = 1.0e-11)
    @test successful_retcode(sol)
    sensealg = BacksolveAdjoint(autojacvec = ReverseDiffVJP())
    _, gradient = adjoint_sensitivities(
        sol, alg; t = observations, dgdu_discrete = loss_derivative!,
        sensealg, abstol = 1.0e-9, reltol = 1.0e-9
    )
    expected = sum(observations) do t
        u = exp(-only(p) * t)
        return t * u * (1 - u)
    end
    @test only(gradient) ≈ expected rtol = 1.0e-7
    @test_throws ErrorException("BacksolveAdjoint reverse integration failed with return code MaxIters.") adjoint_sensitivities(
        sol, alg; t = observations, dgdu_discrete = loss_derivative!,
        sensealg, abstol = 1.0e-9, reltol = 1.0e-9, maxiters = 4
    )
end
