using Test
using SciMLBase, SciMLSensitivity, StochasticDiffEq

@testset "Failed reverse SDE solve" begin
    drift(u, p, t) = p[1] .* u
    diffusion(u, p, t) = p[2] .* u
    prob = SDEProblem(drift, diffusion, [1.0], (0.0, 0.1), [0.2, 0.1])
    alg = EulerHeun()
    sol = solve(prob, alg; dt = 0.01, seed = UInt64(1729), save_noise = true)
    @test SciMLBase.successful_retcode(sol)

    function dgdu!(out, u, p, t, i)
        fill!(out, 1)
        return nothing
    end

    @test_throws "Stochastic adjoint solve failed with return code MaxIters." adjoint_sensitivities(
        sol, alg; t = [last(sol.t)], dgdu_discrete = dgdu!, dt = 0.01,
        sensealg = InterpolatingAdjoint(autojacvec = ZygoteVJP()), maxiters = 1
    )
end
