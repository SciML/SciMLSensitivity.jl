using Test, Distributed
using SciMLBase: EnsembleDistributed

# Zygote 0.7.23+ pullbacks fail to deserialize across pmap workers on Julia
# 1.10 (UndefRefError); Julia 1.12+ has separate AD compatibility issues.
if VERSION < v"1.11" || VERSION >= v"1.12"
    @info "Skipping Distributed Zygote test on Julia 1.10 and 1.12+ due to AD compatibility issues"
    @testset "Distributed Tests (skipped on Julia 1.10 and 1.12+)" begin
        @test_skip false
    end
else
    using Optimization, OptimizationOptimisers
    using Optimisers: Adam
    using ADTypes

    addprocs(2)
    @everywhere begin
        using SciMLSensitivity, OrdinaryDiffEq, Test

        pa = [1.0]
        u0 = [3.0]
    end

    function model_distributed(pu0)
        pa = pu0[1:1]
        u0 = pu0[2:2]
        prob = ODEProblem((u, p, t) -> 1.01u .* p, u0, (0.0, 1.0), pa)

        function prob_func(prob, ctx)
            return remake(prob, u0 = 0.5 .+ ctx.sim_id / 100 .* prob.u0)
        end

        ensemble_prob = EnsembleProblem(prob; prob_func)
        sim = solve(
            ensemble_prob, Tsit5(), EnsembleDistributed(), saveat = 0.1,
            trajectories = 100
        )
        return sim
    end

    # loss function
    loss = (p, _) -> sum(abs2, 1.0 .- Array(model_distributed(p)))

    cb = function (p, l) # callback function to observe training
        @info loss = l
        return false
    end

    l1 = loss([1.0, 3.0], nothing)
    @show l1
    res = solve(
        OptimizationProblem(
            OptimizationFunction(loss, AutoZygote()),
            [1.0, 3.0]
        ),
        Adam(0.1); callback = cb, maxiters = 100
    )
    l2 = loss(res.u, nothing)
    @test 10l2 < l1

end  # v"1.11" <= VERSION < v"1.12" else block
