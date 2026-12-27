using OrdinaryDiffEq, SciMLSensitivity, Test, Zygote, Statistics
using ChainRulesCore: ChainRulesCore, ignore_derivatives

const callback_constant = fill(2.0, 105)
callback_scale(x) = x
ChainRulesCore.rrule(::typeof(callback_scale), x) = error("Zygote VJP unavailable")
@testset "regressions" begin
    @testset "automatic out-of-place VJP preserves ChainRules" begin
        rhs(u, p, t) = (p[1] + ignore_derivatives(p[1])) .* u
        prob = ODEProblem(rhs, ones(105), (0.0, 0.2), [0.3, 0.5])
        loss(p) = sum(solve(remake(prob; p), Tsit5(); saveat = [0.2], abstol = 1.0e-10, reltol = 1.0e-10))
        @test loss(prob.p) ≈ 105 * exp(0.12) rtol = 1.0e-8
        @test Zygote.gradient(loss, prob.p)[1] ≈ [105 * 0.2 * exp(0.12), 0.0] rtol = 1.0e-7
    end

    @testset "automatic out-of-place VJP with callbacks" begin
        rhs(u, p, t) = p[1] .* u
        rhs_no_zygote(u, p, t) = callback_scale(p[1]) .* u
        condition(u, t, integrator) = t == 0.1
        function affect!(integrator)
            values = integrator.u[1] > 0 ? integrator.u : callback_constant
            integrator.u[1] = mean(values)
        end
        cb = DiscreteCallback(condition, affect!)
        p = [0.3, 0.5]
        function loss(prob, p; kwargs...)
            return sum(solve(remake(prob; p), Tsit5(); saveat = [0.2], tstops = [0.1], abstol = 1.0e-10, reltol = 1.0e-10, kwargs...).u[end])
        end
        for f in (rhs, rhs_no_zygote), stored in (false, true)
            problem = stored ? ODEProblem(f, ones(105), (0.0, 0.2), p; callback = cb) :
                ODEProblem(f, ones(105), (0.0, 0.2), p)
            kwargs = stored ? (;) : (; callback = cb)
            @test loss(problem, p; kwargs...) ≈ 105 * exp(0.06) rtol = 1.0e-8
            @test Zygote.gradient(p -> loss(problem, p; kwargs...), p)[1] ≈ [105 * 0.2 * exp(0.06), 0.0] rtol = 1.0e-7
        end
    end

end
