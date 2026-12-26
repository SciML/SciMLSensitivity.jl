using SciMLSensitivity, OrdinaryDiffEq, StochasticDiffEq, DiffEqCallbacks, ForwardDiff, Zygote, Test
using SciMLBase: terminate!, derivative_discontinuity!

# A continuous adjoint interpolates a forward solution with its own times. What the loss sees must not depend on
# that: the times and the states are the ones of the same solve without an adjoint, and the gradient belongs to them.

decay!(du, u, p, t) = (du[1] = -p[1] * u[1]; du[2] = -p[1] * u[1] * u[2]; nothing)
u0 = [1.0, 2.0]
grid = 0.0:0.1:1.0
stop(save_positions) = ContinuousCallback((u, t, integrator) -> u[1] - 0.6, terminate!; save_positions)
stop_at(t) = PresetTimeCallback(t, terminate!)
jump(t, save_positions = (true, true)) = PresetTimeCallback(t, integrator -> integrator.u[1] *= 1.5; save_positions)
no_change(save_positions) = PresetTimeCallback(0.45, integrator -> derivative_discontinuity!(integrator, false); save_positions)
add_and_stop!(integrator) = (integrator.u[1] += integrator.p[1]; terminate!(integrator))

cases = [
    "a number" => ((0.0, 1.0), (; saveat = 0.1)),
    "a number that does not divide the time" => ((0.0, 1.0), (; saveat = 0.3)),
    "a number without the start" => ((0.0, 1.0), (; saveat = 0.1, save_start = false)),
    "a number without the end" => ((0.0, 1.0), (; saveat = 0.1, save_end = false)),
    "a list" => ((0.0, 1.0), (; saveat = grid)),
    "a list without the ends" => ((0.0, 1.0), (; saveat = [0.5, 0.25])),
    "a list with a time twice" => ((0.0, 1.0), (; saveat = [0.25, 0.5, 0.25])),
    "a list that ends too late" => ((0.0, 1.0), (; saveat = [0.5, 1.0, 1.5])),
    "a list and the ends" => ((0.0, 1.0), (; saveat = [0.5], save_start = true, save_end = true)),
    "backward in time, a number" => ((1.0, 0.0), (; saveat = 0.3)),
    "backward in time, a list" => ((1.0, 0.0), (; saveat = grid)),
    "stopped, a number" => ((0.0, 1.0), (; saveat = 0.1, callback = stop((true, true)))),
    "stopped, a list" => ((0.0, 1.0), (; saveat = grid, callback = stop((true, true)))),
    "stopped by an event that does not save, a number" => ((0.0, 1.0), (; saveat = 0.1, callback = stop((false, false)))),
    "stopped by an event that does not save, a list" => ((0.0, 1.0), (; saveat = grid, callback = stop((false, false)))),
    "stopped at one of the times" => ((0.0, 1.0), (; saveat = 0.1, callback = stop_at(0.5))),
    "stopped before the only time" => ((0.0, 1.0), (; saveat = [1.0], callback = stop((false, false)))),
    "an event" => ((0.0, 1.0), (; saveat = 0.1, callback = jump(0.45))),
    "an event at the end" => ((0.0, 1.0), (; saveat = 0.1, callback = jump(1.0, (false, true)))),
    "backward in time, an event" => ((1.0, 0.0), (; saveat = 0.1, callback = jump(0.45))),
    "an event, only the state after it" => ((0.0, 1.0), (; saveat = 0.1, callback = jump(0.45, (false, true)))),
    "the same at the end, without the end" => ((0.0, 1.0), (; saveat = 0.1, save_end = false, callback = jump(1.0, (false, true)))),
    "an event that changes nothing" => ((0.0, 1.0), (; saveat = 0.1, callback = no_change((true, true)))),
    "the same, only the state after it" => ((0.0, 1.0), (; saveat = 0.1, callback = no_change((false, true)))),
    "stopped by an event with a parameter" =>
        ((0.0, 1.0), (; saveat = 0.1, callback = ContinuousCallback((u, t, integrator) -> u[1] - 0.6, add_and_stop!))),
    "every step and a list" => ((0.0, 1.0), (; saveat = [0.2, 0.6], save_everystep = true, adaptive = false, dt = 0.05)),
    "the same without the ends" => (
        (0.0, 1.0), (; saveat = [0.22, 1.0], save_everystep = true, save_start = false, save_end = false, adaptive = false, dt = 0.05),
    ),
    "the second state" => ((0.0, 1.0), (; saveat = 0.1, save_idxs = 2)),
    "the second state as a list" => ((0.0, 1.0), (; saveat = 0.1, save_idxs = [2])),
    "the states in another order" => ((0.0, 1.0), (; saveat = 0.1, save_idxs = [2, 1])),
]

@testset "$name" for (name, (tspan, options)) in cases
    prob = ODEProblem(decay!, u0, tspan, [1.0])
    seen = Ref{Any}()
    function loss(p; kwargs...)
        sol = solve(prob, Tsit5(); p, abstol = 1.0e-10, reltol = 1.0e-10, options..., kwargs...)
        Zygote.@ignore seen[] = sol.t
        return sum(abs2, Array(sol))
    end
    value = loss(prob.p)
    times = seen[]
    grad = ForwardDiff.gradient(loss, prob.p)
    @testset "$(nameof(typeof(sensealg)))" for sensealg in
        (BacksolveAdjoint(), InterpolatingAdjoint(), QuadratureAdjoint(), GaussAdjoint())
        adjoint_value, (adjoint_grad,) = Zygote.withgradient(p -> loss(p; sensealg), prob.p)
        @test seen[] == times
        @test adjoint_value ≈ value rtol = 1.0e-6
        @test adjoint_grad ≈ grad rtol = 1.0e-5 atol = 1.0e-6
    end
end

@testset "a list with the end for an SDE, save_end = false" begin
    # no noise and `u(t) = 1 + p t`, which `EM` solves exactly
    prob = SDEProblem((du, u, p, t) -> (du .= p), (du, u, p, t) -> (du .= 0), [1.0], (0.0, 1.0), [0.5])
    @testset "$(nameof(typeof(sensealg)))" for sensealg in
        (BacksolveAdjoint(autojacvec = ReverseDiffVJP()), InterpolatingAdjoint())
        value, (grad,) = Zygote.withgradient(prob.p) do p
            sum(Array(solve(prob, EM(); p, dt = 0.1, saveat = [0.2, 0.6, 1.0], save_end = false, sensealg)))
        end
        @test value ≈ 3 + 1.8 * 0.5
        @test grad ≈ [1.8]
    end
end

@testset "a time that is twice in `t`, without a callback" begin
    abstol = reltol = 1.0e-10
    sol = solve(ODEProblem(decay!, u0, (0.0, 1.0), [1.0]), Tsit5(); abstol, reltol)
    ones!(out, u, p, t, i) = (out .= 1)
    once, twice = map(([0.5], [0.5, 0.5])) do t
        adjoint_sensitivities(sol, Tsit5(); t, dgdu_discrete = ones!, sensealg = QuadratureAdjoint(), abstol, reltol)
    end
    @test twice[1] ≈ 2once[1]
    @test twice[2] ≈ 2once[2]
end
