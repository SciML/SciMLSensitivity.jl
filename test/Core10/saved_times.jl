using SciMLSensitivity, OrdinaryDiffEq, DiffEqCallbacks, ForwardDiff, Zygote, Test
using SciMLBase: terminate!

# A continuous adjoint interpolates a forward solution with its own times. What the loss sees must not depend on
# that: the times and the states are the ones of the same solve without an adjoint, and the gradient belongs to them.

decay!(du, u, p, t) = (du[1] = -p[1] * u[1]; nothing)
grid = 0.0:0.1:1.0
stop(save_positions) = ContinuousCallback((u, t, integrator) -> u[1] - 0.6, terminate!; save_positions)
stop_at(t) = PresetTimeCallback(t, terminate!)
jump(t, save_positions = (true, true)) = PresetTimeCallback(t, integrator -> integrator.u[1] *= 1.5; save_positions)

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
]

@testset "$name" for (name, (tspan, options)) in cases
    prob = ODEProblem(decay!, [1.0], tspan, [1.0])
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
