using Test, LinearAlgebra
using SciMLSensitivity, StochasticDiffEq
using Random
using DiffEqNoiseProcess: NoiseProcess

@info "SDE Checkpointing"

seed = 100
Random.seed!(seed)

u₀ = [0.5]
tstart = 0.0
tend = 0.1
dt = 0.005
trange = (tstart, tend)
t = tstart:dt:tend
tarray = collect(t)

function g(u, p, t)
    return sum(u .^ 2.0 / 2.0)
end

function dg!(out, u, p, t, i)
    return (out .= u)
end

p2 = [1.01, 0.87]

f_oop_linear(u, p, t) = p[1] * u
σ_oop_linear(u, p, t) = p[2] * u

dt1 = tend / 1.0e3

Random.seed!(seed)
prob_oop = SDEProblem(f_oop_linear, σ_oop_linear, u₀, trange, p2)
sol_oop = solve(prob_oop, EulerHeun(), dt = dt1, adaptive = false, save_noise = true)

@show length(sol_oop)

res_u0,
    res_p = adjoint_sensitivities(
    sol_oop, EulerHeun(), t = tarray, dgdu_discrete = dg!,
    dt = dt1, adaptive = false,
    sensealg = InterpolatingAdjoint(autojacvec = ZygoteVJP())
)

res_u0a,
    res_pa = adjoint_sensitivities(
    sol_oop, EulerHeun(), t = tarray,
    dgdu_discrete = dg!,
    dt = dt1,
    adaptive = false,
    sensealg = InterpolatingAdjoint(autojacvec = ZygoteVJP()),
    checkpoints = sol_oop.t[1:2:end]
)

@test isapprox(res_u0, res_u0a, rtol = 1.0e-5)
@test isapprox(res_p, res_pa, rtol = 1.0e-2)

res_u0a,
    res_pa = adjoint_sensitivities(
    sol_oop, EulerHeun(), t = tarray,
    dgdu_discrete = dg!,
    dt = dt1, adaptive = false,
    sensealg = InterpolatingAdjoint(autojacvec = ZygoteVJP()),
    checkpoints = sol_oop.t[1:10:end]
)

@test isapprox(res_u0, res_u0a, rtol = 1.0e-5)
@test isapprox(res_p, res_pa, rtol = 1.0e-1)

dt1 = tend / 1.0e4

Random.seed!(seed)
prob_oop = SDEProblem(f_oop_linear, σ_oop_linear, u₀, trange, p2)
sol_oop = solve(prob_oop, EulerHeun(), dt = dt1, adaptive = false, save_noise = true)

@show length(sol_oop)

res_u0,
    res_p = adjoint_sensitivities(
    sol_oop, EulerHeun(), t = tarray, dgdu_discrete = dg!,
    dt = dt1, adaptive = false,
    sensealg = InterpolatingAdjoint(autojacvec = ZygoteVJP())
)

res_u0a,
    res_pa = adjoint_sensitivities(
    sol_oop, EulerHeun(), t = tarray,
    dgdu_discrete = dg!,
    dt = dt1, adaptive = false,
    sensealg = InterpolatingAdjoint(autojacvec = ZygoteVJP()),
    checkpoints = sol_oop.t[1:2:end]
)

@test isapprox(res_u0, res_u0a, rtol = 1.0e-6)
@test isapprox(res_p, res_pa, rtol = 1.0e-3)

res_u0a,
    res_pa = adjoint_sensitivities(
    sol_oop, EulerHeun(), t = tarray,
    dgdu_discrete = dg!,
    dt = dt1, adaptive = false,
    sensealg = InterpolatingAdjoint(autojacvec = ZygoteVJP()),
    checkpoints = sol_oop.t[1:10:end]
)

@test isapprox(res_u0, res_u0a, rtol = 1.0e-6)
@test isapprox(res_p, res_pa, rtol = 1.0e-2)

res_u0a,
    res_pa = adjoint_sensitivities(
    sol_oop, EulerHeun(), t = tarray,
    dgdu_discrete = dg!,
    dt = dt1, adaptive = false,
    sensealg = InterpolatingAdjoint(autojacvec = ZygoteVJP()),
    checkpoints = sol_oop.t[1:500:end]
)

@test isapprox(res_u0, res_u0a, rtol = 1.0e-3)
@test isapprox(res_p, res_pa, rtol = 1.0e-2)

@testset "Checkpointed SDE preserves state-dependent noise replay" begin
    function drift!(du, u, p, t)
        du[1] = p[1] * u[1]
        return nothing
    end
    function diffusion!(du, u, p, t)
        du[1] = p[2] * u[1]
        return nothing
    end
    terminal_gradient!(out, u, p, t, i) = fill!(out, 1.0)
    noise_increment!(out, W, dt, u, p, t, rng) = fill!(out, 2dt)
    linear_bridge!(out, W, W0, dW, q, h, u, p, t, rng) = (out .= q .* dW)

    dt = 1 / 1024
    tspan = (0.0, 0.25)
    u0 = [1.25]
    p = [0.7, 0.4]
    noise = NoiseProcess{true}(0.0, [0.0], nothing, noise_increment!, linear_bridge!)
    prob = SDEProblem(drift!, diffusion!, u0, tspan, p; noise)
    sol = solve(prob, EulerHeun(); dt, adaptive = false, save_noise = true)

    T = last(tspan)
    checkpoints = collect(range(0.0, T; length = 5))
    sol.W(dt / 4)
    sol.W(dt + dt / 4)
    sol.W(T - dt / 4)
    saved_t, saved_W, saved_Z = deepcopy((sol.W.t, sol.W.W, sol.W.Z))
    @test sol.W.t != sol.t
    @test only(last(saved_W)) ≈ 2T

    # W(t) = 2t gives u(T) = u0 * exp((p[1] + 2p[2]) * T).
    exact_du0 = exp((p[1] + 2p[2]) * T)
    exact_dp = only(u0) * exact_du0 .* [T, 2T]
    sensealg = InterpolatingAdjoint(checkpointing = true, autojacvec = ReverseDiffVJP())
    adj_prob = SDEAdjointProblem(
        deepcopy(sol), sensealg, EulerHeun(), [T], terminal_gradient!; checkpoints
    )
    # Two earlier noise knots must not shift the first saved-state stop.
    @test checkpoints[end - 1] + dt in adj_prob.f.f.checkpoint_sol.cpsol.t

    for _ in 1:2
        du0, dp = adjoint_sensitivities(
            sol, EulerHeun(); t = [T], dgdu_discrete = terminal_gradient!,
            dt, adaptive = false, sensealg, checkpoints
        )
        @test only(du0) ≈ exact_du0 rtol = 5.0e-5
        @test vec(dp) ≈ exact_dp rtol = 5.0e-5
        @test sol.W.save_everystep
        @test sol.W.t == saved_t
        @test sol.W.W == saved_W
        @test sol.W.Z == saved_Z
    end
end
