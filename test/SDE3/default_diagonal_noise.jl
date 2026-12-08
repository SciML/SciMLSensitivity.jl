using FiniteDiff: finite_difference_gradient
using Random: Xoshiro
using SciMLSensitivity: ReverseDiffAdjoint
using StochasticDiffEq: SDEProblem, SRIW1, solve
using Test
using Zygote: gradient

function drift!(du, u, p, t)
    @. du = p[1] * u
    return nothing
end

function diffusion!(du, u, p, t)
    @. du = p[2] * (1 + u)
    return nothing
end

u0 = collect(range(0.7, 1.2; length = 16))
p = [0.8, -0.3]
prob = SDEProblem(drift!, diffusion!, u0, (0.0, 0.125), p)

function loss(u0, p)
    dt = 1 / 64
    sol = solve(
        prob, SRIW1(); u0, p, dt, adaptive = false, saveat = dt,
        rng = Xoshiro(14423), sensealg = ReverseDiffAdjoint()
    )
    return sum(abs2, Array(sol))
end

du0, dp = gradient(loss, u0, p)
n = length(u0)
reference = finite_difference_gradient(
    θ -> loss(θ[1:n], θ[(n + 1):end]), [u0; p], Val(:central)
)
@test [du0; dp] ≈ reference atol = 2.0e-7
