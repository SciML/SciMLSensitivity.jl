using SciMLSensitivity
using OrdinaryDiffEq
using Test
using Zygote

function precompile_workload_rhs!(du, u, p, t)
    du[1] = p[1] * u[1]
    return nothing
end

prob = ODEForwardSensitivityProblem(
    precompile_workload_rhs!, [1.0], (0.0, 1.0), [0.5]
)
du = similar(prob.u0)
prob.f(du, prob.u0, prob.p, first(prob.tspan))

@test du == [0.5, 1.0]

@testset "OrdinaryDiffEqTsit5 workload extension" begin
    @test Base.get_extension(SciMLSensitivity, :SciMLSensitivityOrdinaryDiffEqTsit5Ext) !==
        nothing

    function decay!(du, u, p, t)
        du[1] = p[1] * u[1]
        du[2] = -p[2] * u[2]
        return nothing
    end
    p = [0.3, 0.7, 1.0, 1.0]
    prob = ODEProblem(decay!, [1.0, 2.0], (0.0, 1.0), p)
    loss(p) = sum(solve(prob, Tsit5(); p, saveat = 0.1, abstol = 1.0e-10, reltol = 1.0e-10))

    ts = 0.0:0.1:1.0
    dp = [sum(t -> t * exp(p[1] * t), ts), sum(t -> -2 * t * exp(-p[2] * t), ts), 0, 0]
    @test Zygote.gradient(loss, p)[1] ≈ dp rtol = 1.0e-7
end
