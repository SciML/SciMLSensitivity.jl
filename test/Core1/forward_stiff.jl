using SciMLSensitivity, OrdinaryDiffEq, ForwardDiff
using OrdinaryDiffEqBDF: FBDF
using OrdinaryDiffEqRosenbrock: Rosenbrock23, Rodas5P
using OrdinaryDiffEqSDIRK: KenCarp4
using Test

# Time-dependent forcing for the solver's time gradient, zero `u0` for the
# finite-difference `J*v` step size
function circuit(du, u, p, t)
    L, C = p
    du[1] = (-u[1] - u[2] + sin(t)) / C
    du[2] = (u[1] - u[2]) / L
    return nothing
end
function jac(J, u, p, t)
    L, C = p
    J[1, 1] = J[1, 2] = -1 / C
    J[2, 1] = 1 / L
    J[2, 2] = -1 / L
    return nothing
end
function paramjac(pJ, u, p, t)
    L, C = p
    pJ[1, 1] = pJ[2, 2] = 0
    pJ[1, 2] = -(-u[1] - u[2] + sin(t)) / C^2
    pJ[2, 1] = -(u[1] - u[2]) / L^2
    return nothing
end

p = [1.0, 1.0]
tspan = (0, 2pi)
tols = (abstol = 1.0e-10, reltol = 1.0e-10)
ref = ForwardDiff.jacobian(p) do q
    prob = ODEProblem(circuit, zeros(eltype(q), 2), (0.0, 2pi), q)
    solve(prob, Vern9(); abstol = 1.0e-12, reltol = 1.0e-12).u[end]
end

@testset "$(nameof(typeof(alg)))" for alg in (Rosenbrock23(), Rodas5P(), FBDF(), KenCarp4())
    @testset "$name" for (name, f, sensealg) in (
            ("jacvec", circuit, ForwardSensitivity()),
            ("full Jacobian", circuit, ForwardSensitivity(autojacvec = false)),
            ("jacmat", circuit, ForwardSensitivity(autojacvec = false, autojacmat = true)),
            ("finite diff", circuit, ForwardSensitivity(autodiff = false)),
            (
                "finite diff jacvec", circuit,
                ForwardSensitivity(autodiff = false, autojacvec = true),
            ),
            (
                "user jac", ODEFunction(circuit; jac, paramjac),
                ForwardSensitivity(autojacvec = false),
            ),
        )
        prob = ODEForwardSensitivityProblem(f, zeros(2), tspan, p, sensealg)
        sol = solve(prob, alg; tols...)
        @test SciMLBase.successful_retcode(sol)
        _, dp = extract_local_sensitivities(sol, length(sol.t))
        @test reduce(hcat, dp) ≈ ref rtol = 1.0e-6
    end
end
