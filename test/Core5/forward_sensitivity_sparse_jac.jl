# Regression test for https://github.com/SciML/SciMLSensitivity.jl/issues/1365
# ForwardSensitivity with sparse jac_prototype and sparse linear solver
using OrdinaryDiffEq, SciMLSensitivity, ADTypes
using SparseArrays, LinearSolve, Zygote
using ForwardDiff: Dual
using Test

function rhs!(du, u, p, t)
    du .= -p .* u
    return nothing
end

params = [4.0, 5.5, 3.0]
tspan = (0.0, 10.0)
u0 = ones(Float64, 3)

# Sparse jac_prototype
jac0 = spzeros(length(u0), length(u0))
jac0[1:3, 1:3] .= 1.0

fun_sparse = ODEFunction(rhs!; jac_prototype = jac0)
prob_sparse = ODEProblem(fun_sparse, u0, tspan)

# Dense reference
prob_dense = ODEProblem(rhs!, u0, tspan)

sense_alg = ForwardSensitivity(autodiff = true, autojacvec = true)

function loss_sparse(p)
    new_prob = remake(prob_sparse, p = p)
    sol = solve(
        new_prob, FBDF(autodiff = AutoFiniteDiff(), linsolve = UMFPACKFactorization()),
        abstol = 1.0e-8, reltol = 1.0e-6, saveat = 1.0, sensealg = sense_alg
    )
    return sum(sum.(sol.u))
end

function loss_dense(p)
    new_prob = remake(prob_dense, p = p)
    sol = solve(
        new_prob, FBDF(autodiff = AutoFiniteDiff()),
        abstol = 1.0e-8, reltol = 1.0e-6, saveat = 1.0, sensealg = sense_alg
    )
    return sum(sum.(sol.u))
end

grad_sparse = Zygote.gradient(loss_sparse, params)[1]
grad_dense = Zygote.gradient(loss_dense, params)[1]

@test grad_sparse ≈ grad_dense rtol = 1.0e-6

@testset "ForwardDiffSensitivity with the user's Jacobian" begin
    function jac!(J, u, p, t)
        fill!(J, 0)
        for i in eachindex(u)
            J[i, i] = -p[i]
        end
        return nothing
    end
    tgrad!(dT, u, p, t) = (fill!(dT, 0); nothing)

    # Zeros that are stored belong to the pattern. `solve` leaves the values undefined, so
    # they can turn up at any place.
    pattern = spdiagm(zeros(3))
    fun = ODEFunction(rhs!; jac_prototype = pattern)
    @test nnz(SciMLSensitivity._dual_f(fun, Dual{Nothing, Float64, 3}).jac_prototype) == 3

    ts = 0.0:1.0:10.0
    exact = [-sum(t * exp(-q * t) for t in ts) for q in params]
    @testset "$(nameof(typeof(alg))) with $(keys(options))" for (alg, options) in (
            (Rodas5P(), (; jac = jac!, tgrad = tgrad!)),
            (FBDF(), (; jac = jac!, jac_prototype = pattern)),
        )
        prob = ODEProblem(ODEFunction(rhs!; options...), u0, tspan)
        grad = Zygote.gradient(params) do p
            sol = solve(
                remake(prob; p), alg; saveat = ts, abstol = 1.0e-10, reltol = 1.0e-10,
                sensealg = ForwardDiffSensitivity()
            )
            sum(sum, sol.u)
        end[1]
        @test grad ≈ exact rtol = 1.0e-6
    end
end
