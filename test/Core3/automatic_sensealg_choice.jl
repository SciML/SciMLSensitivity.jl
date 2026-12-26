using Lux, ComponentArrays, OrdinaryDiffEq, SciMLSensitivity, Random, Test
using SciMLStructures
using SciMLBase: DAEProblem, NonlinearProblem

# Only import Zygote on Julia <= 1.11
if VERSION <= v"1.11"
    using Zygote
end

rng = Random.default_rng()
tspan = (0.0f0, 8.0f0)

ann = Chain(Dense(1, 32, tanh), Dense(32, 32, tanh), Dense(32, 1))
ps, st = Lux.setup(rng, ann)
p = ComponentArray(ps)

θ, ax = getdata(p), getaxes(p)

function dxdt_(dx, x, p, t)
    ps = ComponentArray(p, ax)
    x1, x2 = x
    dx[1] = x[2]
    dx[2] = first(ann([t], ps, st))[1]^3
    return nothing
end
x0 = [-4.0f0, 0.0f0]
ts = Float32.(collect(0.0:0.01:tspan[2]))
prob = ODEProblem(dxdt_, x0, tspan, θ)
_, repack, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), p)
sensealg = SciMLSensitivity.automatic_sensealg_choice(prob, x0, θ, true, repack)

@test sensealg isa GaussAdjoint
@test sensealg.autojacvec isa EnzymeVJP

# Regression test: an in-place RHS that is a struct holding `SparseMatrixCSC` fields must
# still select EnzymeVJP. The availability probe used to capture the RHS in a closure, which
# Enzyme cannot prove read-only when it holds sparse arrays, so the probe threw
# EnzymeMutabilityException and silently fell back to ReverseDiff. See SciMLOperators #319.
using LinearAlgebra, SparseArrays

struct SparseStructRHS{M}
    A1::M
    A2::M
end
function (r::SparseStructRHS)(du, u, p, t)
    mul!(du, r.A1, u, -p[1], zero(eltype(du)))
    mul!(du, r.A2, u, p[2], one(eltype(du)))
    return nothing
end

let N = 150
    rhs = SparseStructRHS(spdiagm(1 => ones(N - 1)), spdiagm(-1 => ones(N - 1)))
    u0 = ones(N)
    psparse = [1.0, 2.0]
    probsparse = ODEProblem{true}(rhs, u0, (0.0, 1.0), psparse)
    _, repack_sparse, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), psparse)
    @test SciMLSensitivity.inplace_vjp(probsparse, u0, psparse, true, repack_sparse) isa
        EnzymeVJP
    sensealg_sparse = SciMLSensitivity.automatic_sensealg_choice(
        probsparse, u0, psparse, true, repack_sparse
    )
    @test sensealg_sparse isa GaussAdjoint
    @test sensealg_sparse.autojacvec isa EnzymeVJP
end

# Regression test: the choice is made again for every gradient, and a residual that ReverseDiff
# cannot trace used to repeat its warning each time.
float64_only!(res::Vector{Float64}, u::Vector{Float64}, p) = (res .= p .* u; nothing)
function float64_only!(res::Vector{Float64}, du::Vector{Float64}, u::Vector{Float64}, p, t)
    res .= du .+ p .* u
    return nothing
end

let u0 = [1.0, 2.0], p = [3.0, 4.0]
    _, repack_p, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), p)
    for prob in (
            NonlinearProblem{true}(float64_only!, u0, p),
            DAEProblem{true}(float64_only!, -p .* u0, u0, (0.0, 1.0), p),
        )
        SciMLSensitivity.have_not_warned_reversediff_vjp[] = true
        @test_logs (:warn, r"ReverseDiffVJP tried and failed") SciMLSensitivity.inplace_vjp(
            prob, u0, p, true, repack_p
        )
        @test_logs SciMLSensitivity.inplace_vjp(prob, u0, p, true, repack_p)
    end
end
