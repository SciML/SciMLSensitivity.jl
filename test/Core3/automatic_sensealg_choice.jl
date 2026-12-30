using Lux, ComponentArrays, OrdinaryDiffEq, SciMLSensitivity, Random, Test
using SciMLStructures, DifferentiationInterface, ForwardDiff, Logging, ReverseDiff, SciMLLogging
using DiffEqBase: DEVerbosity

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


const INNER_FD_WIDTH = 7

function inner_forwarddiff_velocity(z, θ, t)
    B = size(z, 2)
    W1 = reshape(θ[1:21], INNER_FD_WIDTH, 3)
    b1 = θ[22:28]
    W2 = reshape(θ[29:77], INNER_FD_WIDTH, INNER_FD_WIDTH)
    b2 = θ[78:84]
    W3 = reshape(θ[85:98], 2, INNER_FD_WIDTH)
    b3 = θ[99:100]
    h0 = vcat(z, fill(t, 1, B))
    h1 = tanh.(W1 * h0 .+ b1)
    h2 = tanh.(W2 * h1 .+ b2)
    return W3 * h2 .+ b3
end

function inner_forwarddiff_problem()
    B = 2
    ad_inner = AutoForwardDiff()
    e1 = repeat(Float32[1, 0], 1, B)
    e2 = repeat(Float32[0, 1], 1, B)
    function dynamics(u, θ, t)
        z = u[1:2, :]
        v, (d1, d2) = value_and_pushforward(
            z -> inner_forwarddiff_velocity(z, θ, t), ad_inner, z, (e1, e2)
        )
        divF = d1[1:1, :] .+ d2[2:2, :]
        return vcat(v, divF)
    end
    x = reshape(Float32[0.2, -0.1, 0.3, 0.4], 2, B)
    u0 = vcat(x, zeros(Float32, 1, B))
    θ = 0.03f0 .* sin.(Float32.(1:100))
    return ODEProblem(dynamics, u0, (0.0f0, 0.2f0), θ)
end

function inner_forwarddiff_loss(prob, p; solve_kwargs...)
    return sum(
        solve(
            remake(prob; p), Tsit5(); saveat = prob.tspan[2], save_everystep = false,
            abstol = 1.0f-7, reltol = 1.0f-7, solve_kwargs...
        )
    )
end

function inner_forwarddiff_first5_loss(prob, x)
    p = Vector{eltype(x)}(undef, length(prob.p))
    p .= prob.p
    p[1:5] .= x
    return inner_forwarddiff_loss(prob, p)
end

@testset "CPU out-of-place EnzymeVJP choice with inner ForwardDiff" begin
    prob_fd = inner_forwarddiff_problem()
    tunables_fd, repack_fd, _ = SciMLStructures.canonicalize(
        SciMLStructures.Tunable(), prob_fd.p
    )
    sensealg_fd = SciMLSensitivity.automatic_sensealg_choice(
        prob_fd, prob_fd.u0, tunables_fd, true, repack_fd
    )
    @test sensealg_fd isa GaussAdjoint
    @test sensealg_fd.autojacvec isa EnzymeVJP

    grad_auto = ReverseDiff.gradient(
        p -> inner_forwarddiff_loss(prob_fd, p), copy(prob_fd.p)
    )
    grad_forward = ForwardDiff.gradient(
        x -> inner_forwarddiff_first5_loss(prob_fd, x), copy(prob_fd.p[1:5])
    )
    @test grad_auto[1:5] ≈ grad_forward atol = 1.0e-7
end

function fallback_roundtrip_rhs(u, p, t)
    io = IOBuffer()
    write(io, u[1])
    seekstart(io)
    x0 = read(io, eltype(u))
    close(io)
    x = fetch(@async sin(x0))
    return vcat(x * p[1] * u[2], -u[2] + p[2], 0.5 .* u[3:end])
end

# The state length keeps this problem above the ForwardDiffSensitivity size cutoff.
# The binary round trip and task exercise the numerical fallback warning path.
function fallback_roundtrip_problem()
    u0 = vcat(1.0, 0.5, zeros(99))
    p = [0.3, 0.2]
    return ODEProblem(fallback_roundtrip_rhs, u0, (0.0, 0.2), p)
end

function fallback_roundtrip_loss(prob, p; solve_kwargs...)
    return sum(
        solve(
            remake(prob; p), Tsit5(); saveat = prob.tspan[2], save_everystep = false,
            abstol = 1.0e-6, reltol = 1.0e-6, solve_kwargs...
        )
    )
end

function fallback_roundtrip_gradient(prob; solve_kwargs...)
    return ReverseDiff.gradient(
        p -> fallback_roundtrip_loss(prob, p; solve_kwargs...), copy(prob.p)
    )
end

function capture_vjp_warnings(f)
    io = IOBuffer()
    result = with_logger(ConsoleLogger(io, Logging.Warn)) do
        f()
    end
    return result, String(take!(io))
end

function vjp_warning_counts(log)
    tried = length(collect(eachmatch(r"tried and failed", log)))
    fallback = length(collect(eachmatch(r"Falling back to numerical VJPs", log)))
    return (; tried, fallback)
end

function with_fresh_vjp_warning_state(f)
    old_state = SciMLSensitivity.have_not_warned_vjp[]
    SciMLSensitivity.have_not_warned_vjp[] = true
    try
        return f()
    finally
        SciMLSensitivity.have_not_warned_vjp[] = old_state
    end
end

@testset "out-of-place numerical VJP fallback warning verbosity" begin
    prob_fallback = fallback_roundtrip_problem()

    with_fresh_vjp_warning_state() do
        grad1, log1 = capture_vjp_warnings() do
            fallback_roundtrip_gradient(prob_fallback)
        end
        grad2, log2 = capture_vjp_warnings() do
            fallback_roundtrip_gradient(prob_fallback)
        end
        @test all(isfinite, grad1)
        @test all(isfinite, grad2)
        @test vjp_warning_counts(log1) == (; tried = 0, fallback = 0)
        @test vjp_warning_counts(log2) == (; tried = 0, fallback = 0)
    end

    verbose_vjp = DEVerbosity(sensitivity = SciMLLogging.WarnLevel())
    with_fresh_vjp_warning_state() do
        grad1, log1 = capture_vjp_warnings() do
            fallback_roundtrip_gradient(prob_fallback; verbose = verbose_vjp)
        end
        grad2, log2 = capture_vjp_warnings() do
            fallback_roundtrip_gradient(prob_fallback; verbose = verbose_vjp)
        end
        @test all(isfinite, grad1)
        @test all(isfinite, grad2)
        @test vjp_warning_counts(log1) == (; tried = 4, fallback = 1)
        @test occursin("verbose = DEVerbosity(SciMLLogging.None())", log1)
        @test vjp_warning_counts(log2) == (; tried = 0, fallback = 0)
    end

    verbose_none = DEVerbosity(SciMLLogging.None())
    with_fresh_vjp_warning_state() do
        grad, log = capture_vjp_warnings() do
            fallback_roundtrip_gradient(prob_fallback; verbose = verbose_none)
        end
        @test all(isfinite, grad)
        @test vjp_warning_counts(log) == (; tried = 0, fallback = 0)
    end
end

using NonlinearSolve: NonlinearProblem
using SteadyStateDiffEq: SteadyStateProblem
using Functors: @functor

struct _OopAutoEnzymeFunctor{W <: AbstractMatrix, B <: AbstractVector}
    weights::W
    bias::B
end
@functor _OopAutoEnzymeFunctor

@testset "CPU out-of-place EnzymeVJP selected before ZygoteVJP" begin
    # Standard OOP ODE (> 100 params) where ZygoteVJP also works: Enzyme must win.
    f_oop_simple(u, p, t) = -p .* u
    u0_s = ones(105)
    p_s = collect(range(0.1, 0.5; length = 105))
    prob_s = ODEProblem(f_oop_simple, u0_s, (0.0, 1.0), p_s)
    tun_s, rep_s, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), p_s)
    sa_s = SciMLSensitivity.automatic_sensealg_choice(prob_s, u0_s, tun_s, true, rep_s, p_s)
    @test sa_s isa GaussAdjoint
    @test sa_s.autojacvec isa EnzymeVJP

    # OOP NonlinearProblem and SteadyStateProblem
    f_nl(u, p) = p .- u
    f_ss(u, p, t) = p .- u
    u0_nl = zeros(10)
    p_nl = collect(range(0.5, 1.5; length = 10))
    tun_nl, rep_nl, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), p_nl)
    nlprob = NonlinearProblem(f_nl, u0_nl, p_nl)
    sa_nl = SciMLSensitivity.automatic_sensealg_choice(nlprob, u0_nl, tun_nl, true, rep_nl, p_nl)
    @test sa_nl isa SteadyStateAdjoint
    @test sa_nl.autojacvec isa EnzymeVJP

    ssprob = SteadyStateProblem(f_ss, u0_nl, p_nl)
    sa_ss = SciMLSensitivity.automatic_sensealg_choice(ssprob, u0_nl, tun_nl, true, rep_nl, p_nl)
    @test sa_ss isa SteadyStateAdjoint
    @test sa_ss.autojacvec isa EnzymeVJP

    # OOP functor-parameter ODE
    f_fun(u, p, t) = p.weights * u .+ p.bias
    pf = _OopAutoEnzymeFunctor([-0.4 0.2; 0.1 -0.3], [0.1, -0.2])
    prob_f = ODEProblem(f_fun, [1.0, -0.5], (0.0, 0.5), pf)
    sa_f = SciMLSensitivity.automatic_sensealg_choice(prob_f, prob_f.u0, pf, true, nothing, pf)
    @test sa_f isa GaussAdjoint
    @test sa_f.autojacvec isa EnzymeVJP
end
