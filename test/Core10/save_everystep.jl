using SciMLSensitivity, OrdinaryDiffEqTsit5, ForwardDiff, Zygote, Test

# https://github.com/SciML/SciMLSensitivity.jl/issues/1721
# `save_everystep` and `dense` only describe the returned solution, never the
# gradient, whether they are passed to `solve` or stored in the problem.

sensealgs = (
    BacksolveAdjoint(), InterpolatingAdjoint(), QuadratureAdjoint(), GaussAdjoint(),
    GaussKronrodAdjoint(), InterpolatingAdjoint(checkpointing = true),
    GaussAdjoint(checkpointing = true),
)
tols = (abstol = 1.0e-10, reltol = 1.0e-8)

@testset "with saveat" begin
    f!(du, u, p, t) = (du .= p[1] .* u .+ p[2] .* sin.(t .+ (1:length(u))))
    u0 = [1.0, 0.5, -0.3]
    p0 = [-0.3, 1.0]
    opts = (; saveat = collect(0:0.5:5), tols...)
    losses = (sol -> sum(abs2, sol.u[end]), sol -> sum(abs2, Array(sol)))

    @testset "$kw in $place" for kw in ((save_everystep = false,), (dense = false,)),
            place in (:solve, :problem)

        probkw, solvekw = place === :solve ? (opts, kw) : (merge(opts, kw), (;))
        prob = ODEProblem(f!, u0, (0.0, 5.0), p0; probkw...)
        for lossfun in losses
            loss(p, sensealg) = lossfun(solve(prob, Tsit5(); p, sensealg, solvekw...))
            ref = ForwardDiff.gradient(
                p -> lossfun(solve(remake(prob; p, u0 = eltype(p).(u0)), Tsit5())), p0
            )
            for sensealg in sensealgs
                val, grad = Zygote.withgradient(p -> loss(p, sensealg), p0)
                @test val ≈ loss(p0, nothing) rtol = 1.0e-6
                @test grad[1] ≈ ref rtol = 1.0e-6
            end
        end
    end
end

# du/dt = -p u^2 has u(T) = u0 / (1 + p T u0). The state-dependent Jacobian makes
# the adjoint sensitive to the accuracy of the forward interpolation.
@testset "without saveat" begin
    f!(du, u, p, t) = (du .= -p[1] .* u .^ 2)
    u0 = [1.0, 2.0]
    p0 = [1.0]
    T = 0.2
    denom = 1 .+ p0[1] * T .* u0
    dldu0 = 1 ./ denom .^ 2
    dldp = [-sum(T .* u0 .^ 2 ./ denom .^ 2)]

    @testset "save_everystep = false in $place" for place in (:solve, :problem)
        kw = (save_everystep = false,)
        probkw, solvekw = place === :solve ? ((;), kw) : (kw, (;))
        prob = ODEProblem(f!, u0, (0.0, T), p0; probkw...)
        for sensealg in sensealgs
            loss(u0, p) = sum(
                solve(prob, Tsit5(); u0, p, sensealg, tols..., solvekw...).u[end]
            )
            du0, dp = Zygote.gradient(loss, u0, p0)
            @test du0 ≈ dldu0 rtol = 1.0e-6
            @test dp ≈ dldp rtol = 1.0e-6
        end
    end

    @testset "adjoint_sensitivities on a solution of the problem" begin
        prob = ODEProblem(f!, u0, (0.0, T), p0; save_everystep = false)
        sol = solve(prob, Tsit5(); tols...)
        dgdu(out, u, p, t, i) = (out .= 1)
        for sensealg in (InterpolatingAdjoint(), GaussAdjoint(), GaussKronrodAdjoint())
            du0, dp = adjoint_sensitivities(
                sol, Tsit5(); t = [T], dgdu_discrete = dgdu, sensealg, tols...
            )
            @test vec(du0) ≈ dldu0 rtol = 1.0e-6
            @test vec(dp) ≈ dldp rtol = 1.0e-6
        end
    end

    @testset "saved points with a callback, save_positions = $save_positions" for save_positions in (
            (true, true), (false, true), (false, false),
        )
        cb = DiscreteCallback(
            (u, t, integrator) -> t == 0.1, integrator -> (integrator.u .*= 2);
            save_positions
        )
        prob = ODEProblem(f!, u0, (0.0, T), p0)
        kw = (; callback = cb, tstops = [0.1], save_everystep = false, tols...)
        lossfun(sol) = sum(abs2, Array(sol))
        ref = solve(prob, Tsit5(); kw...)
        refgrad = ForwardDiff.gradient(
            p -> lossfun(solve(remake(prob; p, u0 = eltype(p).(u0)), Tsit5(); kw...)), p0
        )
        sensealg = QuadratureAdjoint()
        primal = Zygote.pullback(p -> solve(prob, Tsit5(); p, sensealg, kw...), p0)[1]
        @test primal.t == ref.t
        @test Array(primal) ≈ Array(ref)
        # Without any event save, the adjoint does not see the jump, whatever
        # `save_everystep` is, so only the returned points are checked there.
        if any(save_positions)
            grad = Zygote.gradient(p -> lossfun(solve(prob, Tsit5(); p, sensealg, kw...)), p0)
            @test grad[1] ≈ refgrad rtol = 1.0e-6
        end
    end
end
