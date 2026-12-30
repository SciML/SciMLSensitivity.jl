using SciMLSensitivity, OrdinaryDiffEq, NonlinearSolve, SteadyStateDiffEq
using OrdinaryDiffEqSDIRK: ImplicitEuler
using OrdinaryDiffEqBDF: DFBDF
using OrdinaryDiffEqRosenbrock: Rodas3
using Enzyme, Zygote, ForwardDiff, LinearSolve, SparseArrays, RecursiveArrayTools
using Functors: @functor
using Test

struct _OopEnzymeFunctorParams{W <: AbstractMatrix, B <: AbstractVector}
    weights::W
    bias::B
end
@functor _OopEnzymeFunctorParams

@testset "Out of Place EnzymeVJP Adjoints" begin
    @testset "Complex OOP ODE" begin
        f(u, p, t) = (p[1] + im * p[2]) .* u .+ conj(p[1]) .* u
        u0 = ComplexF64[1.0 + 0.2im, -0.5 + 0.7im]
        p = ComplexF64[0.1 - 0.3im, 0.2 + 0.1im]
        tspan = (0.0, 0.5)
        prob = ODEProblem(f, u0, tspan, p)
        for sensealg in (
                GaussAdjoint(autojacvec = EnzymeVJP()),
                InterpolatingAdjoint(autojacvec = EnzymeVJP()),
            )
            ref_sensealg = sensealg isa GaussAdjoint ?
                GaussAdjoint(autojacvec = ZygoteVJP()) :
                InterpolatingAdjoint(autojacvec = ZygoteVJP())
            g_enz = Zygote.gradient(p) do p_
                sol = solve(prob, Tsit5(); p = p_, sensealg = sensealg, abstol = 1.0e-10, reltol = 1.0e-10)
                sum(abs2, sol.u[end])
            end[1]
            g_zyg = Zygote.gradient(p) do p_
                sol = solve(prob, Tsit5(); p = p_, sensealg = ref_sensealg, abstol = 1.0e-10, reltol = 1.0e-10)
                sum(abs2, sol.u[end])
            end[1]
            @test g_enz ≈ g_zyg rtol = 1.0e-6 atol = 1.0e-8
        end
    end

    @testset "Nothing parameters OOP ODE" begin
        f(u, p, t) = -0.5 .* u
        u0 = [1.0, 2.0]
        tspan = (0.0, 1.0)
        prob = ODEProblem(f, u0, tspan, nothing)
        fd_u0 = ForwardDiff.gradient(u0) do u_
            sol = solve(ODEProblem(f, u_, tspan, nothing), Tsit5(); abstol = 1.0e-10, reltol = 1.0e-10)
            sum(abs2, sol.u[end])
        end
        for sensealg in (
                InterpolatingAdjoint(autojacvec = EnzymeVJP()),
                BacksolveAdjoint(autojacvec = EnzymeVJP()),
                QuadratureAdjoint(autojacvec = EnzymeVJP()),
            )
            du0, dp = Zygote.gradient(u0, nothing) do u_, p_
                sol = solve(prob, Tsit5(); u0 = u_, p = p_, sensealg = sensealg, abstol = 1.0e-10, reltol = 1.0e-10)
                sum(abs2, sol.u[end])
            end
            @test du0 ≈ fd_u0 rtol = 1.0e-5 atol = 1.0e-6
            @test dp === nothing
        end
    end

    @testset "Functor and NamedTuple params OOP ODE" begin
        u0 = [1.0, -0.5]
        tspan = (0.0, 0.5)
        weights = [-0.4 0.2; 0.1 -0.3]
        bias = [0.1, -0.2]
        flat_p = vcat(vec(weights), bias)
        function f_flat(u, p, t)
            W = reshape(p[1:4], 2, 2)
            b = p[5:6]
            return W * u .+ b
        end
        fd_ref = ForwardDiff.gradient(flat_p) do p_
            sol = solve(ODEProblem(f_flat, u0, tspan, p_), Tsit5(); abstol = 1.0e-12, reltol = 1.0e-12)
            sum(abs2, sol.u[end])
        end
        ref_W = reshape(fd_ref[1:4], 2, 2)
        ref_b = fd_ref[5:6]

        f_struct(u, p, t) = p.weights * u .+ p.bias
        p_functor = _OopEnzymeFunctorParams(weights, bias)
        p_nt = (weights = weights, bias = bias)

        for p_cur in (p_functor, p_nt)
            prob = ODEProblem(f_struct, u0, tspan, p_cur)
            g_enz = Zygote.gradient(p_cur) do p_
                sol = solve(
                    prob, Tsit5();
                    p = p_,
                    sensealg = GaussAdjoint(autojacvec = EnzymeVJP()),
                    abstol = 1.0e-10, reltol = 1.0e-10
                )
                sum(abs2, sol.u[end])
            end[1]
            g_zyg = Zygote.gradient(p_cur) do p_
                sol = solve(
                    prob, Tsit5();
                    p = p_,
                    sensealg = GaussAdjoint(autojacvec = ZygoteVJP()),
                    abstol = 1.0e-10, reltol = 1.0e-10
                )
                sum(abs2, sol.u[end])
            end[1]
            @test g_enz.weights ≈ ref_W rtol = 1.0e-6 atol = 1.0e-8
            @test g_enz.bias ≈ ref_b rtol = 1.0e-6 atol = 1.0e-8
            @test g_enz.weights ≈ g_zyg.weights rtol = 1.0e-6 atol = 1.0e-8
            @test g_enz.bias ≈ g_zyg.bias rtol = 1.0e-6 atol = 1.0e-8
        end
    end

    @testset "Nested ArrayPartition DynamicalODEProblem OOP" begin
        dyn_v(v_ap, x_ap, p, t) = ArrayPartition(zeros(), [0.0])
        dyn_x(v_ap, x_ap, p, t) = ArrayPartition(zeros(), v_ap.x[2])
        v0 = [-1.0]
        x0 = [0.75]
        sol = solve(
            DynamicalODEProblem(
                dyn_v, dyn_x,
                ArrayPartition(zeros(), v0),
                ArrayPartition(zeros(), x0),
                (0.0, 1.0),
                zeros()
            ),
            Tsit5(),
            p = zeros()
        )
        g = ArrayPartition(ArrayPartition(zeros(), zero(v0)), ArrayPartition(zeros(), zero(x0)))
        bwd_sol = solve(
            ODEAdjointProblem(
                sol,
                InterpolatingAdjoint(autojacvec = EnzymeVJP(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))),
                Tsit5(),
                [sol.t[end]],
                (out, x, p, t, i) -> (out[:] = g)
            ),
            Tsit5()
        )
        @test SciMLBase.successful_retcode(bwd_sol)
    end

    @testset "Implicit adjoint solvers OOP (ForwardDiff over EnzymeVJP)" begin
        # Sparse OOP RHS
        f_sparse(u, p, t) = spdiagm(0 => p) * u
        u0 = ones(4)
        p = [-0.2, -0.4, -0.6, -0.8]
        tspan = (0.0, 1.0)
        prob = ODEProblem(f_sparse, u0, tspan, p)
        exact = exp.(p)
        ra_vjp = EnzymeVJP(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
        for solver in (Rosenbrock23(linsolve = QRFactorization()), ImplicitEuler(linsolve = QRFactorization()))
            g = Zygote.gradient(p) do p_
                sol = solve(
                    prob, solver;
                    p = p_,
                    sensealg = InterpolatingAdjoint(autojacvec = ra_vjp),
                    abstol = 1.0e-10, reltol = 1.0e-10, dt = 1.0e-3
                )
                sum(sol.u[end])
            end[1]
            @test g ≈ exact rtol = 1.0e-2 atol = 1.0e-3
        end

        # Static EnzymeVJP on OOP Rodas3 (exercises _enzyme_mixed_dual_vecjacobian_oop!)
        dudt_rodas(u, p, t) = u .* p
        p_rodas = [0.6, 0.4, 0.2]
        prob_rodas = ODEProblem(dudt_rodas, [3.0, 2.0, 1.0], (0.0, 1.0), p_rodas)
        ref_rodas = ForwardDiff.gradient(p_rodas) do p_
            sum(
                abs2,
                Array(
                    solve(
                        prob_rodas, Rodas3();
                        p = p_, dt = 0.01, saveat = 0.1, abstol = 1.0e-5, reltol = 1.0e-5
                    )
                )
            )
        end
        g_rodas = Zygote.gradient(p_rodas) do p_
            sum(
                abs2,
                Array(
                    solve(
                        prob_rodas, Rodas3();
                        p = p_, dt = 0.01, saveat = 0.1,
                        sensealg = InterpolatingAdjoint(autojacvec = EnzymeVJP()),
                        abstol = 1.0e-5, reltol = 1.0e-5
                    )
                )
            )
        end[1]
        @test g_rodas ≈ ref_rodas rtol = 1.0e-4

        # Index-0 OOP DAEProblem vs ODE Vern9 reference
        function lotka_dae(du, u, p, t)
            return [
                p[1] * u[1] - p[2] * u[1] * u[2] - du[1],
                -p[3] * u[2] + p[4] * u[1] * u[2] - du[2],
            ]
        end
        function lotka(u, p, t)
            return [
                p[1] * u[1] - p[2] * u[1] * u[2],
                -p[3] * u[2] + p[4] * u[1] * u[2],
            ]
        end
        plk = [1.5, 1.0, 3.0, 1.0]
        u0lk = [1.0, 1.0]
        du0lk = lotka(u0lk, plk, 0.0)
        problk = DAEProblem(lotka_dae, du0lk, u0lk, (0.0, 5.0), plk)
        sollk = solve(problk, DFBDF(), abstol = 1.0e-10, reltol = 1.0e-10)
        prob_ode = ODEProblem(lotka, u0lk, (0.0, 5.0), plk)
        sol_ode = solve(prob_ode, Vern9(), abstol = 1.0e-12, reltol = 1.0e-12)
        dgdu(out, u, p, t, i) = (out .= 2 .* u)
        du0_dae, dp_dae = adjoint_sensitivities(
            sollk, DFBDF(); t = [5.0], dgdu_discrete = dgdu,
            sensealg = InterpolatingAdjoint(autojacvec = EnzymeVJP()),
            abstol = 1.0e-8, reltol = 1.0e-8
        )
        du0_ref, dp_ref = adjoint_sensitivities(
            sol_ode, Vern9(); t = [5.0], dgdu_discrete = dgdu,
            sensealg = InterpolatingAdjoint(autojacvec = EnzymeVJP()),
            abstol = 1.0e-10, reltol = 1.0e-10
        )
        @test du0_dae ≈ du0_ref rtol = 1.0e-4 atol = 1.0e-5
        @test vec(dp_dae) ≈ vec(dp_ref) rtol = 1.0e-4 atol = 1.0e-5
    end

    @testset "Large OOP SteadyStateAdjoint" begin
        f_nl(u, p) = p .- u
        f_ss(u, p, t) = p .- u
        n = 60
        u0 = zeros(n)
        p = collect(range(0.5, 1.5; length = n))
        sensealg = SteadyStateAdjoint(autojacvec = EnzymeVJP())
        nlprob = NonlinearProblem(f_nl, u0, p)
        g_nl = Zygote.gradient(p) do p_
            sol = solve(nlprob, NewtonRaphson(); p = p_, sensealg = sensealg)
            sum(abs2, sol.u)
        end[1]
        @test g_nl ≈ 2 .* p rtol = 1.0e-6 atol = 1.0e-6

        ssprob = SteadyStateProblem(f_ss, u0, p)
        g_ss = Zygote.gradient(p) do p_
            sol = solve(ssprob, DynamicSS(Tsit5()); p = p_, sensealg = sensealg)
            sum(abs2, sol.u)
        end[1]
        @test g_ss ≈ 2 .* p rtol = 1.0e-4 atol = 1.0e-4
    end

    @testset "Repeated calls with different parameters (cache safety)" begin
        f(u, p, t) = -p .* u
        u0 = [1.0, 2.0, 3.0]
        p1 = [0.2, 0.5, 0.8]
        p2 = [1.1, 0.3, 0.6]
        prob = ODEProblem(f, u0, (0.0, 1.0), p1)
        sensealg = GaussAdjoint(autojacvec = EnzymeVJP())
        g1 = Zygote.gradient(p1) do p_
            sol = solve(prob, Tsit5(); p = p_, sensealg = sensealg, abstol = 1.0e-10, reltol = 1.0e-10)
            sum(abs2, sol.u[end])
        end[1]
        g2 = Zygote.gradient(p2) do p_
            sol = solve(prob, Tsit5(); p = p_, sensealg = sensealg, abstol = 1.0e-10, reltol = 1.0e-10)
            sum(abs2, sol.u[end])
        end[1]
        @test g1 ≈ -2 .* (u0 .^ 2) .* exp.(-2 .* p1) rtol = 1.0e-6 atol = 1.0e-8
        @test g2 ≈ -2 .* (u0 .^ 2) .* exp.(-2 .* p2) rtol = 1.0e-6 atol = 1.0e-8
    end
end
