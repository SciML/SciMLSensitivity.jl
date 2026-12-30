using SciMLSensitivity, OrdinaryDiffEq, NonlinearSolve, SteadyStateDiffEq
using OrdinaryDiffEqSDIRK: ImplicitEuler
using OrdinaryDiffEqRosenbrock: Rodas5
using OrdinaryDiffEqStabilizedRK: ROCK4
using ComponentArrays: ComponentArray, getaxes, getdata
using OrdinaryDiffEqBDF: DFBDF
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

@testset "EnzymeVJP with dual ComponentArray parameters" begin
    f(u, p, t) = [-p.layer.a^2 * u[1]^2 + p.layer.b * t * u[1]]
    loss_seed!(out, u, p, t, i) = fill!(out, 0)
    solver = Rodas5()
    alg = InterpolatingAdjoint(; autojacvec = EnzymeVJP())
    for P in (Float32, Float64)
        @testset "$P parameters" begin
            p = ComponentArray(layer = (a = P(0.5), b = P(0.25)))
            t = P(0.25)
            y, λ = [2.0], [1.5]
            sol = solve(ODEProblem(f, y, (t, t + one(t)), p), solver)
            adj = ODEAdjointProblem(sol, alg, solver, sol.t, loss_seed!)
            S = adj.f.f
            axes = getaxes(p)
            makep(z) = ComponentArray(z, axes)
            function vjp(y, λ, q, t)
                T = promote_type(eltype(y), eltype(λ), eltype(q), typeof(t))
                dp = zeros(T, length(q))
                _, du, _ = SciMLSensitivity.vecjacobian(y, λ, q, t, S; dgrad = dp)
                return vcat(du, dp)
            end
            function reference(y, λ, q, t)
                u, s = only(y), only(λ)
                a, b = q.layer.a, q.layer.b
                return [s * (-2 * a^2 * u + b * t), -2 * s * a * u^2, s * t * u]
            end
            @test vjp(y, λ, p, t) == reference(y, λ, p, t)
            inputs = [only(y), only(λ), t]
            @test ForwardDiff.jacobian(z -> vjp(z[1:1], z[2:2], p, z[3]), inputs) ==
                ForwardDiff.jacobian(z -> reference(z[1:1], z[2:2], p, z[3]), inputs)
            @test ForwardDiff.jacobian(z -> vjp(y, λ, makep(z), t), getdata(p)) ==
                ForwardDiff.jacobian(z -> reference(y, λ, makep(z), t), getdata(p))
            z = ForwardDiff.Dual{:vjp}.(getdata(p), [one(P), zero(P)])
            q = makep(z)
            s = [ForwardDiff.Dual{:vjp}(1.5, 1.0)]
            td = ForwardDiff.Dual{:vjp}(t, one(P))
            actual = vjp(y, s, q, td)
            expected = reference(y, s, q, td)
            @test ForwardDiff.value.(actual) == ForwardDiff.value.(expected)
            @test map(d -> ForwardDiff.partials(d, 1), actual) ==
                map(d -> ForwardDiff.partials(d, 1), expected)
            function callback(q)
                T = promote_type(eltype(y), eltype(q))
                out = zeros(T, 3)
                adj.f(out, T[only(λ), 0, 0], q, t)
                return out
            end
            actual = callback(q)
            expected = -reference(y, λ, q, t)
            @test ForwardDiff.value.(actual) == ForwardDiff.value.(expected)
            @test map(d -> ForwardDiff.partials(d, 1), actual) ==
                map(d -> ForwardDiff.partials(d, 1), expected)

            wrongtag = [ForwardDiff.Dual{:other}(2.0, 1.0)]
            wrongwidth = [ForwardDiff.Dual{:vjp}(2.0, 1.0, 0.0)]
            nested = makep(ForwardDiff.Dual{:outer}.(z, one.(z)))
            @test_throws ArgumentError SciMLSensitivity.vecjacobian(wrongtag, λ, q, t, S)
            @test_throws ArgumentError SciMLSensitivity.vecjacobian(wrongwidth, λ, q, t, S)
            @test_throws ArgumentError SciMLSensitivity.vecjacobian(y, λ, nested, t, S)

            # Parameter-only input directions retain the native Float64 state cotangent.
            qsmall = makep([ForwardDiff.Dual{:vjp}(P(0.5), one(P)), ForwardDiff.Dual{:vjp}(zero(P), zero(P))])
            tiny = [1.0000000001]
            _, du, _ = SciMLSensitivity.vecjacobian(tiny, [1.0], qsmall, t, S)
            @test ForwardDiff.value(only(du)) == -0.5 * only(tiny)
            @test ForwardDiff.partials(only(du), 1) == -2 * only(tiny)

            dual_seed = [ForwardDiff.Dual{:vjp}(one(P), one(P))]
            _, du, _ = SciMLSensitivity.vecjacobian(tiny, dual_seed, qsmall, t, S)
            @test ForwardDiff.value(only(du)) == -0.5 * only(tiny)
            @test ForwardDiff.partials(only(du), 1) ≈ -2.5 * only(tiny) rtol = 1.0e-14
        end
    end
end

@testset "Enzyme reverse of a ForwardDiff direction through an out-of-place solve" begin
    function terminal_readout(u0, p)
        f(u, p, t) = p[1] .* u
        prob = ODEProblem(f, u0, (0.0, 1.0), p)
        sensealg = InterpolatingAdjoint(; autojacvec = EnzymeVJP())
        sol = solve(prob, ROCK4(); saveat = [1.0], sensealg, reltol = 1.0e-9, abstol = 1.0e-11)
        return only(sol[end])
    end
    function parameter_direction(z)
        return ForwardDiff.derivative(0.0) do direction
            terminal_readout([z[1]], [z[2] + direction])
        end
    end
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
    z = [2.0, 0.25]
    # The parameter derivative of the terminal state is u0 * exp(p).
    @test only(Enzyme.gradient(mode, parameter_direction, z)) ≈ exp(z[2]) .* [1.0, z[1]] rtol = 1.0e-6
end

@testset "EnzymeVJP preserves RHS dispatch with dual parameters" begin
    time_dispatch(u, p, t::Float64) = [t * u[1]]
    time_dispatch(u, p, t::Real) = [2t * u[1]]
    typed_time(u, p, t::Float64) = [t * u[1]]
    typed_state(u::Vector{Float64}, p, t) = [t * u[1]]
    constant_rhs(u, p, t) = [2.0]
    loss_seed!(out, u, p, t, i) = fill!(out, 0)
    solver = ROCK4()
    alg = InterpolatingAdjoint(; autojacvec = EnzymeVJP())
    p = [0.25]
    q = [ForwardDiff.Dual{:dispatch}(only(p), 1.0)]
    for (f, state_vjp) in ((time_dispatch, -0.5), (typed_time, -0.5), (typed_state, -0.5), (constant_rhs, 0.0))
        @testset "$(nameof(f))" begin
            sol = solve(ODEProblem(f, [2.0], (0.0, 1.0), p), solver)
            adj = ODEAdjointProblem(sol, alg, solver, sol.t, loss_seed!)
            out = zeros(eltype(q), 2)
            adj.f(out, [1.0, 0.0], q, 0.5)
            @test ForwardDiff.value.(out) == [state_vjp, 0.0]
            @test map(x -> ForwardDiff.partials(x, 1), out) == [0.0, 0.0]
        end
    end
end
