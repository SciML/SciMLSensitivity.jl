using Test

# Forward-over-reverse (Hessian & GaussAdjoint HVP), Lux NeuralODE, and FBDF
# AutoEnzyme regression tests (issue #1644: second_order_adjoints.md,
# brusselator.md). Kept in Core7 so Core2 stays well within the CI time budget.
@static if VERSION >= v"1.12-"
    using ComponentArrays, Enzyme, FiniteDiff, LinearAlgebra, Lux, Optimization,
        OrdinaryDiffEq, Random, SciMLBase, SciMLSensitivity

    @testset "Forward-over-Reverse Hessian, HVP, Lux NeuralODE, and FBDF (issue #1644)" begin
        # Small ComponentArray ODE exercising default ForwardDiffSensitivity:
        # grad, full Hessian, and an SPD-damped Newton step.
        u0_oop = [1.0]
        tspan_oop = (0.0, 0.5)
        tsteps_oop = range(tspan_oop[1], tspan_oop[2], length = 6)
        p_oop = ComponentArray(a = [0.2], b = [0.4])
        ax_oop = getaxes(p_oop)
        v_oop = ComponentArray(a = [0.5], b = [-0.25])

        f_oop_1644(u, p, t) = [p.a[1] * u[1] + p.b[1] * tanh(u[1])]

        prob_probe = ODEProblem(f_oop_1644, u0_oop, tspan_oop, p_oop)
        tun_probe, repack_probe, _ = SciMLSensitivity.SciMLStructures.canonicalize(
            SciMLSensitivity.SciMLStructures.Tunable(), p_oop
        )
        @test SciMLSensitivity._enzyme_originator_vjp(
            prob_probe, u0_oop, tun_probe, repack_probe, p_oop
        ) isa EnzymeVJP
        @test SciMLSensitivity._repack_enzyme_cotangent(p_oop, [1.0, 2.0]) ==
            [1.0, 2.0]

        adtype = Optimization.AutoEnzyme(;
            mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
        )

        loss_default = function (x, _)
            prob = ODEProblem(f_oop_1644, u0_oop, tspan_oop, x)
            sol = solve(
                prob, Tsit5();
                saveat = tsteps_oop, abstol = 1.0e-9, reltol = 1.0e-9
            )
            return sum(abs2, Array(sol))
        end

        optf = Optimization.instantiate_function(
            Optimization.OptimizationFunction(loss_default, adtype),
            p_oop, adtype, SciMLBase.NullParameters();
            g = true, h = true
        )

        g = zero(p_oop)
        optf.grad(g, p_oop)
        g_fd = FiniteDiff.finite_difference_gradient(
            x -> loss_default(ComponentVector(x, ax_oop), nothing), collect(p_oop)
        )
        @test norm(collect(g) - g_fd) / norm(g_fd) < 1.0e-5

        H_fd = FiniteDiff.finite_difference_hessian(
            x -> loss_default(ComponentVector(x, ax_oop), nothing), collect(p_oop)
        )
        H = zeros(length(p_oop), length(p_oop))
        optf.hess(H, p_oop)
        @test norm(H - H_fd) / norm(H_fd) < 1.0e-4
        λ_damp = max(0.0, -eigmin(Symmetric(H))) + 1.0
        step_oop = -((H + λ_damp * I) \ collect(g))
        l0_oop = loss_default(p_oop, nothing)
        @test loss_default(
            ComponentVector(collect(p_oop) .+ 0.25 .* step_oop, ax_oop), nothing
        ) < l0_oop

        # Verify GaussAdjoint(EnzymeVJP()) forward-over-reverse HVP with non-const
        # module-level globals (as in second_order_adjoints.md).
        mod_glob = @eval module $(gensym(:Issue1644NonConstGlobals))
        using ComponentArrays, Enzyme, Optimization, OrdinaryDiffEq, SciMLSensitivity
        u0 = [1.0]
        tspan = (0.0, 0.5)
        tsteps = range(tspan[1], tspan[2], length = 6)
        f_ode(u, p, t) = [p.a[1] * u[1] + p.b[1] * tanh(u[1])]
        function loss(x, _)
            prob = ODEProblem(f_ode, u0, tspan, x)
            sol = solve(
                prob, Tsit5();
                saveat = tsteps, abstol = 1.0e-9, reltol = 1.0e-9,
                sensealg = GaussAdjoint(autojacvec = EnzymeVJP()),
            )
            return sum(abs2, Array(sol))
        end
        end

        optf_glob = Optimization.instantiate_function(
            Optimization.OptimizationFunction(mod_glob.loss, adtype),
            p_oop, adtype, SciMLBase.NullParameters();
            g = true, hv = true
        )
        g_glob = zero(p_oop)
        optf_glob.grad(g_glob, p_oop)
        g_fd_glob = FiniteDiff.finite_difference_gradient(
            x -> mod_glob.loss(ComponentVector(x, ax_oop), nothing), collect(p_oop)
        )
        @test norm(collect(g_glob) - g_fd_glob) / norm(g_fd_glob) < 1.0e-4

        H_fd_glob = FiniteDiff.finite_difference_hessian(
            x -> mod_glob.loss(ComponentVector(x, ax_oop), nothing), collect(p_oop)
        )
        hv_glob = zero(p_oop)
        optf_glob.hv(hv_glob, p_oop, v_oop)
        @test norm(collect(hv_glob) - H_fd_glob * collect(v_oop)) /
            norm(H_fd_glob * collect(v_oop)) < 1.0e-4

        # Shortened Float32 Lux NeuralODE + ComponentArray + GaussAdjoint(EnzymeVJP())
        # gradient check (full second-order Newton runs in second_order_adjoints.md).
        rng = MersenneTwister(1234)
        u0_nn = Float32[2.0, 0.0]
        tspan_nn = (0.0f0, 0.5f0)
        tsteps_nn = range(tspan_nn[1], tspan_nn[2], length = 6)
        ode_data = Array(
            solve(
                ODEProblem(
                    (du, u, p, t) -> (du .= ((u .^ 3)' * Float32[-0.1 2.0; -2.0 -0.1])'),
                    u0_nn, tspan_nn
                ),
                Tsit5(); saveat = tsteps_nn
            )
        )
        dudt_nn = Lux.Chain(x -> x .^ 3, Lux.Dense(2, 4, tanh), Lux.Dense(4, 2))
        ps_nn_raw, st_nn = Lux.setup(rng, dudt_nn)
        ps_nn = ComponentArray(ps_nn_raw)
        ax_nn = getaxes(ps_nn)
        loss_nn = function (x, _)
            prob = ODEProblem((u, p, t) -> dudt_nn(u, p, st_nn)[1], u0_nn, tspan_nn, x)
            sol = solve(
                prob, Tsit5();
                saveat = tsteps_nn, sensealg = GaussAdjoint(autojacvec = EnzymeVJP())
            )
            return sum(abs2, ode_data .- Array(sol))
        end
        optf_nn = Optimization.instantiate_function(
            Optimization.OptimizationFunction(loss_nn, adtype),
            ps_nn, adtype, SciMLBase.NullParameters();
            g = true
        )
        g_nn = zero(ps_nn)
        optf_nn.grad(g_nn, ps_nn)
        g_nn_fd = FiniteDiff.finite_difference_gradient(
            x -> loss_nn(ComponentVector(x, ax_nn), nothing),
            collect(ps_nn);
            relstep = 1.0f-3,
        )
        @test norm(collect(g_nn) - g_nn_fd) / norm(g_nn_fd) < 1.0e-2

        # Implicit FBDF with AutoSpecialize + AutoEnzyme (brusselator.md regression).
        function f_stiff!(du, u, p, t)
            du[1] = -p.a * u[1] + p.b * u[2]
            du[2] = p.a * u[1] - (p.b + 1.0f0) * u[2]
            return nothing
        end
        p_stiff = ComponentArray(a = 1.0f0, b = 0.5f0)
        prob_stiff = ODEProblem(f_stiff!, Float32[1.0, 0.0], (0.0f0, 0.5f0), p_stiff)
        loss_stiff = function (x, _)
            sol = solve(
                remake(prob_stiff; p = x), FBDF();
                saveat = 0.25f0, abstol = 1.0f-6, reltol = 1.0f-6
            )
            return sum(abs2, Array(sol))
        end
        optf_stiff = Optimization.instantiate_function(
            Optimization.OptimizationFunction(loss_stiff, adtype),
            p_stiff, adtype, SciMLBase.NullParameters();
            g = true
        )
        g_stiff = zero(p_stiff)
        optf_stiff.grad(g_stiff, p_stiff)
        g_stiff_ref = FiniteDiff.finite_difference_gradient(
            x -> sum(
                t -> sum(abs2, exp([-x[1] x[2]; x[1] -(x[2] + 1.0)] * t) * [1.0, 0.0]),
                (0.0, 0.25, 0.5)
            ),
            Float64.(collect(p_stiff)),
        )
        @test Float64.(collect(g_stiff)) ≈ g_stiff_ref rtol = 1.0e-3
    end
end
