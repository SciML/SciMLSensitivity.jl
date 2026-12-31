using Test, SciMLSensitivity, Enzyme, Reactant

# Test that VJP choice types are treated as inactive by Enzyme
# This addresses issue #1225 where sensealg in ODEProblem constructor would fail
# because Enzyme tried to differentiate through VJP choice objects

@testset "Enzyme VJP Choice Inactive Types" begin

    # Test 1: Basic test that VJP objects can be stored in data structures during Enzyme differentiation
    @testset "VJP types in data structures" begin
        vjp = EnzymeVJP()

        function test_func(x)
            # Store the VJP in a data structure (this would fail without inactive rules)
            data = (value = x[1] + x[2], vjp = vjp)
            return data.value * 2.0
        end

        x = [1.0, 2.0]
        dx = Enzyme.make_zero(x)

        # This should not throw an error
        @test_nowarn Enzyme.autodiff(
            Enzyme.Reverse, test_func, Enzyme.Active, Enzyme.Duplicated(x, dx)
        )
        @test dx ≈ [2.0, 2.0]
    end

    # Test 2: Test different VJP choice types are inactive
    @testset "Different VJP types inactive" begin
        vjp_types = [EnzymeVJP(), ZygoteVJP(), ReverseDiffVJP(), TrackerVJP(), ReactantVJP()]

        for vjp in vjp_types
            function test_func(x)
                data = (value = x[1] * x[2], vjp = vjp)
                return data.value + 1.0
            end

            x = [2.0, 3.0]
            dx = Enzyme.make_zero(x)

            @test_nowarn Enzyme.autodiff(
                Enzyme.Reverse, test_func, Enzyme.Active, Enzyme.Duplicated(x, dx)
            )
        end
    end

    # Test 3: Sensitivity algorithms with VJP choices can be stored in tuples
    @testset "Sensitivity algorithm with VJP in data structure" begin
        sensealg = BacksolveAdjoint(autojacvec = EnzymeVJP())

        function test_func(x)
            data = (value = x[1] * x[2], alg = sensealg)
            return data.value
        end

        x = [3.0, 4.0]
        dx = Enzyme.make_zero(x)

        @test_nowarn Enzyme.autodiff(
            Enzyme.Reverse, test_func, Enzyme.Active, Enzyme.Duplicated(x, dx)
        )
        @test dx ≈ [4.0, 3.0]
    end

    # Test 4: `automatic_sensealg_choice` and `_enzyme_originator_vjp` are inactive to Enzyme.
    # The sensealg selection probes candidate VJP backends inside try/catch and
    # returns a discrete algorithm choice, so it must not be differentiated. This
    # is required for forward-over-reverse (nested Enzyme), where the outer
    # forward pass would otherwise type-analyze the Union-typed probing code and
    # fail with an IllegalTypeAnalysisException (SciMLSensitivity issue #1427).
    @testset "automatic_sensealg_choice inactive" begin
        @test Enzyme.EnzymeRules.inactive(SciMLSensitivity.automatic_sensealg_choice) ===
            nothing
        @test Enzyme.EnzymeRules.inactive(SciMLSensitivity._enzyme_originator_vjp) ===
            nothing
        @test Base.isconst(SciMLSensitivity, :AbstractGAdjoint)
    end

    # Test 5: Custom interpolation, duplicate-time callbacks, checkpointed GaussAdjoint,
    # and automatic EnzymeVJP selection (runs on all supported Julia versions).
    @testset "Custom interpolation, callbacks, checkpointing, and automatic EnzymeVJP" begin
        using ComponentArrays, DiffEqCallbacks, FiniteDiff, ForwardDiff, LinearAlgebra,
            OrdinaryDiffEq, SciMLBase, SciMLStructures

        # Custom AbstractDiffEqInterpolation carrying a `.f` field must be preserved
        # intact by the adjoint solve path.
        struct KernelInterp1644{F, I} <: SciMLBase.AbstractDiffEqInterpolation
            f::F
            inner::I
        end
        (ki::KernelInterp1644)(args...; kwargs...) = ki.inner(args...; kwargs...)
        struct KernelAlg1644 <: SciMLBase.AbstractODEAlgorithm end
        function SciMLBase.__solve(
                prob::ODEProblem, alg::KernelAlg1644; kwargs...
            )
            sol = SciMLBase.__solve(prob, Tsit5(); kwargs...)
            if !(prob.f.f isa SciMLSensitivity.SensitivityFunction)
                return SciMLBase.build_solution(
                    prob, alg, sol.t, sol.u;
                    interp = KernelInterp1644(prob.f, sol.interp),
                    dense = sol.dense, retcode = sol.retcode
                )
            end
            return sol
        end

        f_k(u, p, t) = -p[1] .* u
        prob_k = ODEProblem(f_k, [1.0], (0.0, 2.0), [1.0])
        sol_k = solve(prob_k, KernelAlg1644(); abstol = 1.0e-9, reltol = 1.0e-9)
        @test sol_k.interp isa KernelInterp1644
        g_k = Enzyme.gradient(
            Enzyme.set_runtime_activity(Enzyme.Reverse),
            p -> solve(
                ODEProblem(f_k, [1.0], (0.0, 2.0), p), KernelAlg1644();
                sensealg = GaussAdjoint(autojacvec = EnzymeVJP()),
                abstol = 1.0e-9, reltol = 1.0e-9
            ).u[end][1],
            [1.0],
        )[1]
        @test g_k[1] ≈ -2.0 * exp(-2.0) rtol = 1.0e-4

        # Duplicate save times (from a callback saving both sides of a jump) and
        # repeated adjoint calls sharing the same user callback object must isolate
        # callback state and match finite differences.
        f_cb(u, p, t) = [p[1] * u[1] + p[2] * u[2], -p[1] * u[2]]
        cb_jump = PresetTimeCallback(
            [0.25], integrator -> (integrator.u[1] += 0.5 * integrator.p[1])
        )
        sol_cb_check = solve(
            ODEProblem(f_cb, [1.0, 0.5], (0.0, 0.5), [0.3, -0.2]), Tsit5();
            callback = cb_jump, save_everystep = false, abstol = 1.0e-9, reltol = 1.0e-9
        )
        @test count(==(0.25), sol_cb_check.t) == 2
        for sensealg in (
                GaussAdjoint(autojacvec = EnzymeVJP()),
                InterpolatingAdjoint(autojacvec = EnzymeVJP()),
            )
            loss_cb = function (p)
                prob = ODEProblem(f_cb, [1.0, 0.5], (0.0, 0.5), p)
                sol = solve(
                    prob, Tsit5();
                    callback = cb_jump, save_everystep = false, sensealg,
                    abstol = 1.0e-9, reltol = 1.0e-9
                )
                return sum(abs2, Array(sol))
            end
            for p_test in ([0.3, -0.2], [0.6, -0.5])
                g_cb = Enzyme.gradient(
                    Enzyme.set_runtime_activity(Enzyme.Reverse),
                    Enzyme.Const(loss_cb), p_test
                )[1]
                g_cb_fd = FiniteDiff.finite_difference_gradient(loss_cb, p_test)
                @test norm(g_cb - g_cb_fd) / norm(g_cb_fd) < 1.0e-4
            end
        end

        # Empty solve callback overrides (`nothing` and `CallbackSet()`) with
        # `merge_callbacks = false` must suppress a problem callback without
        # breaking Enzyme differentiation; omitting the override preserves the jump.
        f_sup(u, p, t) = -p[1] .* u
        cb_sup = PresetTimeCallback([0.5], integrator -> (integrator.u[1] += 1.0))
        prob_sup = ODEProblem(
            f_sup, [1.0], (0.0, 1.0), [2.0];
            callback = cb_sup, abstol = 1.0e-10, reltol = 1.0e-10
        )
        for cb_override in (nothing, CallbackSet())
            loss_sup = p -> solve(
                prob_sup, Tsit5();
                p, callback = cb_override, merge_callbacks = false,
                abstol = 1.0e-10, reltol = 1.0e-10
            ).u[end][1]
            @test loss_sup([2.0]) ≈ exp(-2.0) rtol = 1.0e-7
            g_sup = Enzyme.gradient(
                Enzyme.set_runtime_activity(Enzyme.Reverse),
                Enzyme.Const(loss_sup), [2.0]
            )[1]
            @test g_sup[1] ≈ -exp(-2.0) rtol = 1.0e-5
        end
        @test solve(prob_sup, Tsit5(); abstol = 1.0e-10, reltol = 1.0e-10).u[end][1] ≈
            exp(-2.0) + exp(-1.0) rtol = 1.0e-7

        # Non-AbstractArray SciMLStructure wrapping ForwardDiff.Dual tunables must
        # retain state promotion in Enzyme split-forward solves.
        struct DualStruct1644{T}
            v::T
        end
        SciMLStructures.isscimlstructure(::DualStruct1644) = true
        SciMLStructures.ismutablescimlstructure(::DualStruct1644) = false
        SciMLStructures.hasportion(::SciMLStructures.Tunable, ::DualStruct1644) = true
        function SciMLStructures.canonicalize(::SciMLStructures.Tunable, p::DualStruct1644)
            return p.v, DualStruct1644, true
        end
        SciMLStructures.replace(::SciMLStructures.Tunable, ::DualStruct1644, v) =
            DualStruct1644(v)
        d2 = ForwardDiff.Dual{Nothing}(2.0, 1.0)
        function _split_forward_primal(f, pval)
            prob = ODEProblem(f, [1.0], (0.0, 1.0), pval)
            fn = p -> solve(
                prob, Tsit5(); p, abstol = 1.0e-10, reltol = 1.0e-10
            ).u[end][1]
            fwd, _ = Enzyme.autodiff_thunk(
                Enzyme.set_runtime_activity(Enzyme.ReverseSplitWithPrimal),
                Enzyme.Const{typeof(fn)},
                Enzyme.Active,
                Enzyme.Duplicated{typeof(pval)}
            )
            dp = Enzyme.make_zero(pval)
            _, primal = fwd(Enzyme.Const(fn), Enzyme.Duplicated(pval, dp))
            return primal
        end
        primal_vec = _split_forward_primal((u, p, t) -> -p[1] .* u, [d2])
        primal_struct = _split_forward_primal(
            (u, p, t) -> -p.v[1] .* u, DualStruct1644([d2])
        )
        @test ForwardDiff.value(primal_struct) ≈ exp(-2.0) rtol = 1.0e-7
        @test ForwardDiff.partials(primal_struct, 1) ≈ -exp(-2.0) rtol = 1.0e-7
        @test primal_struct ≈ primal_vec rtol = 1.0e-10

        # Automatic EnzymeVJP selection through public `solve` (>100 states + tunables,
        # no explicit `sensealg`) and clean `nothing` fallback when the probe declines.
        p_large = fill(0.01, 104)
        u0_large = [1.0, 0.5]
        function f_large(u, p, t)
            s = sum(p)
            return [s * u[1] - p[1] * u[2], p[2] * u[1] - s * u[2]]
        end
        loss_large = function (p)
            prob = ODEProblem(f_large, u0_large, (0.0, 0.5), p)
            sol = solve(prob, Tsit5(); saveat = 0.25, abstol = 1.0e-9, reltol = 1.0e-9)
            return sum(abs2, Array(sol))
        end
        g_large = Enzyme.gradient(
            Enzyme.set_runtime_activity(Enzyme.Reverse),
            Enzyme.Const(loss_large), p_large
        )[1]
        g_large_fd = FiniteDiff.finite_difference_gradient(loss_large, p_large)
        @test norm(g_large - g_large_fd) / norm(g_large_fd) < 1.0e-4

        prob_iip = ODEProblem((du, u, p, t) -> (du .= p[1] .* u), [1.0], (0.0, 0.5), [0.2])
        @test SciMLSensitivity._enzyme_originator_vjp(
            prob_iip, prob_iip.u0, prob_iip.p, identity, prob_iip.p
        ) === nothing
        prob_fail = ODEProblem(
            (u, p, t) -> error("unsupported"), [1.0], (0.0, 0.5), [0.2]
        )
        @test SciMLSensitivity._enzyme_originator_vjp(
            prob_fail, prob_fail.u0, prob_fail.p, identity, prob_fail.p
        ) === nothing

        # Checkpointed GaussAdjoint gradient accuracy.
        u0_chk = [1.0, 0.5]
        tspan_chk = (0.0, 0.5)
        tsteps_chk = range(tspan_chk[1], tspan_chk[2], length = 6)
        p_chk = ComponentArray(a = [0.2, -0.3], b = [0.4, -0.1])
        ax_chk = getaxes(p_chk)
        function f_chk(u, p, t)
            return [
                p.a[1] * u[1] + p.b[1] * tanh(u[2]),
                p.a[2] * u[2] + p.b[2] * u[1]^2,
            ]
        end
        prob_chk = ODEProblem(f_chk, u0_chk, tspan_chk, p_chk)
        sol_chk = solve(prob_chk, Tsit5(); abstol = 1.0e-9, reltol = 1.0e-9)
        _, dp_chk = adjoint_sensitivities(
            sol_chk, Tsit5();
            t = collect(tsteps_chk),
            dgdu_discrete = (out, u, p, t, i) -> (out .= 2 .* u),
            sensealg = GaussAdjoint(autojacvec = EnzymeVJP(), checkpointing = true),
            abstol = 1.0e-9, reltol = 1.0e-9,
        )
        g_fd_chk = FiniteDiff.finite_difference_gradient(
            x -> sum(
                abs2,
                Array(
                    solve(
                        ODEProblem(f_chk, u0_chk, tspan_chk, ComponentVector(x, ax_chk)),
                        Tsit5();
                        saveat = tsteps_chk, abstol = 1.0e-9, reltol = 1.0e-9
                    )
                )
            ),
            collect(p_chk),
        )
        @test norm(vec(dp_chk) - g_fd_chk) / norm(g_fd_chk) < 1.0e-5
    end
end
