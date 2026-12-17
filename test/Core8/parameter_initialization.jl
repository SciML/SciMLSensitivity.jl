using ModelingToolkit
using ModelingToolkit: t_nounits as t, D_nounits as D
using SymbolicIndexingInterface
using SciMLStructures
import SymbolicIndexingInterface as SII
import SciMLStructures as SS
import ModelingToolkit as MTK
using SciMLSensitivity
using OrdinaryDiffEq
using Tracker
using Enzyme
using ForwardDiff
using FiniteDiff
using Functors: Functors
using LinearAlgebra: Diagonal, I, UniformScaling
using Zygote
import SciMLBase
using Test

@parameters σ ρ β
@variables x(t) y(t) z(t) w(t)

eqs = [
    D(D(x)) ~ σ * (y - x),
    D(y) ~ x * (ρ - z) - y,
    D(z) ~ x * y - β * z,
    w ~ x + y + z + 2 * β,
]

@mtkbuild sys = ODESystem(
    eqs, t, __legacy_defaults__ = [ρ => missing], guesses = [ρ => 10.0],
)

u0 = [
    D(x) => 2.0,
    x => 1.0,
    y => 0.0,
    z => 0.0,
]

p = [
    σ => 28.0,
    ρ => 10.0,
    β => 8 / 3,
]

tspan = (0.0, 100.0)
prob = ODEProblem(sys, u0, tspan, p, jac = true)
sol = solve(prob, Tsit5())

tunables, repack, _ = SS.canonicalize(SS.Tunable(), parameter_values(prob))

@testset "Adjoint through Parameter Initialization" begin
    @testset "Adjoint through Prob" begin
        sensealg = SciMLSensitivity.GaussAdjoint(
            autojacvec = SciMLSensitivity.EnzymeVJP(),
        )
        gs_prob = Tracker.gradient(tunables) do tunables
            new_prob = remake(prob; p = repack(tunables))
            sol = solve(new_prob; sensealg)
            sum(sol)
        end
        @test any(!iszero, gs_prob[1])

        gs_prob2 = Tracker.gradient(tunables) do tunables
            new_prob = remake(prob; p = repack(tunables))
            sol = solve(
                new_prob; sensealg,
                initializealg = SciMLBase.OverrideInit(), abstol = 1.0e-6,
            )
            o = sol[w]
            o[2]
        end
        @test any(!iszero, gs_prob2[1])
    end

    # Exercises the EnzymeOriginator method of `_init_originator_gradient`
    # via a full ODE solve under `GaussAdjoint(EnzymeVJP())`. We use the
    # idiomatic Enzyme pattern (mirroring the SCC-init rewrite in #1454):
    # express the loss as a plain function whose captured mutable state
    # (the `ODEProblem`) is passed as an explicit `Duplicated` argument,
    # and reconstruct `repack` *inside* the loss from the duplicated
    # `prob_` so its captured parameter template shares the Enzyme
    # shadow. `Const(loss)` annotates the function and
    # `set_runtime_activity(Reverse)` tolerates runtime-activity
    # transitions through MTK's `remake` path.
    #
    # Residual blocker: `Enzyme.autodiff` enters the `GaussAdjoint`
    # `_concrete_solve_adjoint` rule, which calls
    # `_init_originator_gradient` to differentiate the parameter-init
    # `tunables -> new_u0` mapping. That helper currently invokes
    # `Enzyme.gradient(Enzyme.Reverse, Const(init_loss), tunables)`
    # without `set_runtime_activity`, so the inner Enzyme call still
    # raises `EnzymeRuntimeActivityError` at the MTK init `remake`. The
    # outer-call activity setting doesn't propagate into that nested
    # gradient. Fixing this requires teaching
    # `_init_originator_gradient(::EnzymeOriginator, ...)` to wrap with
    # `set_runtime_activity(Reverse)` (or use `autodiff` + `Duplicated`
    # itself); both are outside this test file's scope. When that lifts,
    # flipping `@test_broken` → `@test` is the only change needed here.
    @testset "Adjoint through Prob (Enzyme)" begin
        function enzyme_loss(t, prob_)
            _, repack_, _ = SS.canonicalize(
                SS.Tunable(), parameter_values(prob_),
            )
            new_prob = remake(prob_; p = repack_(t))
            sensealg = SciMLSensitivity.GaussAdjoint(
                autojacvec = SciMLSensitivity.EnzymeVJP(),
            )
            sol = solve(new_prob; sensealg)
            return sum(sol)
        end
        @test begin
            dprob = Enzyme.make_zero(prob)
            dtunables = zero(tunables)
            Enzyme.autodiff(
                Enzyme.set_runtime_activity(Enzyme.Reverse),
                Enzyme.Const(enzyme_loss),
                Enzyme.Active,
                Enzyme.Duplicated(copy(tunables), dtunables),
                Enzyme.Duplicated(prob, dprob),
            )
            any(!iszero, dtunables)
        end
    end
end

@testset "Continuous adjoint initialization cotangents #1663" begin
    @parameters α1663 β1663
    @variables y1_1663(t) y2_1663(t) y3_1663(t)
    eqs1663 = [
        D(y1_1663) ~ -(α1663 + β1663) * y1_1663 + y2_1663,
        D(y2_1663) ~ -(α1663 + β1663) * y2_1663 + y3_1663,
        D(y3_1663) ~ -(α1663 + β1663) * y3_1663,
    ]
    sys1663 = mtkcompile(
        System(
            eqs1663, t; name = :sys1663,
            initial_conditions = [
                y1_1663 => α1663 * cos(0.1), y2_1663 => α1663 * cos(0.2),
                y3_1663 => α1663 * cos(0.3), α1663 => 1.2, β1663 => 2.1,
            ],
        )
    )
    prob1663 = ODEProblem(sys1663, nothing, (0.0, 1.0))
    set_p1663 = SII.setp_oop(prob1663, [α1663, β1663])
    p1663 = [1.2, 2.1]
    sensealgs1663 = (
        BacksolveAdjoint(autojacvec = ReverseDiffVJP(true)),
        InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)),
        QuadratureAdjoint(autojacvec = ReverseDiffVJP(true)),
        GaussAdjoint(autojacvec = ReverseDiffVJP(true)),
    )
    for sensealg in sensealgs1663
        loss_u0 = ps -> sum(
            Array(
                solve(
                    remake(prob1663; p = set_p1663(prob1663, ps)), Tsit5();
                    saveat = 0.1, abstol = 1.0e-8, reltol = 1.0e-8, sensealg,
                )
            )[:, 1]
        )
        fd_u0 = ForwardDiff.gradient(loss_u0, p1663)
        zg_u0 = only(Zygote.gradient(loss_u0, p1663))
        @test zg_u0 ≈ fd_u0 rtol = 1.0e-3

        loss_traj = ps -> sum(
            abs2,
            Array(
                solve(
                    remake(prob1663; p = set_p1663(prob1663, ps)), Tsit5();
                    saveat = 0.1, abstol = 1.0e-8, reltol = 1.0e-8, sensealg,
                )
            ),
        )
        fd_traj = ForwardDiff.gradient(loss_traj, p1663)
        zg_traj = only(Zygote.gradient(loss_traj, p1663))
        @test zg_traj ≈ fd_traj rtol = 1.0e-3
    end
end

@testset "Continuous adjoint initial-state passthrough" begin
    initprob = SciMLBase.NonlinearProblem((u, p) -> u, nothing)
    initdata = SciMLBase.OverrideInitData(initprob, nothing, nothing, nothing)
    f = ODEFunction((u, p, t) -> -p[1] .* u; initialization_data = initdata)
    prob = ODEProblem(f, [2.0, 3.0], (0.0, 1.0), [0.7])
    loss = u0 -> sum(
        solve(
            prob, Tsit5(); u0, saveat = [1.0], abstol = 1.0e-10,
            reltol = 1.0e-10, sensealg = InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)),
        ).u[end]
    )
    @test only(Zygote.gradient(loss, prob.u0)) ≈ fill(exp(-0.7), 2) rtol = 1.0e-7
end

struct MixedInitializationSystem end
SII.symbolic_container(::MixedInitializationSystem) = SII.SymbolCache()

function SciMLBase.remake_initialization_data(
        ::MixedInitializationSystem, f, u0, t0, p, newu0, newp,
        ::SciMLBase.RemakeInitializationDataContext,
    )
    return f.initialization_data
end

struct InitializedFunctorParams{A}
    a::A
end
Functors.@functor InitializedFunctorParams

struct InitializedTunableOnlyParams{A}
    a::A
end
SS.isscimlstructure(::InitializedTunableOnlyParams) = true
SS.ismutablescimlstructure(::InitializedTunableOnlyParams) = false
SS.hasportion(::SS.Tunable, ::InitializedTunableOnlyParams) = true
SS.hasportion(::SS.Initials, ::InitializedTunableOnlyParams) = false
function SS.canonicalize(::SS.Tunable, p::InitializedTunableOnlyParams)
    repack = let p = p
        newbuf -> SS.replace(SS.Tunable(), p, newbuf)
    end
    return copy(p.a), repack, false
end
function SS.replace(::SS.Tunable, p::InitializedTunableOnlyParams, newbuf)
    return InitializedTunableOnlyParams(collect(newbuf))
end

function fixed_initialization_data(new_u0, n)
    initprob = SciMLBase.NonlinearProblem((u, p) -> u, nothing, zeros(n))
    update = (initprob, prob) -> remake(initprob; p = new_u0(prob))
    return SciMLBase.OverrideInitData(
        initprob, update, SII.parameter_values, nothing; is_update_oop = Val(true)
    )
end

@testset "Continuous adjoint mixed initialization cotangents" begin
    u0, p = [3.0, 8.0], [2.0]
    initprob = SciMLBase.NonlinearProblem((u, p) -> u, nothing, [0.0, 0.0])
    update = (initprob, prob) -> remake(initprob; p = [prob.u0[1], 2 * prob.p[1]])
    initdata = SciMLBase.OverrideInitData(
        initprob, update, SII.parameter_values, nothing; is_update_oop = Val(true)
    )
    f = ODEFunction(
        (u, p, t) -> -0.7 .* u; sys = MixedInitializationSystem(),
        initialization_data = initdata,
    )
    prob = ODEProblem(f, u0, (0.0, 1.0), p)
    loss = function (u0, p)
        x, y = solve(
            prob, Tsit5(); u0, p, saveat = [1.0], abstol = 1.0e-10, reltol = 1.0e-10,
            sensealg = InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)),
        ).u[end]
        return 2 * x + 3 * y
    end
    du0, dp = Zygote.gradient(loss, u0, p)
    @test du0 ≈ exp(-0.7) .* [2.0, 0.0] rtol = 1.0e-7
    @test dp ≈ exp(-0.7) .* [6.0] rtol = 1.0e-7
end

@testset "Continuous adjoint mass-weighted initialization seed" begin
    sensealgs_mass = (
        InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)),
        GaussAdjoint(autojacvec = ReverseDiffVJP(true)),
        QuadratureAdjoint(autojacvec = ReverseDiffVJP(true)),
    )
    for mm in (I, Diagonal([2.0]))
        f = ODEFunction(
            (du, u, p, t) -> (du .= 0.0; nothing); mass_matrix = mm,
            sys = MixedInitializationSystem(),
            initialization_data = fixed_initialization_data(prob -> [prob.p[1]], 1),
        )
        prob = ODEProblem(f, [0.0], (0.0, 1.0), [3.0])
        for sensealg in sensealgs_mass
            loss = ps -> sum(
                solve(
                    prob, Rodas5P(); p = ps, saveat = [1.0], abstol = 1.0e-10,
                    reltol = 1.0e-10, sensealg,
                ).u[end]
            )
            @test only(Zygote.gradient(loss, [3.0])) ≈ [1.0] rtol = 1.0e-6
        end
    end
    uniform_prob = ODEProblem(
        ODEFunction(
            (du, u, p, t) -> (du .= 0.0; nothing);
            mass_matrix = UniformScaling(2.0),
        ),
        [0.0], (0.0, 1.0), [3.0],
    )
    @test SciMLSensitivity._differential_init_seed(uniform_prob, [0.5]) == [1.0]
    dae_prob = ODEProblem(
        ODEFunction(
            (du, u, p, t) -> (du .= 0.0; nothing);
            mass_matrix = Diagonal([2.0, 0.0]),
        ),
        [0.0, 0.0], (0.0, 1.0), [3.0],
    )
    @test SciMLSensitivity._differential_init_seed(dae_prob, [0.5, 3.0]) == [1.0, 0.0]
    diag_entries = [2.0, 0.0, -4.0, 0.5]
    diag_du0 = [0.5, 8.0, 0.25, 4.0]
    diag_prob = ODEProblem(
        ODEFunction(
            (du, u, p, t) -> (du .= 0.0; nothing);
            mass_matrix = Diagonal(diag_entries),
        ),
        zeros(4), (0.0, 1.0), [3.0],
    )
    @test SciMLSensitivity._differential_init_seed(diag_prob, diag_du0) ==
        [1.0, 0.0, -1.0, 2.0]
    diag_du0_row = reshape(diag_du0, 1, 4)
    @test SciMLSensitivity._differential_init_seed(diag_prob, diag_du0_row) ==
        reshape([1.0, 0.0, -1.0, 2.0], 1, 4)
    complex_prob = ODEProblem(
        ODEFunction(
            (du, u, p, t) -> (du .= 0.0; nothing);
            mass_matrix = Diagonal([2.0 + im, 0.0 + 0.0im]),
        ),
        zeros(ComplexF64, 2), (0.0, 1.0), [3.0],
    )
    @test SciMLSensitivity._differential_init_seed(
        complex_prob, ComplexF64[0.5, 9.0]
    ) == ComplexF64[1.0 - 0.5im, 0.0]
    dense_prob = ODEProblem(
        ODEFunction(
            (du, u, p, t) -> (du .= 0.0; nothing);
            mass_matrix = [1.0 2.0; 0.0 3.0],
        ),
        zeros(2), (0.0, 1.0), [3.0],
    )
    @test SciMLSensitivity._differential_init_seed(dense_prob, [0.5, 0.25]) == [0.5, 1.75]
    block_prob = ODEProblem(
        ODEFunction(
            (du, u, p, t) -> (du .= 0.0; nothing);
            mass_matrix = [0.0 0.0 0.0; 1.0 2.0 0.0; 0.0 3.0 4.0],
        ),
        zeros(3), (0.0, 1.0), [3.0],
    )
    @test SciMLSensitivity._differential_init_seed(block_prob, [9.0, 0.5, 0.25]) ==
        [0.0, 1.75, 1.0]
    n_diag = 4_000
    big_diag = fill(2.0, n_diag)
    big_diag[n_diag ÷ 2] = 0.0
    big_du0 = fill(0.5, n_diag)
    big_prob = ODEProblem(
        ODEFunction(
            (du, u, p, t) -> (du .= 0.0; nothing);
            mass_matrix = Diagonal(big_diag),
        ),
        zeros(n_diag), (0.0, 1.0),
    )
    SciMLSensitivity._differential_init_seed(big_prob, big_du0)
    SciMLSensitivity._differential_init_seed(big_prob, big_du0)
    big_seed = SciMLSensitivity._differential_init_seed(big_prob, big_du0)
    @test big_seed[1] == 1.0
    @test big_seed[n_diag ÷ 2] == 0.0
    @test big_seed[n_diag] == 1.0
    @test size(big_seed) == size(big_du0)
    diag_alloc = @allocated SciMLSensitivity._differential_init_seed(big_prob, big_du0)
    @test diag_alloc < (n_diag * n_diag * sizeof(Float64)) ÷ 100
end

@testset "Continuous adjoint initialized functor parameters" begin
    f = ODEFunction(
        (du, u, p, t) -> (du .= (-p.a[1]) .* u; nothing);
        sys = MixedInitializationSystem(),
        initialization_data = fixed_initialization_data(prob -> [2.0], 1),
    )
    prob = ODEProblem(f, [0.0], (0.0, 1.0), InitializedFunctorParams([0.7]))
    expected = [-2.0 * exp(-0.7)]
    loss_auto = a -> sum(
        solve(
            prob, Tsit5(); p = InitializedFunctorParams(a), saveat = [1.0],
            abstol = 1.0e-10, reltol = 1.0e-10,
        ).u[end]
    )
    @test only(Zygote.gradient(loss_auto, [0.7])) ≈ expected rtol = 1.0e-6
    loss_gauss = a -> sum(
        solve(
            prob, Tsit5(); p = InitializedFunctorParams(a), saveat = [1.0],
            abstol = 1.0e-10, reltol = 1.0e-10,
            sensealg = GaussAdjoint(autojacvec = ZygoteVJP()),
        ).u[end]
    )
    @test only(Zygote.gradient(loss_gauss, [0.7])) ≈ expected rtol = 1.0e-6
end

@testset "Continuous adjoint initialized tunable-only parameters" begin
    f = ODEFunction(
        (du, u, p, t) -> (du .= (-p.a[1]) .* u; nothing);
        sys = MixedInitializationSystem(),
        initialization_data = fixed_initialization_data(prob -> [2.0], 1),
    )
    p0 = InitializedTunableOnlyParams([0.7])
    prob = ODEProblem(f, [0.0], (0.0, 1.0), p0)
    loss = θ -> sum(
        solve(
            prob, Tsit5(); p = SS.replace(SS.Tunable(), p0, θ), saveat = [1.0],
            abstol = 1.0e-10, reltol = 1.0e-10,
            sensealg = InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)),
        ).u[end]
    )
    @test only(Zygote.gradient(loss, [0.7])) ≈ [-2.0 * exp(-0.7)] rtol = 1.0e-6
end

# u0 depends on parameters only through `initialization_eqs` (no remake u0(p) path).
@testset "Init-equation continuous adjoint cotangents" begin
    @parameters a_ie b_ie
    @variables x_ie(t) q_ie(t)
    sys_ie = mtkcompile(
        System(
            [D(x_ie) ~ -b_ie * x_ie + q_ie, D(q_ie) ~ -q_ie], t; name = :sys_ie,
            initial_conditions = [q_ie => 1.0, a_ie => 2.0, b_ie => 0.7],
            initialization_eqs = [x_ie^2 ~ a_ie], guesses = [x_ie => 1.0],
        )
    )
    prob_ie = ODEProblem(sys_ie, nothing, (0.0, 1.0))
    set_ie = SII.setp_oop(prob_ie, [a_ie, b_ie])
    get_x_ie = SII.getsym(prob_ie, x_ie)
    p_ie = [2.0, 0.7]
    sensealgs_ie = (
        InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)),
        BacksolveAdjoint(autojacvec = ReverseDiffVJP(true)),
        QuadratureAdjoint(autojacvec = ReverseDiffVJP(true)),
        GaussAdjoint(autojacvec = ReverseDiffVJP(true)),
    )
    for sensealg in sensealgs_ie
        sol_ie = ps -> solve(
            remake(prob_ie; p = set_ie(prob_ie, ps)), Tsit5();
            saveat = 0.1, abstol = 1.0e-10, reltol = 1.0e-10, sensealg,
        )
        loss_x0 = ps -> get_x_ie(sol_ie(ps))[1]
        fd_x0 = ForwardDiff.gradient(loss_x0, p_ie)
        zg_x0 = only(Zygote.gradient(loss_x0, p_ie))
        @test zg_x0 ≈ fd_x0 rtol = 1.0e-3

        loss_traj = ps -> sum(abs2, Array(sol_ie(ps)))
        fd_traj = ForwardDiff.gradient(loss_traj, p_ie)
        zg_traj = only(Zygote.gradient(loss_traj, p_ie))
        @test zg_traj ≈ fd_traj rtol = 1.0e-3
    end
end

# Algebraic variable fixed by initialization (DAE).
@testset "DAE init algebraic continuous adjoint cotangents" begin
    @parameters c_dae k_dae
    @variables xc_dae(t) z_dae(t)
    sys_dae = mtkcompile(
        System(
            [D(xc_dae) ~ -k_dae * xc_dae + z_dae, 0 ~ z_dae^3 + z_dae - c_dae * xc_dae],
            t; name = :sys_dae,
            initial_conditions = [xc_dae => 1.0, c_dae => 2.0, k_dae => 0.5],
            guesses = [z_dae => 0.5],
        )
    )
    prob_dae = ODEProblem(sys_dae, nothing, (0.0, 1.0))
    set_dae = SII.setp_oop(prob_dae, [c_dae, k_dae])
    p_dae = [2.0, 0.5]
    sensealgs_dae = (
        InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)),
        GaussAdjoint(autojacvec = ReverseDiffVJP(true)),
        QuadratureAdjoint(autojacvec = ReverseDiffVJP(true)),
    )
    for sensealg in sensealgs_dae
        loss = ps -> sum(
            abs2,
            Array(
                solve(
                    remake(prob_dae; p = set_dae(prob_dae, ps)), Rodas5P();
                    saveat = 0.1, abstol = 1.0e-10, reltol = 1.0e-10, sensealg,
                )
            ),
        )
        fd = FiniteDiff.finite_difference_gradient(loss, p_dae)
        zg = only(Zygote.gradient(loss, p_dae))
        @test zg ≈ fd rtol = 1.0e-3
    end
end

# F: differential IC depends on p (xc0 = 0.5c); algebraic z from init.
@testset "DAE differential x0(p) continuous adjoint cotangents" begin
    @parameters c_f k_f
    @variables xc_f(t) z_f(t)
    sys_f = mtkcompile(
        System(
            [D(xc_f) ~ -k_f * xc_f + z_f, 0 ~ z_f^3 + z_f - c_f * xc_f],
            t; name = :sys_f,
            initial_conditions = [xc_f => 0.5 * c_f, c_f => 2.0, k_f => 0.5],
            guesses = [z_f => 0.5],
        )
    )
    prob_f = ODEProblem(sys_f, nothing, (0.0, 1.0))
    set_f = SII.setp_oop(prob_f, [c_f, k_f])
    get_z_f = SII.getsym(prob_f, z_f)
    p_f = [2.0, 0.5]
    W = [1.0 0.3; -0.7 2.0]
    lossW(A) = sum((W * A) .^ 2) + sum(sin, A)
    sensealgs_f = (
        InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)),
        GaussAdjoint(autojacvec = ReverseDiffVJP(true)),
        QuadratureAdjoint(autojacvec = ReverseDiffVJP(true)),
    )
    for sensealg in sensealgs_f
        # t0 observed, weighted nonlinear traj loss
        loss_t0 = ps -> lossW(
            Array(
                solve(
                    remake(prob_f; p = set_f(prob_f, ps)), Rodas5P();
                    saveat = 0.1, abstol = 1.0e-10, reltol = 1.0e-10, sensealg,
                )
            ),
        )
        fd_t0 = FiniteDiff.finite_difference_gradient(loss_t0, p_f)
        zg_t0 = only(Zygote.gradient(loss_t0, p_f))
        @test zg_t0 ≈ fd_t0 rtol = 1.0e-3

        # t0 not observed
        loss_no = ps -> lossW(
            Array(
                solve(
                    remake(prob_f; p = set_f(prob_f, ps)), Rodas5P();
                    saveat = 0.1:0.1:1.0, abstol = 1.0e-10, reltol = 1.0e-10,
                    sensealg,
                )
            ),
        )
        fd_no = FiniteDiff.finite_difference_gradient(loss_no, p_f)
        zg_no = only(Zygote.gradient(loss_no, p_f))
        @test zg_no ≈ fd_no rtol = 1.0e-3

        # loss on algebraic state only at t=1
        loss_z = ps -> get_z_f(
            solve(
                remake(prob_f; p = set_f(prob_f, ps)), Rodas5P();
                saveat = [1.0], abstol = 1.0e-10, reltol = 1.0e-10, sensealg,
            )
        )[end]^2
        fd_z = FiniteDiff.finite_difference_gradient(loss_z, p_f)
        zg_z = only(Zygote.gradient(loss_z, p_f))
        @test zg_z ≈ fd_z rtol = 1.0e-3
    end
end

function autodespecialized_rhs!(du, u, p, t)
    du[1] = -p[1] * u[1]
    return nothing
end

@testset "Adjoint with despecialized parameters" begin
    function loss(p)
        prob = ODEProblem{true, SciMLBase.AutoDespecialize}(
            autodespecialized_rhs!, [1.0], (0.0, 1.0), p
        )
        sol = solve(
            prob, Tsit5();
            sensealg = GaussAdjoint(autojacvec = EnzymeVJP()),
            abstol = 1.0e-10, reltol = 1.0e-10,
            saveat = [0.0, 1.0], save_everystep = false,
        )
        return sum(sol)
    end

    grad = only(Zygote.gradient(loss, [0.5]))
    @test only(grad) ≈ -exp(-0.5) rtol = 1.0e-6
end

# https://github.com/SciML/SciMLSensitivity.jl/issues/1582
# `ForwardDiffSensitivity` (the default here: length(u0) + length(tunables) <= 100)
# seeds `u0` duals, but a problem carrying initialization data re-derives `u0`
# from `p` during `remake`. If the seed is discarded the whole `du0` is zero, and
# every `Initial(x)` gradient silently vanishes.
@testset "Gradients w.r.t. `Initial` parameters (#1582)" begin
    @parameters m2 = 1.5 d2 = 9.0
    @variables s2(t) = 1.0 v2(t) = 1.0
    initsys = mtkcompile(
        System([D(s2) ~ v2, m2 * D(v2) ~ 1 - d2 * v2], t; name = :initmodel)
    )
    initprob = ODEProblem(initsys, [], (0.0, 1.0))
    set_v0 = SII.setp_oop(initprob, [Initial(initsys.v2)])
    get_s = SII.getsym(initprob, initsys.s2)

    initloss = function (x)
        sol = solve(remake(initprob; p = set_v0(initprob, x)), Tsit5(); saveat = 0.02)
        return sum(abs2, get_s(sol))
    end

    x0 = [1.1]
    @test SciMLSensitivity.automatic_sensealg_choice(
        initprob, state_values(initprob), parameter_values(initprob), false, nothing
    ) isa ForwardDiffSensitivity

    reference = ForwardDiff.gradient(initloss, x0)
    @test !iszero(only(reference))
    @test Zygote.gradient(initloss, x0)[1] ≈ reference rtol = 1.0e-5

    # The true adjoints reach the same value through `du0`.
    for sensealg in (InterpolatingAdjoint(), GaussAdjoint(), QuadratureAdjoint())
        g = Zygote.gradient(
            x -> sum(
                abs2,
                get_s(
                    solve(
                        remake(initprob; p = set_v0(initprob, x)), Tsit5();
                        saveat = 0.02, sensealg
                    )
                )
            ),
            x0
        )[1]
        @test g ≈ reference rtol = 1.0e-5
    end
end
