using OrdinaryDiffEq
using SciMLSensitivity
using SparseArrays: issparse, nnz
using Test, Random
using Zygote

@testset "LSS" begin
    @info "LSS"
    @testset "Stationary trajectory" begin
        stationary!(du, u, p, t) = fill!(du, zero(eltype(du)))
        g(u, p, t) = sum(u)
        for T in (Float64, BigFloat)
            prob = ODEProblem(stationary!, ones(T, 3), (zero(T), one(T)), ones(T, 1))
            sol = solve(prob, Tsit5(); saveat = T(0.25))
            dilation = SciMLSensitivity.TimeDilation(one(T))
            for regularizer in (
                    dilation, SciMLSensitivity.CosWindowing(), SciMLSensitivity.Cos2Windowing(),
                )
                lss = ForwardLSSProblem(sol, ForwardLSS(; LSSregularizer = regularizer, g))
                @test iszero(only(shadow_forward(lss)))
            end
            adjoint = AdjointLSSProblem(sol, AdjointLSS(; LSSregularizer = dilation, g))
            @test iszero(only(shadow_adjoint(adjoint)))
            zero_penalty = SciMLSensitivity.TimeDilation(zero(T))
            @test_throws ArgumentError ForwardLSSProblem(
                sol, ForwardLSS(; LSSregularizer = zero_penalty, g)
            )
        end
    end

    @testset "Lorenz single parameter" begin
        function lorenz!(du, u, p, t)
            du[1] = 10 * (u[2] - u[1])
            du[2] = u[1] * (p[1] - u[3]) - u[2]
            du[3] = u[1] * u[2] - (8 // 3) * u[3]
        end

        p = [28.0]
        tspan_attractor = (30.0, 50.0)
        u0_attractor = [-2.259143724332269, -2.47457604992522, 18.939914218990612]
        prob_attractor = ODEProblem(lorenz!, u0_attractor, tspan_attractor, p)
        sol_attractor = solve(
            prob_attractor, Vern9(), abstol = 1.0e-14, reltol = 1.0e-14,
            saveat = 0.01
        )

        g(u, p, t) = u[end]
        function dg(out, u, p, t, i = nothing)
            fill!(out, zero(eltype(u)))
            out[end] = one(eltype(u))
        end
        lss_problem1 = ForwardLSSProblem(sol_attractor, ForwardLSS(; g))
        lss_problem1a = ForwardLSSProblem(
            sol_attractor, ForwardLSS(; g),
            dgdu_continuous = dg
        )
        lss_problem2 = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.Cos2Windowing(),
                g
            )
        )
        lss_problem2a = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(LSSregularizer = SciMLSensitivity.Cos2Windowing()),
            dgdu_continuous = dg
        )
        lss_problem3 = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            )
        )
        lss_problem3a = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            dgdu_continuous = dg
        ) #ForwardLSS with time dilation requires knowledge of g

        adjointlss_problem = AdjointLSSProblem(
            sol_attractor,
            AdjointLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            )
        )
        adjointlss_problem_a = AdjointLSSProblem(
            sol_attractor,
            AdjointLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            dgdu_continuous = dg
        )

        res1 = shadow_forward(lss_problem1)
        res1a = shadow_forward(lss_problem1a)
        res2 = shadow_forward(lss_problem2)
        res2a = shadow_forward(lss_problem2a)
        res3 = shadow_forward(lss_problem3)
        res3a = shadow_forward(lss_problem3a)

        res4 = shadow_adjoint(adjointlss_problem)
        res4a = shadow_adjoint(adjointlss_problem_a)

        @test res1[1] ≈ 1 atol = 1.0e-1
        @test res2[1] ≈ 1 atol = 2.0e-1
        @test res3[1] ≈ 1 atol = 5.0e-2

        @test res1 ≈ res1a atol = 1.0e-10
        @test res2 ≈ res2a atol = 1.0e-10
        @test res3 ≈ res3a atol = 1.0e-10
        @test res3 ≈ res4 atol = 1.0e-10
        @test res3 ≈ res4a atol = 1.0e-10

        # E! populates one state-sized block per interval. All off-block entries are zero.
        sol_short = solve(
            prob_attractor, Vern9(), abstol = 1.0e-14, reltol = 1.0e-14,
            saveat = 0.02, tspan = (30.0, 31.0)
        )
        Ndt_short = length(sol_short.t) - 1
        for _ in 1:16
            fill!(Matrix{Float64}(undef, 3 * Ndt_short, Ndt_short), NaN)
        end
        GC.gc()
        lss_poisoned = ForwardLSSProblem(
            sol_short,
            ForwardLSS(; LSSregularizer = SciMLSensitivity.TimeDilation(10.0), g)
        )
        E_poisoned = lss_poisoned.S.E
        n_short = size(sol_short, 1)
        B_short = lss_poisoned.S.B
        @test issparse(B_short) && nnz(B_short) <= 2 * n_short^2 * Ndt_short
        @test issparse(E_poisoned) && nnz(E_poisoned) <= n_short * Ndt_short
        dense_bytes = sizeof(eltype(E_poisoned)) * (length(B_short) + length(E_poisoned))
        @test Base.summarysize((B_short, E_poisoned)) < dense_bytes ÷ 4
        @test all(isfinite, E_poisoned)
        for i in 1:Ndt_short
            rows = ((i - 1) * n_short + 1):(i * n_short)
            @test all(iszero, @view E_poisoned[setdiff(axes(E_poisoned, 1), rows), i])
            @test @view(E_poisoned[rows, i]) == @view(lss_poisoned.dudt[:, i])
        end

        # discrete API with explicit time grid
        lss_problem1 = ForwardLSSProblem(
            sol_attractor, ForwardLSS(; g),
            t = sol_attractor.t
        )
        lss_problem1a = ForwardLSSProblem(
            sol_attractor, ForwardLSS(; g),
            t = sol_attractor.t,
            dgdu_discrete = dg
        )
        lss_problem2 = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.Cos2Windowing(),
                g
            ),
            t = sol_attractor.t
        )
        lss_problem2a = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(LSSregularizer = SciMLSensitivity.Cos2Windowing()),
            t = sol_attractor.t, dgdu_discrete = dg
        )
        lss_problem3 = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ), t = sol_attractor.t
        )
        lss_problem3a = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            t = sol_attractor.t,
            dgdu_discrete = dg
        ) #ForwardLSS with time dilation requires knowledge of g

        adjointlss_problem = AdjointLSSProblem(
            sol_attractor,
            AdjointLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            t = sol_attractor.t
        )
        adjointlss_problem_a = AdjointLSSProblem(
            sol_attractor,
            AdjointLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            t = sol_attractor.t,
            dgdu_discrete = dg
        )

        res1 = shadow_forward(lss_problem1)
        res1a = shadow_forward(lss_problem1a)
        res2 = shadow_forward(lss_problem2)
        res2a = shadow_forward(lss_problem2a)
        res3 = shadow_forward(lss_problem3)
        res3a = shadow_forward(lss_problem3a)

        res4 = shadow_adjoint(adjointlss_problem)
        res4a = shadow_adjoint(adjointlss_problem_a)

        @test res1[1] ≈ 1 atol = 1.0e-1
        @test res2[1] ≈ 1 atol = 2.0e-1
        @test res3[1] ≈ 1 atol = 5.0e-2

        @test res1 ≈ res1a atol = 1.0e-10
        @test res2 ≈ res2a atol = 1.0e-10
        @test res3 ≈ res3a atol = 1.0e-10
        @test res3 ≈ res4 atol = 1.0e-10
        @test res3 ≈ res4a atol = 1.0e-10

        function G(p; sensealg = ForwardLSS(; g), dt = 0.01)
            _prob = remake(prob_attractor; p)
            _sol = solve(
                _prob, Vern9(); abstol = 1.0e-14, reltol = 1.0e-14, saveat = dt,
                sensealg
            )
            sum(getindex.(_sol.u, 3))
        end

        dp1 = Zygote.gradient((p) -> G(p), p)
        @test res1 ≈ dp1[1] atol = 1.0e-10

        # Indexing the solution hands the backpass a thunk.
        dp1 = Zygote.gradient(
            p -> sum(
                solve(
                    remake(prob_attractor; p), Vern9(); abstol = 1.0e-14, reltol = 1.0e-14,
                    saveat = 0.01, sensealg = ForwardLSS(; g)
                )[3, :]
            ), p
        )
        @test res1 ≈ dp1[1] atol = 1.0e-10

        dp1 = Zygote.gradient(
            (p) -> G(
                p,
                sensealg = ForwardLSS(LSSregularizer = SciMLSensitivity.Cos2Windowing())
            ),
            p
        )
        @test res2 ≈ dp1[1] atol = 1.0e-10

        dp1 = Zygote.gradient(
            (p) -> G(
                p,
                sensealg = ForwardLSS(;
                    LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                    g
                )
            ),
            p
        )
        @test res3 ≈ dp1[1] atol = 1.0e-10

        dp1 = Zygote.gradient(
            (p) -> G(
                p,
                sensealg = AdjointLSS(;
                    LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                    g
                )
            ),
            p
        )
        @test res4 ≈ dp1[1] atol = 1.0e-10

        @show res1[1] res2[1] res3[1]
    end

    @testset "Lorenz" begin
        function lorenz!(du, u, p, t)
            du[1] = p[1] * (u[2] - u[1])
            du[2] = u[1] * (p[2] - u[3]) - u[2]
            du[3] = u[1] * u[2] - p[3] * u[3]
        end

        p = [10.0, 28.0, 8 / 3]

        tspan_attractor = (30.0, 50.0)
        u0_attractor = [0.942368297219392, 3.8173258201008737, 24.06314001622309]
        prob_attractor = ODEProblem(lorenz!, u0_attractor, tspan_attractor, p)
        sol_attractor = solve(
            prob_attractor, Vern9(), abstol = 1.0e-14, reltol = 1.0e-14,
            saveat = 0.01
        )

        g(u, p, t) = u[end] + sum(p)
        function dgu(out, u, p, t, i = nothing)
            fill!(out, zero(eltype(u)))
            out[end] = one(eltype(u))
        end
        function dgp(out, u, p, t, i = nothing)
            fill!(out, one(eltype(p)))
        end

        lss_problem = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            )
        )
        lss_problem_a = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            dgdu_continuous = dgu,
            dgdp_continuous = dgp
        )
        adjointlss_problem = AdjointLSSProblem(
            sol_attractor,
            AdjointLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            )
        )
        adjointlss_problem_a = AdjointLSSProblem(
            sol_attractor,
            AdjointLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            dgdu_continuous = dgu,
            dgdp_continuous = dgp
        )

        resfw = shadow_forward(lss_problem)
        resfw_a = shadow_forward(lss_problem_a)
        resadj = shadow_adjoint(adjointlss_problem)
        resadj_a = shadow_adjoint(adjointlss_problem_a)

        @test resfw ≈ resadj rtol = 1.0e-10
        @test resfw ≈ resfw_a rtol = 1.0e-10
        @test resfw ≈ resadj_a rtol = 1.0e-10

        lss_problem = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            t = sol_attractor.t
        )
        resfw = shadow_forward(lss_problem)

        function G(p; sensealg = ForwardLSS(), dt = 0.01)
            _prob = remake(prob_attractor; p)
            _sol = solve(
                _prob, Vern9(); abstol = 1.0e-14, reltol = 1.0e-14, saveat = dt,
                sensealg
            )
            sum(getindex.(_sol.u, 3)) + sum(p)
        end

        dp1 = Zygote.gradient(
            (p) -> G(
                p,
                sensealg = ForwardLSS(;
                    LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                    g
                )
            ),
            p
        )
        @test resfw ≈ dp1[1] atol = 1.0e-10

        dp1 = Zygote.gradient(
            (p) -> G(
                p,
                sensealg = AdjointLSS(
                    LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                    g = g
                )
            ),
            p
        )
        @test resfw ≈ dp1[1] atol = 1.0e-10

        @show resfw
    end

    @testset "T0skip and T1skip" begin
        function lorenz!(du, u, p, t)
            du[1] = p[1] * (u[2] - u[1])
            du[2] = u[1] * (p[2] - u[3]) - u[2]
            du[3] = u[1] * u[2] - p[3] * u[3]
        end

        p = [10.0, 28.0, 8 / 3]

        tspan_attractor = (30.0, 50.0)
        u0_attractor = [-3.60104162402813, -5.5984622039018985, 20.099792815752682]
        prob_attractor = ODEProblem(lorenz!, u0_attractor, tspan_attractor, p)
        sol_attractor = solve(
            prob_attractor, Vern9(), abstol = 1.0e-14, reltol = 1.0e-14,
            saveat = 0.01
        )

        g(u, p, t) = u[end]^2 / 2 + sum(p)
        function dgu(out, u, p, t, i = nothing)
            fill!(out, zero(eltype(u)))
            out[end] = u[end]
        end
        function dgp(out, u, p, t, i = nothing)
            fill!(out, one(eltype(p)))
        end

        function G(p; sensealg = ForwardLSS(; g), dt = 0.01)
            _prob = remake(prob_attractor; p)
            _sol = solve(
                _prob, Vern9(); abstol = 1.0e-14, reltol = 1.0e-14, saveat = dt,
                sensealg
            )
            sum(getindex.(_sol.u, 3) .^ 2) / 2 + sum(p)
        end

        ## ForwardLSS

        lss_problem = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            t = sol_attractor.t
        )
        resfw = shadow_forward(lss_problem)

        res = deepcopy(resfw)

        dp1 = Zygote.gradient(
            (p) -> G(
                p,
                sensealg = ForwardLSS(;
                    LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                    g
                )
            ),
            p
        )
        @test res ≈ dp1[1] atol = 1.0e-10

        resfw = shadow_forward(
            lss_problem,
            sensealg = ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0, 10.0, 5.0),
                g
            )
        )
        resskip = deepcopy(resfw)

        dp1 = Zygote.gradient(
            (p) -> G(
                p,
                sensealg = ForwardLSS(;
                    LSSregularizer = SciMLSensitivity.TimeDilation(
                        10.0, 10.0, 5.0
                    ),
                    g
                )
            ),
            p
        )
        @test resskip ≈ dp1[1] atol = 1.0e-10

        @show res resskip

        ## ForwardLSS with dgdu and dgdp

        lss_problem = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            t = sol_attractor.t,
            dgdu_discrete = dgu,
            dgdp_discrete = dgp
        )
        res2 = shadow_forward(lss_problem)
        @test res ≈ res2 atol = 1.0e-10
        res2 = shadow_forward(
            lss_problem,
            sensealg = ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0, 10.0, 5.0),
                g
            )
        )
        @test resskip ≈ res2 atol = 1.0e-10

        ## AdjointLSS

        lss_problem = AdjointLSSProblem(
            sol_attractor,
            AdjointLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            t = sol_attractor.t
        )
        res2 = shadow_adjoint(lss_problem)
        @test res ≈ res2 atol = 1.0e-10
        res2 = shadow_adjoint(
            lss_problem,
            sensealg = AdjointLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0, 10.0, 5.0),
                g
            )
        )
        @test_broken resskip ≈ res2 atol = 1.0e-10

        dp1 = Zygote.gradient(
            (p) -> G(
                p,
                sensealg = AdjointLSS(;
                    LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                    g
                )
            ),
            p
        )
        @test res ≈ dp1[1] atol = 1.0e-10

        dp1 = Zygote.gradient(
            (p) -> G(
                p,
                sensealg = AdjointLSS(;
                    LSSregularizer = SciMLSensitivity.TimeDilation(
                        10.0, 10.0, 5.0
                    ),
                    g
                )
            ),
            p
        )
        @test res2 ≈ dp1[1] atol = 1.0e-10

        ## AdjointLSS with dgdu and dgd

        lss_problem = AdjointLSSProblem(
            sol_attractor,
            AdjointLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            t = sol_attractor.t,
            dgdu_discrete = dgu,
            dgdp_discrete = dgp
        )
        res2 = shadow_adjoint(lss_problem)
        @test res ≈ res2 atol = 1.0e-10
        res2 = shadow_adjoint(
            lss_problem,
            sensealg = AdjointLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0, 10.0, 5.0),
                g
            )
        )
        @test_broken resskip ≈ res2 atol = 1.0e-10
    end
end

@testset "NILSS" begin
    @info "NILSS"
    @testset "Lorenz single parameter" begin
        function lorenz!(du, u, p, t)
            du[1] = 10 * (u[2] - u[1])
            du[2] = u[1] * (p[1] - u[3]) - u[2]
            du[3] = u[1] * u[2] - (8 // 3) * u[3]
        end

        p = [28.0]
        tspan_attractor = (100.0, 120.0)
        u0_attractor = [-12.038017474165937, -16.65487590141079, 25.677002089734806]
        prob_attractor = ODEProblem(lorenz!, u0_attractor, tspan_attractor, p)

        g(u, p, t) = u[end]
        function dg(out, u, p, t, i = nothing)
            fill!(out, zero(eltype(u)))
            out[end] = one(eltype(u))
        end

        nseg = 50 # number of segments on time interval
        nstep = 2001 # number of steps on each segment

        # fix seed here for res1==res2 check, otherwise hom. tangent
        # are initialized randomly
        Random.seed!(1234)
        nilss_prob1 = NILSSProblem(prob_attractor, NILSS(nseg, nstep; g))
        res1 = SciMLSensitivity.shadow_forward(nilss_prob1, Tsit5())

        Random.seed!(1234)
        nilss_prob2 = NILSSProblem(
            prob_attractor, NILSS(nseg, nstep; g),
            dgdu_continuous = dg
        )
        res2 = SciMLSensitivity.shadow_forward(nilss_prob2, Tsit5())

        @test res1[1] ≈ 1 atol = 5.0e-2
        @test res2[1] ≈ 1 atol = 5.0e-2
        @test res1 ≈ res2 atol = 1.0e-10

        function G(p; dt = nilss_prob1.dtsave)
            _prob = remake(prob_attractor; p)
            _sol = solve(_prob, Tsit5(), saveat = dt, sensealg = NILSS(nseg, nstep; g))
            sum(getindex.(_sol.u, 3))
        end

        Random.seed!(1234)
        dp1 = Zygote.gradient((p) -> G(p), p)
        @test res1 ≈ dp1[1] atol = 1.0e-10
    end

    @testset "Lorenz" begin
        # Here we test LSS output to NILSS output w/ multiple params
        function lorenz!(du, u, p, t)
            du[1] = p[1] * (u[2] - u[1])
            du[2] = u[1] * (p[2] - u[3]) - u[2]
            du[3] = u[1] * u[2] - p[3] * u[3]
        end

        p = [10.0, 28.0, 8 / 3]
        u0_attractor = [-12.808828477348253, -18.197181420445414, 25.88373061170027]

        # Relatively short tspan_attractor since increasing more infeasible w/
        # computational cost of LSS
        tspan_attractor = (100.0, 120.0)

        prob_attractor = ODEProblem(lorenz!, u0_attractor, tspan_attractor, p)
        sol_attractor = solve(prob_attractor, Vern9(), abstol = 1.0e-14, reltol = 1.0e-14)

        g(u, p, t) = u[end]

        lss_problem = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            )
        )

        resfw = shadow_forward(lss_problem)

        # NILSS can handle w/ longer timespan and get lower noise in sensitivity estimate
        tspan_attractor = (100.0, 150.0)

        prob_attractor = ODEProblem(lorenz!, u0_attractor, tspan_attractor, p)
        sol_attractor = solve(prob_attractor, Vern9(), abstol = 1.0e-14, reltol = 1.0e-14)

        nseg = 50 # number of segments on time interval
        nstep = 2001 # number of steps on each segment

        nilss_prob = NILSSProblem(prob_attractor, NILSS(nseg, nstep; g))
        res = shadow_forward(nilss_prob, Tsit5())

        # There is larger noise in LSS estimate of parameter 3 due to shorter timespan considered,
        # so test tolerance for parameter 3 is larger.
        @test resfw[1] ≈ res[1] atol = 5.0e-2
        @test resfw[2] ≈ res[2] atol = 5.0e-2
        @test resfw[3] ≈ res[3] atol = 5.0e-1
    end
end

@testset "NILSAS" begin
    @info "NILSAS"
    @testset "nilsas_min function" begin
        Random.seed!(1238)
        u0 = rand(3)
        M = 2
        nseg = 2
        numparams = 1
        quadcache = SciMLSensitivity.QuadratureCache(u0, M, nseg, numparams)

        C = quadcache.C
        C[:, :, 1] .= [
            1.0 0.0
            0.0 1.0
        ]
        C[:, :, 2] .= [
            4.0 0.0
            0.0 1.0
        ]

        dwv = quadcache.dwv
        dwv[:, 1] .= [1.0, 0.0]
        dwv[:, 2] .= [1.0, 4.0]

        dwf = quadcache.dwf
        dwf[:, 1] .= [1.0, 1.0]
        dwf[:, 2] .= [3.0, 1.0]

        dvf = quadcache.dvf
        dvf[1] = 1.0
        dvf[2] = 2.0

        R = quadcache.R
        R[:, :, 1] .= [
            Inf Inf
            Inf Inf
        ]
        R[:, :, 2] .= [
            1.0 1.0
            0.0 2.0
        ]

        b = quadcache.b
        b[:, 1] = [Inf, Inf]
        b[:, 2] = [0.0, 1.0]

        @test SciMLSensitivity.nilsas_min(quadcache) ≈ [
            -1.0 0.0
            -1.0 -1.0
        ]
    end
    @testset "Lorenz" begin
        function lorenz!(du, u, p, t)
            du[1] = p[1] * (u[2] - u[1])
            du[2] = u[1] * (p[2] - u[3]) - u[2]
            du[3] = u[1] * u[2] - p[3] * u[3]
            return nothing
        end

        p = [10.0, 28.0, 8 / 3]

        # parameter passing to NILSAS
        M = 2
        nseg = 40
        nstep = 101

        u0 = [13.466567338130853, 13.501488515417751, 33.55162411575457]

        tspan_attractor = (0.0, 40.0)
        prob_attractor = ODEProblem(lorenz!, u0, tspan_attractor, p)
        sol_attractor = solve(
            prob_attractor, Vern9(), abstol = 1.0e-14, reltol = 1.0e-14,
            saveat = 0.01
        )

        g(u, p, t) = u[end]
        function dg(out, u, p, t, i = nothing)
            fill!(out, zero(eltype(u)))
            out[end] = one(eltype(u))
        end

        lss_problem = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            dgdu_continuous = dg
        )
        resfw = shadow_forward(lss_problem)

        @info resfw

        nilsas_prob = NILSASProblem(sol_attractor, NILSAS(nseg, nstep, M; g), Tsit5())
        res = shadow_adjoint(nilsas_prob, Tsit5())

        @info res

        @test resfw ≈ res atol = 1.0e-1

        nilsas_prob = NILSASProblem(
            sol_attractor, NILSAS(nseg, nstep, M; g), Tsit5(),
            dgdu_continuous = dg
        )
        res = shadow_adjoint(nilsas_prob, Tsit5())

        @info res

        @test resfw ≈ res atol = 1.0e-1
    end

    @testset "Lorenz parameter-dependent loss function" begin
        function lorenz!(du, u, p, t)
            du[1] = p[1] * (u[2] - u[1])
            du[2] = u[1] * (p[2] - u[3]) - u[2]
            du[3] = u[1] * u[2] - p[3] * u[3]
            return nothing
        end

        p = [10.0, 28.0, 8 / 3]

        # parameter passing to NILSAS
        M = 2
        nseg = 100
        nstep = 101

        u0 = [-5.375578744915984, -9.891630314099306, 10.871420027583502]

        tspan_attractor = (0.0, 50.0)
        prob_attractor = ODEProblem(lorenz!, u0, tspan_attractor, p)
        sol_attractor = solve(
            prob_attractor, Vern9(), abstol = 1.0e-14, reltol = 1.0e-14,
            saveat = 0.01
        )

        g(u, p, t) = u[end]^2 / 2 + sum(p)
        function dgu(out, u, p, t, i = nothing)
            fill!(out, zero(eltype(u)))
            out[end] = u[end]
        end
        function dgp(out, u, p, t, i = nothing)
            fill!(out, one(eltype(p)))
        end

        lss_problem = ForwardLSSProblem(
            sol_attractor,
            ForwardLSS(;
                LSSregularizer = SciMLSensitivity.TimeDilation(10.0),
                g
            ),
            t = sol_attractor.t,
            dgdu_discrete = dgu,
            dgdp_discrete = dgp
        )
        resfw = shadow_forward(lss_problem)

        @info resfw

        nilsas_prob = NILSASProblem(sol_attractor, NILSAS(nseg, nstep, M; g), Tsit5())
        res = shadow_adjoint(nilsas_prob, Tsit5())

        @info res

        @test resfw ≈ res rtol = 1.0e-1

        @test_throws ErrorException nilsas_prob = NILSASProblem(
            sol_attractor,
            NILSAS(nseg, nstep, M; g),
            Tsit5(),
            t = sol_attractor.t,
            dgdu_discrete = dgu,
            dgdp_discrete = dgp
        )
        # res = shadow_adjoint(nilsas_prob, Tsit5())
        # @test resfw ≈ res rtol = 1e-1
    end
end
