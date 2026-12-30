using SciMLSensitivity, OrdinaryDiffEq, Zygote, Test, ForwardDiff

function fiip(du, u, p, t)
    du[1] = dx = p[1] * u[1] - p[2] * p[51] * p[75] * u[1] * u[2]
    du[2] = dy = -p[3] * p[81] * p[25] * u[2] + (sum(@view(p[4:end])) / 100) * u[1] * u[2]
    return nothing
end
function foop(u, p, t)
    dx = p[1] * u[1] - p[2] * p[51] * p[75] * u[1] * u[2]
    dy = -p[3] * p[81] * p[25] * u[2] + (sum(@view(p[4:end])) / 100) * p[4] * u[1] * u[2]
    return [dx, dy]
end

p = [1.5, 1.0, 3.0, 1.0];
u0 = [1.0; 1.0];
p = reshape(vcat(p, ones(100)), 4, 26)
prob = ODEProblem(fiip, u0, (0.0, 10.0), p)
proboop = ODEProblem(foop, u0, (0.0, 10.0), p)

abstol = 1.0e-14
reltol = 1.0e-14
saveat = 0.1
loss = (
    u0,
    p,
) -> sum(
    solve(
        prob, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = ForwardDiffSensitivity()
    )
)
@time du01, dp1 = Zygote.gradient(loss, u0, p)

loss = (
    u0,
    p,
) -> sum(
    solve(
        prob, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = InterpolatingAdjoint()
    )
)
@time du02, dp2 = Zygote.gradient(loss, u0, p)

loss = (
    u0,
    p,
) -> sum(
    solve(
        prob, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = ForwardDiffSensitivity(chunk_size = 104)
    )
)
@time du03, dp3 = Zygote.gradient(loss, u0, p)

dp = ForwardDiff.gradient(p -> loss(u0, p), p)
du0 = ForwardDiff.gradient(u0 -> loss(u0, p), u0)

@test du01 ≈ du0 rtol = 1.0e-12
@test du01 ≈ du02 rtol = 1.0e-12
@test du01 ≈ du03 rtol = 1.0e-12
@test dp1 ≈ dp rtol = 1.0e-12
@test dp1 ≈ dp2 rtol = 1.0e-12
@test dp1 ≈ dp3 rtol = 1.0e-12

loss = (
    u0,
    p,
) -> sum(
    solve(
        proboop, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = ForwardDiffSensitivity()
    )
)
@time du01, dp1 = Zygote.gradient(loss, u0, p)

loss = (
    u0,
    p,
) -> sum(
    solve(
        proboop, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = InterpolatingAdjoint()
    )
)
@time du02, dp2 = Zygote.gradient(loss, u0, p)

loss = (
    u0,
    p,
) -> sum(
    solve(
        proboop, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = ForwardDiffSensitivity(chunk_size = 104)
    )
)
@time du03, dp3 = Zygote.gradient(loss, u0, p)

dp = ForwardDiff.gradient(p -> loss(u0, p), p)
du0 = ForwardDiff.gradient(u0 -> loss(u0, p), u0)

@test du01 ≈ du0 rtol = 1.0e-12
@test du01 ≈ du02 rtol = 1.0e-12
@test du01 ≈ du03 rtol = 1.0e-12
@test dp1 ≈ dp rtol = 1.0e-12
@test dp1 ≈ dp2 rtol = 1.0e-12
@test dp1 ≈ dp3 rtol = 1.0e-12

function fiip(du, u, p, t)
    du[1] = dx = p[1] * u[1] - p[2] * u[1] * u[2]
    du[2] = dy = -p[3] * u[2] + p[4] * u[1] * u[2]
    du[3:end] .= p[4]
    return nothing
end
function foop(u, p, t)
    dx = p[1] * u[1] - p[2] * u[1] * u[2]
    dy = -p[3] * u[2] + p[4] * u[1] * u[2]
    return reshape(vcat(dx, dy, repeat([p[4]], 100)), 2, 51)
end

p = [1.5, 1.0, 3.0, 1.0];
u0 = [1.0; 1.0];
u0 = reshape(vcat(u0, ones(100)), 2, 51)
prob = ODEProblem(fiip, u0, (0.0, 10.0), p)
proboop = ODEProblem(foop, u0, (0.0, 10.0), p)
abstol = 1.0e-14
reltol = 1.0e-14
saveat = 0.1

loss = (
    u0,
    p,
) -> sum(
    solve(
        prob, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = ForwardDiffSensitivity()
    )
)
@time du01, dp1 = Zygote.gradient(loss, u0, p)

loss = (
    u0,
    p,
) -> sum(
    solve(
        prob, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = InterpolatingAdjoint()
    )
)
@time du02, dp2 = Zygote.gradient(loss, u0, p)

loss = (
    u0,
    p,
) -> sum(
    solve(
        prob, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = ForwardDiffSensitivity(chunk_size = 102)
    )
)
@time du03, dp3 = Zygote.gradient(loss, u0, p)

dp = ForwardDiff.gradient(p -> loss(u0, p), p)
du0 = ForwardDiff.gradient(u0 -> loss(u0, p), u0)

@test du01 ≈ du0 rtol = 1.0e-12
@test du01 ≈ du02 rtol = 1.0e-12
@test du01 ≈ du03 rtol = 1.0e-12
@test dp1 ≈ dp rtol = 1.0e-12
@test dp1 ≈ dp2 rtol = 1.0e-12
@test dp1 ≈ dp3 rtol = 1.0e-12

loss = (
    u0,
    p,
) -> sum(
    solve(
        proboop, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = ForwardDiffSensitivity()
    )
)
@time du01, dp1 = Zygote.gradient(loss, u0, p)

loss = (
    u0,
    p,
) -> sum(
    solve(
        proboop, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = InterpolatingAdjoint()
    )
)
@time du02, dp2 = Zygote.gradient(loss, u0, p)

loss = (
    u0,
    p,
) -> sum(
    solve(
        proboop, Tsit5(); u0, p, abstol, reltol, saveat,
        sensealg = ForwardDiffSensitivity(chunk_size = 102)
    )
)
@time du03, dp3 = Zygote.gradient(loss, u0, p)

dp = ForwardDiff.gradient(p -> loss(u0, p), p)
du0 = ForwardDiff.gradient(u0 -> loss(u0, p), u0)

@test du01 ≈ du0 rtol = 1.0e-12
@test du01 ≈ du02 rtol = 1.0e-12
@test du01 ≈ du03 rtol = 1.0e-12
@test dp1 ≈ dp rtol = 1.0e-12
@test dp1 ≈ dp2 rtol = 1.0e-12
@test dp1 ≈ dp3 rtol = 1.0e-12

@testset "single dual solve for u0 and p" begin
    partials_seen = Set{Int}()
    record(x) = x isa ForwardDiff.Dual && push!(partials_seen, ForwardDiff.npartials(x))
    function decay!(du, u, p, t)
        record(u[1])
        du[1] = p[1] * u[1]
        du[2] = -p[2] * u[2]
        return nothing
    end
    decay(u, p, t) = (record(u); p[1] * u)

    u0 = [1.0, 2.0]
    p = [0.3, 0.7, 1.0]
    ts = 0.0:0.1:1.0
    function loss(prob, u0, p)
        return sum(
            solve(
                prob, Tsit5(); u0, p, saveat = 0.1, abstol = 1.0e-12, reltol = 1.0e-12,
                sensealg = ForwardDiffSensitivity()
            )
        )
    end

    prob = ODEProblem(decay!, u0, (0.0, 1.0), p)
    du0, dp = Zygote.gradient((u0, p) -> loss(prob, u0, p), u0, p)
    @test du0 ≈ [sum(t -> exp(p[1] * t), ts), sum(t -> exp(-p[2] * t), ts)] rtol = 1.0e-9
    @test dp ≈
        [sum(t -> t * exp(p[1] * t), ts), sum(t -> -2 * t * exp(-p[2] * t), ts), 0] rtol = 1.0e-9
    @test partials_seen == Set(5)

    empty!(partials_seen)
    scalar_prob = ODEProblem(decay, 2.0, (0.0, 1.0), [0.3])
    du0, dp = Zygote.gradient((u0, p) -> loss(scalar_prob, u0, p), 2.0, [0.3])
    @test du0 ≈ sum(t -> exp(0.3 * t), ts) rtol = 1.0e-9
    @test dp ≈ [sum(t -> 2 * t * exp(0.3 * t), ts)] rtol = 1.0e-9
    @test partials_seen == Set(2)

    # more states than parameters: a `p`-only gradient must not carry `u0` partials
    one_p = ODEProblem((du, u, p, t) -> (record(u[1]); du .= p[1] .* u), u0, (0.0, 1.0), [0.3])
    empty!(partials_seen)
    dp, = Zygote.gradient(p -> loss(one_p, u0, p), [0.3])
    @test dp ≈ [sum(t -> 3 * t * exp(0.3 * t), ts)] rtol = 1.0e-9
    @test partials_seen == Set(1)
end
