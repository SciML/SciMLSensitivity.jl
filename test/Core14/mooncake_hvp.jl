using SciMLSensitivity, OrdinaryDiffEq, ForwardDiff, Test
import Mooncake

odef(du, u, p, t) = du .= u .* p
prob_struct = ODEProblem(odef, [2.0], (0.0, 1.0), [3.0])

struct senseloss{T}
    sense::T
end
function (f::senseloss)(u0p)
    return sum(
        solve(
            prob_struct, Tsit5(), u0 = u0p[1:1], p = u0p[2:2], abstol = 1.0e-12,
            reltol = 1.0e-12, saveat = 0.1, sensealg = f.sense
        )
    )
end

function gradient_mooncake(f, x)
    return Mooncake.value_and_gradient!!(Mooncake.build_rrule(f, x), f, x)[2][2]
end

function hvp_mooncake(f, x)
    cache = Mooncake.prepare_hvp_cache(f, x)
    return Mooncake.value_and_hvp!!(cache, f, ones(length(x)), x)
end

u0p = [2.0, 3.0]
ref_grad_senseloss = ForwardDiff.gradient(senseloss(InterpolatingAdjoint()), u0p)

@testset "Mooncake with MooncakeAdjoint" begin
    @test gradient_mooncake(senseloss(MooncakeAdjoint()), u0p) ≈
        ref_grad_senseloss
    # Independent HVP ground truth: nested ForwardDiff over the whole loss, not
    # going through any adjoint sensealg at all.
    ref_hvp = ForwardDiff.gradient(
        uu -> sum(ForwardDiff.gradient(senseloss(InterpolatingAdjoint()), uu)),
        u0p
    )
    _, _, hvp = hvp_mooncake(senseloss(MooncakeAdjoint()), u0p)
    @test hvp ≈ ref_hvp
end
