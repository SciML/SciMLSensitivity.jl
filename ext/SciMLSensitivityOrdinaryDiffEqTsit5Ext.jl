module SciMLSensitivityOrdinaryDiffEqTsit5Ext

using SciMLSensitivity: SciMLSensitivity
using SciMLBase: ODEProblem, solve
using OrdinaryDiffEqTsit5: Tsit5
using PrecompileTools: @compile_workload, @setup_workload
using Zygote: Zygote

function _precompile_adjoint_rhs!(du, u, p, t)
    du[1] = p[1] * u[1]
    du[2] = -p[2] * u[2]
    return nothing
end

@setup_workload begin
    u0 = [1.0, 1.0]
    # More parameters than states, so the `u0` and `p` pullbacks use different chunk sizes
    p = [1.5, 1.0, 3.0, 1.0]
    prob = ODEProblem(_precompile_adjoint_rhs!, u0, (0.0, 1.0), p)
    loss(p) = sum(solve(prob, Tsit5(); p, saveat = 0.1))

    @compile_workload begin
        solve(prob, Tsit5(); saveat = 0.1)
        Zygote.gradient(loss, p)
    end
end

end
