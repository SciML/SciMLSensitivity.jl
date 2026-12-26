# An Activator–Inhibitor Reaction–Diffusion Model Using Universal Differential Equations

## Introduction
An activator–inhibitor reaction–diffusion system couples a self-enhancing species with a second species that suppresses its growth.

In this tutorial, we embed a small neural network in the activator equation and retain the known diffusion and inhibitor dynamics. We use a small CPU grid and a short Adam run to demonstrate the training workflow.

!!! note

    The data generation and training process specifically avoids the chaotic regime of this equation in order to avoid the potential fitting issues involved in that case. See
    [How chaotic is chaos? How some AI for Science / SciML papers are overstating accuracy claims](https://www.stochasticlifestyle.com/how-chaotic-is-chaos-how-some-ai-for-science-sciml-papers-are-overstating-accuracy-claims/) or
    [Scientific Machine Learning of Chaotic Systems Discovers Governing Equations for Neural Populations](https://arxiv.org/abs/2507.03631) for more details

## Equations of the Activator–Inhibitor Model

!!! note

    For more on implementing the finite difference stencil efficiently, see
    [the DifferentialEquations.jl tutorial](https://docs.sciml.ai/DiffEqDocs/stable/tutorials/faster_ode_example/#Example-Accelerating-Linear-Algebra-PDE-Semi-Discretization).

The system is governed by the coupled PDEs:
```math
\frac{\partial u}{\partial t} = D_1\,\nabla^2 u + \frac{a\,u^2}{v} + \bar{u} - \alpha u
```

```math
\frac{\partial v}{\partial t} = D_2\,\nabla^2 v + a\,u^2 - \beta\,v
```

where $u$ and $v$ are the two chemical concentrations, $D_1$ and $D_2$ are diffusion coefficients, and $a$, $\bar{u}$, $\alpha$, $\beta$ are reaction parameters.

With unit grid spacing, homogeneous Neumann boundary conditions, and the stencil $[1, -2, 1]$, the spatial discretization is:

```math
du = D1 * (A_y u + u A_x) + \frac{a u^2}{v} + \bar{u} - \alpha u
```

```math
dv = D2 (A_y v + v A_x) + a u^2 - \beta v
```
Here $A_x$ and $A_y$ are the 1D Laplacian matrices for x- and y-directions, respectively.

Now we will dive into the implementation of the UDE.

## Ground-truth data generation.
```@example activator_inhibitor
using OrdinaryDiffEq, Random, Statistics
using Plots
import SciMLBase

const N = 4
a = 1.0
α = 1.0
ubar = 1.0
β = 10.0
D1 = 0.001
D2 = 100.0
tspan = (0.0, 5.0)
tsteps = range(first(tspan), last(tspan); step = 0.5)
rng = MersenneTwister(123)

uss = (ubar + β) / α
vss = (a / β) * uss^2
r0 = zeros(N, N, 2)
r0[:, :, 1] .= uss .+ 0.1 .* rand(rng, N, N)
r0[:, :, 2] .= vss
```

Having set up the grid, parameters, and initial condition, we generate reference data by integrating the activator–inhibitor model.

```@example activator_inhibitor
function fast_gm!(du, u, p, t)
    p = nothing
    @inbounds for j in 2:(N - 1), i in 2:(N - 1)
        du[i, j, 1] = D1 *
                      (u[i - 1, j, 1] + u[i + 1, j, 1] + u[i, j + 1, 1] + u[i, j - 1, 1] -
                       4u[i, j, 1]) +
                      a * u[i, j, 1]^2 / u[i, j, 2] + ubar - α * u[i, j, 1]
    end

    @inbounds for j in 2:(N - 1), i in 2:(N - 1)
        du[i, j, 2] = D2 *
                      (u[i - 1, j, 2] + u[i + 1, j, 2] + u[i, j + 1, 2] + u[i, j - 1, 2] -
                       4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]
    end

    @inbounds for j in 2:(N - 1)
        i = 1
        du[1, j, 1] = D1 *
                      (2u[i + 1, j, 1] + u[i, j + 1, 1] + u[i, j - 1, 1] - 4u[i, j, 1]) +
                      a * u[i, j, 1]^2 / u[i, j, 2] + ubar - α * u[i, j, 1]
    end
    @inbounds for j in 2:(N - 1)
        i = 1
        du[1, j, 2] = D2 *
                      (2u[i + 1, j, 2] + u[i, j + 1, 2] + u[i, j - 1, 2] - 4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]
    end
    @inbounds for j in 2:(N - 1)
        i = N
        du[end, j, 1] = D1 *
                        (2u[i - 1, j, 1] + u[i, j + 1, 1] + u[i, j - 1, 1] - 4u[i, j, 1]) +
                        a * u[i, j, 1]^2 / u[i, j, 2] + ubar - α * u[i, j, 1]
    end
    @inbounds for j in 2:(N - 1)
        i = N
        du[end, j, 2] = D2 *
                        (2u[i - 1, j, 2] + u[i, j + 1, 2] + u[i, j - 1, 2] - 4u[i, j, 2]) +
                        a * u[i, j, 1]^2 - β * u[i, j, 2]
    end

    @inbounds for i in 2:(N - 1)
        j = 1
        du[i, 1, 1] = D1 *
                      (u[i - 1, j, 1] + u[i + 1, j, 1] + 2u[i, j + 1, 1] - 4u[i, j, 1]) +
                      a * u[i, j, 1]^2 / u[i, j, 2] + ubar - α * u[i, j, 1]
    end
    @inbounds for i in 2:(N - 1)
        j = 1
        du[i, 1, 2] = D2 *
                      (u[i - 1, j, 2] + u[i + 1, j, 2] + 2u[i, j + 1, 2] - 4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]
    end
    @inbounds for i in 2:(N - 1)
        j = N
        du[i, end, 1] = D1 *
                        (u[i - 1, j, 1] + u[i + 1, j, 1] + 2u[i, j - 1, 1] - 4u[i, j, 1]) +
                        a * u[i, j, 1]^2 / u[i, j, 2] + ubar - α * u[i, j, 1]
    end
    @inbounds for i in 2:(N - 1)
        j = N
        du[i, end, 2] = D2 *
                        (u[i - 1, j, 2] + u[i + 1, j, 2] + 2u[i, j - 1, 2] - 4u[i, j, 2]) +
                        a * u[i, j, 1]^2 - β * u[i, j, 2]
    end

    @inbounds begin
        i = 1
        j = 1
        du[1, 1, 1] = D1 * (2u[i + 1, j, 1] + 2u[i, j + 1, 1] - 4u[i, j, 1]) +
                      a * u[i, j, 1]^2 / u[i, j, 2] + ubar - α * u[i, j, 1]
        du[1, 1, 2] = D2 * (2u[i + 1, j, 2] + 2u[i, j + 1, 2] - 4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]

        i = 1
        j = N
        du[1, N, 1] = D1 * (2u[i + 1, j, 1] + 2u[i, j - 1, 1] - 4u[i, j, 1]) +
                      a * u[i, j, 1]^2 / u[i, j, 2] + ubar - α * u[i, j, 1]
        du[1, N, 2] = D2 * (2u[i + 1, j, 2] + 2u[i, j - 1, 2] - 4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]

        i = N
        j = 1
        du[N, 1, 1] = D1 * (2u[i - 1, j, 1] + 2u[i, j + 1, 1] - 4u[i, j, 1]) +
                      a * u[i, j, 1]^2 / u[i, j, 2] + ubar - α * u[i, j, 1]
        du[N, 1, 2] = D2 * (2u[i - 1, j, 2] + 2u[i, j + 1, 2] - 4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]

        i = N
        j = N
        du[end, end, 1] = D1 * (2u[i - 1, j, 1] + 2u[i, j - 1, 1] - 4u[i, j, 1]) +
                          a * u[i, j, 1]^2 / u[i, j, 2] + ubar - α * u[i, j, 1]
        du[end, end, 2] = D2 * (2u[i - 1, j, 2] + 2u[i, j - 1, 2] - 4u[i, j, 2]) +
                          a * u[i, j, 1]^2 - β * u[i, j, 2]
    end
end

prob = ODEProblem(fast_gm!, r0, tspan, nothing)
solution_true = solve(prob, FBDF(); saveat = tsteps, abstol = 1e-6, reltol = 1e-6);
@assert SciMLBase.successful_retcode(solution_true) # hide
```

With the ground-truth solutions computed, we can now proceed to visualize the spatiotemporal evolution of $u$ and $v$ on the grid.

```@example activator_inhibitor
println("Plotting ground truth concentrations at the grid center...")
c = N ÷ 2
p1 = plot(tsteps, solution_true[c,c,1,:], lw=2, label="U True", color=:blue, title="Ground Truth: Center U")
xlabel!("Time"); ylabel!("Concentration")
p2 = plot(tsteps, solution_true[c,c,2,:], lw=2, label="V True", color=:red, title="Ground Truth: Center V")
xlabel!("Time")
plot(p1, p2, layout=(1,2), size=(900,350))
```

## Defining the UDE
Now that we have an understanding of the data and its visualization, we can define the neural network and the UDE structure. We replace the $\frac{a u^2}{v} + \bar{u} - \alpha u$ term with a neural network, giving the resultant ODEs.

```math
du = D1 (A_y u + u A_x) + \mathcal{N}_\theta(u,v)
```

```math
dv = D2 (A_y v + v A_x) + a u^2 - \beta v
```

The first step is to define the neural network structure. Its final `tanh` limits the modeled reaction to `[-1, 1]`. This network is suitable for illustrating training, while recovering larger reaction values would require a different output layer or explicit scaling.

```@example activator_inhibitor
using Lux
using ComponentArrays
neural_network = Lux.Chain(Dense(2, 16, tanh), Dense(16, 16, tanh), Dense(16, 1, tanh))
ps, st = Lux.setup(rng, neural_network)
ps = ComponentArray{Float64}(ps)
global global_st = st
```

The following code describes the UDE formulation with the neural network predictions embedded, as well as a function wrapper to make sure the arrays work with `Optimization.jl`

```@example activator_inhibitor
function ude!(du, u, p, t)
    @inbounds for j in 2:(N - 1), i in 2:(N - 1)
        u_val = u[i, j, 1]
        v_val = u[i, j, 2]
        input = [u_val, v_val]
        nn_out, _ = Lux.apply(neural_network, input, p, global_st)
        du[i, j, 1] = D1 *
                      (u[i - 1, j, 1] + u[i + 1, j, 1] + u[i, j + 1, 1] + u[i, j - 1, 1] -
                       4u[i, j, 1]) +
                      nn_out[1]
    end

    @inbounds for j in 2:(N - 1), i in 2:(N - 1)
        du[i, j, 2] = D2 *
                      (u[i - 1, j, 2] + u[i + 1, j, 2] + u[i, j + 1, 2] + u[i, j - 1, 2] -
                       4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]
    end

    @inbounds for j in 2:(N - 1)
        i = 1
        u_val = u[i, j, 1]
        v_val = u[i, j, 2]
        input = [u_val, v_val]
        nn_out, _ = Lux.apply(neural_network, input, p, global_st)
        du[1, j, 1] = D1 *
                      (2u[i + 1, j, 1] + u[i, j + 1, 1] + u[i, j - 1, 1] - 4u[i, j, 1]) +
                      nn_out[1]
    end
    @inbounds for j in 2:(N - 1)
        i = 1
        du[1, j, 2] = D2 *
                      (2u[i + 1, j, 2] + u[i, j + 1, 2] + u[i, j - 1, 2] - 4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]
    end
    @inbounds for j in 2:(N - 1)
        i = N
        u_val = u[i, j, 1]
        v_val = u[i, j, 2]
        input = [u_val, v_val]
        nn_out, _ = Lux.apply(neural_network, input, p, global_st)
        du[end, j, 1] = D1 *
                        (2u[i - 1, j, 1] + u[i, j + 1, 1] + u[i, j - 1, 1] - 4u[i, j, 1]) +
                                nn_out[1]
    end
    @inbounds for j in 2:(N - 1)
        i = N
        du[end, j, 2] = D2 *
                        (2u[i - 1, j, 2] + u[i, j + 1, 2] + u[i, j - 1, 2] - 4u[i, j, 2]) +
                        a * u[i, j, 1]^2 - β * u[i, j, 2]
    end

    @inbounds for i in 2:(N - 1)
        j = 1
        u_val = u[i, j, 1]
        v_val = u[i, j, 2]
        input = [u_val, v_val]
        nn_out, _ = Lux.apply(neural_network, input, p, global_st)
        du[i, 1, 1] = D1 *
                      (u[i - 1, j, 1] + u[i + 1, j, 1] + 2u[i, j + 1, 1] - 4u[i, j, 1]) +
                      nn_out[1]
    end
    @inbounds for i in 2:(N - 1)
        j = 1
        du[i, 1, 2] = D2 *
                      (u[i - 1, j, 2] + u[i + 1, j, 2] + 2u[i, j + 1, 2] - 4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]
    end
    @inbounds for i in 2:(N - 1)
        j = N
        u_val = u[i, j, 1]
        v_val = u[i, j, 2]
        input = [u_val, v_val]
        nn_out, _ = Lux.apply(neural_network, input, p, global_st)
        du[i, end, 1] = D1 *
                        (u[i - 1, j, 1] + u[i + 1, j, 1] + 2u[i, j - 1, 1] - 4u[i, j, 1]) +
                        nn_out[1]
    end
    @inbounds for i in 2:(N - 1)
        j = N
        du[i, end, 2] = D2 *
                        (u[i - 1, j, 2] + u[i + 1, j, 2] + 2u[i, j - 1, 2] - 4u[i, j, 2]) +
                        a * u[i, j, 1]^2 - β * u[i, j, 2]
    end

    @inbounds begin
        i = 1
        j = 1
        u_val = u[i, j, 1]
        v_val = u[i, j, 2]
        input = [u_val, v_val]
        nn_out, _ = Lux.apply(neural_network, input, p, global_st)
        du[1, 1, 1] = D1 * (2u[i + 1, j, 1] + 2u[i, j + 1, 1] - 4u[i, j, 1]) +
                      nn_out[1]
        du[1, 1, 2] = D2 * (2u[i + 1, j, 2] + 2u[i, j + 1, 2] - 4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]

        i = 1
        j = N
        u_val = u[i, j, 1]
        v_val = u[i, j, 2]
        input = [u_val, v_val]
        nn_out, _ = Lux.apply(neural_network, input, p, global_st)
        du[1, N, 1] = D1 * (2u[i + 1, j, 1] + 2u[i, j - 1, 1] - 4u[i, j, 1]) +
                      nn_out[1]
        du[1, N, 2] = D2 * (2u[i + 1, j, 2] + 2u[i, j - 1, 2] - 4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]

        i = N
        j = 1
        u_val = u[i, j, 1]
        v_val = u[i, j, 2]
        input = [u_val, v_val]
        nn_out, _ = Lux.apply(neural_network, input, p, global_st)
        du[N, 1, 1] = D1 * (2u[i - 1, j, 1] + 2u[i, j + 1, 1] - 4u[i, j, 1]) +
                      nn_out[1]
        du[N, 1, 2] = D2 * (2u[i - 1, j, 2] + 2u[i, j + 1, 2] - 4u[i, j, 2]) +
                      a * u[i, j, 1]^2 - β * u[i, j, 2]

        i = N
        j = N
        u_val = u[i, j, 1]
        v_val = u[i, j, 2]
        input = [u_val, v_val]
        nn_out, _ = Lux.apply(neural_network, input, p, global_st)
        du[end, end, 1] = D1 * (2u[i - 1, j, 1] + 2u[i, j - 1, 1] - 4u[i, j, 1]) +
                          nn_out[1]
        du[end, end, 2] = D2 * (2u[i - 1, j, 2] + 2u[i, j - 1, 2] - 4u[i, j, 2]) +
                          a * u[i, j, 1]^2 - β * u[i, j, 2]
    end
end

# Create wrapper for ODEProblem to work with Optimization.jl
const nstate = N*N*2
function ude_wrapper!(du, u, p, t)

    # take a view of just the real state‐portion
    du_state = @view du[1:nstate]
    u_state  = @view u[1:nstate]

    # reshape those into your 3-D arrays
    @views du3 = reshape(du_state, N, N, 2)
    @views u3  = reshape(u_state,  N, N, 2)

    # call your in-place UDE
    ude!(du3, u3, p, t)

    return nothing
end
```

## Loss Function and Optimization
The loss function is defined as:
```@example activator_inhibitor
mean_activator(state) = mean(reshape(state, N, N, 2)[:, :, 1])

function loss_fn(θ)
    sol = solve(remake(prob_ude; p = θ), FBDF(); saveat = tsteps, abstol = 1e-6, reltol = 1e-6)
    if !SciMLBase.successful_retcode(sol)
        println("Solver failed at some iteration.")
        return Inf
    end
    pred_u = mean_activator.(sol.u)
    loss = sum(abs2, pred_u .- data_u)
    return loss
end
```

The callback function is defined as:
```@example activator_inhibitor
function training_callback(loss_hist)
    return function (_, loss)
        push!(loss_hist, loss)
        epoch = length(loss_hist)
        println("Callback @ Epoch = $(epoch), Loss = $(round(loss, digits = 5))")
        return false  # don't stop training
    end
end
```
We flatten `r0` to define the initial state of the UDE and use the reference trajectory's spatial mean of $u$ as the training target.

```@example activator_inhibitor
u0_vec = reshape(r0, :)
ode_fn = ODEFunction(ude_wrapper!, jac = nothing)
prob_ude = ODEProblem(ode_fn, u0_vec, tspan, ps)

using SciMLSensitivity
data_u = mean_activator.(solution_true.u)
```

Finally, we create the optimization problem and take three Adam iterations. The callback records losses for this run. We evaluate the loss at the initial and returned parameters to see how the fit changed.

```@example activator_inhibitor
using Optimization, OptimizationOptimisers, Zygote

# Differentiate the loss with Zygote
optf = OptimizationFunction((θ, p) -> loss_fn(θ), Optimization.AutoZygote())

# Create the optimization problem with current ps
optprob = OptimizationProblem(optf, ps)
loss_hist = Float64[]

# Solve using Adam
initial_loss = loss_fn(ps)
@assert isfinite(initial_loss) # hide
res = solve(
    optprob, Optimisers.Adam(0.003);
    maxiters = 3, save_best = false, callback = training_callback(loss_hist)
)
trained_loss = loss_fn(res.u)
@assert isfinite(trained_loss) && !isempty(loss_hist) && all(isfinite, loss_hist) && res.u != ps # hide
(; initial_loss, trained_loss)
```

## Results and conclusion
We can visualize the final results of the UDE and the ground-truth data with the following code.

```@example activator_inhibitor
# Final model prediction and plot
sol_pred = solve(remake(prob_ude; p = res.u), FBDF(); saveat = tsteps, abstol = 1e-6, reltol = 1e-6)
@assert SciMLBase.successful_retcode(sol_pred) # hide
pred_u = mean_activator.(sol_pred.u)

using Plots
plot(tsteps, data_u; lw=2, label="True ⟨U⟩", color=:blue)
plot!(tsteps, pred_u; lw=2, label="UDE ⟨U⟩", color=:red, ls=:dash)
xlabel!("Time"); ylabel!("Mean U"); title!("Training Fit")
```

This plot compares the spatial mean of the activator on the trajectory used for training. Assessing reaction recovery would require separate trajectories and pointwise comparison against the reference reaction term.
