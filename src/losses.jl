module Losses

using Base.Threads: @threads
using LoopVectorization

export Loss, MSE, LogLoss, Poisson, Gamma, Tweedie, loss_types
export residuals!, accumulate_diag!, hessian_constant

abstract type Loss end
struct MSE <: Loss end
struct LogLoss <: Loss end
struct Poisson <: Loss end
struct Gamma <: Loss end
struct Tweedie <: Loss end

const loss_types = Dict(
    :mse => MSE,
    :logloss => LogLoss,
    :poisson => Poisson,
    :gamma => Gamma,
    :tweedie => Tweedie,
)


"""
    hessian_constant(L) -> Bool

`true` when the per-row curvature does not depend on the current mean.
The diagonal `Σ hᵢ xᵢⱼ²` is then filled once, at initialization.
"""
hessian_constant(::Type{MSE}) = true
hessian_constant(::Type{Gamma}) = true
hessian_constant(::Type{<:Loss}) = false

"""
    residuals!(L, g, h, y, p, w)

Per-row gradient and curvature at the projected mean `p`.

`gᵢ = ∂L/∂ηᵢ · wᵢ` and `hᵢ = ∂²L/∂ηᵢ² · wᵢ`. Feature gradients are `X′ g`.
The diagonal curvature is [`accumulate_diag!`](@ref). `p` is on the mean
scale: identity, sigmoid, or `exp`.
"""
function residuals! end

# Squared error. Curvature is constant.
function residuals!(::Type{MSE}, g, h, y, p, w)
    @turbo for i in eachindex(y)
        g[i] = 2 * (p[i] - y[i]) * w[i]
        h[i] = 2 * w[i]
    end
    return nothing
end

# Log loss. p is the predicted probability.
function residuals!(::Type{LogLoss}, g, h, y, p, w)
    @turbo for i in eachindex(y)
        g[i] = (p[i] - y[i]) * w[i]
        h[i] = p[i] * (1 - p[i]) * w[i]
    end
    return nothing
end

# Poisson deviance on the log link. p = exp(η).
# D = 2 (y log(y/μ) + μ - y), ∂D/∂η = 2(μ - y), ∂²D/∂η² = 2μ.
function residuals!(::Type{Poisson}, g, h, y, p, w)
    @turbo for i in eachindex(y)
        g[i] = 2 * (p[i] - y[i]) * w[i]
        h[i] = 2 * p[i] * w[i]
    end
    return nothing
end

# Gamma deviance on the log link. p = exp(η).
# Gradient is the observed ∂D/∂η = 2(1 - y/μ). Curvature is the Fisher
# weight 2, which does not depend on μ. The observed weight 2y/μ is unstable
# for small μ; the score equation is unchanged.
function residuals!(::Type{Gamma}, g, h, y, p, w)
    @turbo for i in eachindex(y)
        g[i] = 2 * (1 - y[i] / p[i]) * w[i]
        h[i] = 2 * w[i]
    end
    return nothing
end

# Tweedie deviance at ρ = 1.5, on the log link. p = exp(η).
function residuals!(::Type{Tweedie}, g, h, y, p, w)
    rho = eltype(p)(1.5)
    @turbo for i in eachindex(y)
        p2 = p[i]^(2 - rho)
        p1 = p[i]^(1 - rho)
        g[i] = 2 * (p2 - y[i] * p1) * w[i]
        h[i] = 2 * ((2 - rho) * p2 - (1 - rho) * y[i] * p1) * w[i]
    end
    return nothing
end

"""
    accumulate_diag!(∇², x, h)

Diagonal curvature `∇²[j] = Σᵢ hᵢ xᵢⱼ²`.
"""
function accumulate_diag!(∇², x, h)
    @threads for feat in axes(x, 2)
        ∇2 = zero(eltype(h))
        @turbo for i in axes(x, 1)
            ∇2 += h[i] * x[i, feat]^2
        end
        ∇²[feat] = ∇2
    end
    return nothing
end

end
