module Losses

using Base.Threads: @threads
using LoopVectorization

export Loss, MSE, LogLoss, Poisson, Gamma, Tweedie, Huber, loss_types, build_loss
export residuals!, accumulate_diag!, hessian_constant

abstract type Loss end

struct MSE <: Loss end
struct LogLoss <: Loss end
struct Poisson <: Loss end
struct Gamma <: Loss end

"""
    Tweedie(ρ=1.5)

Tweedie deviance on the log link, at power `ρ`.
"""
struct Tweedie{T<:AbstractFloat} <: Loss
    ρ::T
end
Tweedie(ρ::Real=1.5f0) = Tweedie{Float32}(Float32(ρ))

"""
    Huber(δ=1)

Huber loss on the same scale as squared error. `δ` is the threshold, in the units of `y`.
Residuals at most `δ` use squared error. Larger residuals are linear.
"""
struct Huber{T<:AbstractFloat} <: Loss
    δ::T
    function Huber{T}(δ::Real) where {T<:AbstractFloat}
        δ > 0 || throw(ArgumentError("Huber δ must be positive. Got $δ."))
        return new{T}(T(δ))
    end
end
Huber(δ::Real=1) = Huber{Float32}(δ)

const loss_types = Dict(
    :mse => MSE,
    :logloss => LogLoss,
    :poisson => Poisson,
    :gamma => Gamma,
    :tweedie => Tweedie,
    :huber => Huber,
)

"""
    build_loss(hp) -> Loss

Loss instance for a hyperparameter source `hp` with a `loss` name.
Parameterized losses read their own fields from `hp`. `Huber` reads `hp.delta`.
`Tweedie` uses its default `ρ`.
"""
build_loss(hp) = build_loss(loss_types[hp.loss], hp)
build_loss(::Type{Huber}, hp) = Huber(hp.delta)
build_loss(::Type{L}, hp) where {L<:Loss} = L()

"""
    hessian_constant(loss) -> Bool

`true` when the per-row curvature does not depend on the current mean.
The diagonal `Σ hᵢ xᵢⱼ²` is then filled once, at initialization.
"""
hessian_constant(::MSE) = true
hessian_constant(::Gamma) = true
hessian_constant(::Loss) = false

"""
    residuals!(loss, g, h, y, p, w)

Per-row gradient and curvature at the projected mean `p`.

`gᵢ = ∂L/∂ηᵢ · wᵢ` and `hᵢ = ∂²L/∂ηᵢ² · wᵢ`. Feature gradients are `X′ g`.
The diagonal curvature is [`accumulate_diag!`](@ref). `p` is on the mean
scale: identity, sigmoid, or `exp`.

`loss` carries its own parameters. `Huber` holds `δ`. `Tweedie` holds `ρ`.
"""
function residuals! end

# Squared error. Curvature is constant.
function residuals!(::MSE, g, h, y, p, w)
    @turbo for i in eachindex(y)
        g[i] = 2 * (p[i] - y[i]) * w[i]
        h[i] = 2 * w[i]
    end
    return nothing
end

# Log loss. p is the predicted probability.
function residuals!(::LogLoss, g, h, y, p, w)
    @turbo for i in eachindex(y)
        g[i] = (p[i] - y[i]) * w[i]
        h[i] = p[i] * (1 - p[i]) * w[i]
    end
    return nothing
end

# Poisson deviance on the log link. p = exp(η).
# D = 2 (y log(y/μ) + μ - y), ∂D/∂η = 2(μ - y), ∂²D/∂η² = 2μ.
function residuals!(::Poisson, g, h, y, p, w)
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
function residuals!(::Gamma, g, h, y, p, w)
    @turbo for i in eachindex(y)
        g[i] = 2 * (1 - y[i] / p[i]) * w[i]
        h[i] = 2 * w[i]
    end
    return nothing
end

# Huber, on the same scale as squared error.
# |p - y| ≤ δ: g = 2(p - y)w, h = 2w. Beyond δ: g = 2δ sign(p - y) w, h = 0.
function residuals!(loss::Huber, g, h, y, p, w)
    δ = eltype(p)(loss.δ)
    two = eltype(p)(2)
    z = zero(eltype(p))
    @turbo for i in eachindex(y)
        r = p[i] - y[i]
        ar = abs(r)
        slope = ifelse(r >= 0, δ, -δ)
        g[i] = ifelse(ar <= δ, two * r, two * slope) * w[i]
        h[i] = ifelse(ar <= δ, two * w[i], z)
    end
    return nothing
end

# Tweedie deviance at ρ, on the log link. p = exp(η).
function residuals!(loss::Tweedie, g, h, y, p, w)
    rho = eltype(p)(loss.ρ)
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
