module Metrics

using LoopVectorization
using ..Losses: Huber, Tweedie

export Metric, metric_dict, is_maximise, get_metric, HuberMetric, TweedieMetric

abstract type Metric end

struct MSEMetric <: Metric end
struct RMSEMetric <: Metric end
struct MAEMetric <: Metric end
struct LogLossMetric <: Metric end
struct PoissonMetric <: Metric end
struct GammaMetric <: Metric end

"""
    TweedieMetric(; rho=1.5)
    (m::TweedieMetric)(p, y)
    (m::TweedieMetric)(p, y, w)

Tweedie deviance at power `1 < rho < 2`.
Keyword construction uses the same validation and `Float32` storage as the `Tweedie` loss.
Generated positional and typed constructors are low-level, unvalidated paths.
𝐷 = 2 * (y²⁻ʳʰᵒ/(1-rho)(2-rho) - yμ¹⁻ʳʰᵒ/(1-rho) + μ²⁻ʳʰᵒ/(2-rho))

# Arguments

- `p`: predicted value. Assumes that p is on a projected basis (i.e., in the `[0-Inf]` range).
- `y`: observed target variable.
- `w`: vector of weights.
"""
struct TweedieMetric{T<:AbstractFloat} <: Metric
    rho::T
end
TweedieMetric(; rho::Real=1.5f0) = TweedieMetric{Float32}(Tweedie(; rho).rho)

"""
    HuberMetric(; delta=1)
    (m::HuberMetric)(p, y)
    (m::HuberMetric)(p, y, w)

Huber evaluation metric, on the same scale as squared error.
Residuals within `delta` contribute `r²`. Larger residuals contribute `2 * delta * |r| - delta²`.
`delta` is a positive threshold, in the units of `y`.
Keyword construction uses the same validation and `Float32` storage as the `Huber` loss.
Generated positional and typed constructors are low-level, unvalidated paths.

# Arguments

- `p`: predicted value, on the same scale as `y`.
- `y`: observed target variable.
- `w`: vector of weights.
"""
struct HuberMetric{T<:AbstractFloat} <: Metric
    delta::T
end
HuberMetric(; delta::Real=1f0) = HuberMetric{Float32}(Huber(; delta).delta)

"""
    mse(p, y)
    mse(p, y, w)

Mean squared error evaluation metric.

# Arguments

- `p`: predicted value.
- `y`: observed target variable.
- `w`: vector of weights.
"""
const mse = MSEMetric()
function (::MSEMetric)(p, y)
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += (y[i] - p[i])^2
    end
    return metric / length(p)
end
function (::MSEMetric)(p, y, w)
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += (y[i] - p[i])^2 * w[i]
    end
    return metric / sum(w)
end

"""
    rmse(p, y)
    rmse(p, y, w)

Root mean squared error evaluation metric.

# Arguments

- `p`: predicted value.
- `y`: observed target variable.
- `w`: vector of weights
"""
const rmse = RMSEMetric()
(::RMSEMetric)(p, y) = sqrt(mse(p, y))
(::RMSEMetric)(p, y, w) = sqrt(mse(p, y, w))

"""
    mae(p, y)
    mae(p, y, w)

Mean absolute error evaluation metric.

# Arguments

- `p`: predicted value.
- `y`: observed target variable.
- `w`: vector of weights.
"""
const mae = MAEMetric()
function (::MAEMetric)(p, y)
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += abs(y[i] - p[i])
    end
    return metric / length(p)
end
function (::MAEMetric)(p, y, w)
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += abs(y[i] - p[i]) * w[i]
    end
    return metric / sum(w)
end

"""
    logloss(p, y)
    logloss(p, y, w)

Log loss evaluation metric.
ylog(p) + (1-y)log(1-p)

# Arguments

- `p`: predicted value. Assumes that p is on a projected basis (i.e., in the `[0-1]` range).
- `y`: observed target variable.
- `w`: vector of weights.
"""
const logloss = LogLossMetric()
function (::LogLossMetric)(p, y)
    ϵ = eps(eltype(y)(1e-7))
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += -(y[i] * log(p[i] + ϵ) + (1 - y[i]) * log(1 - p[i] + ϵ))
    end
    return metric / length(p)
end
function (::LogLossMetric)(p, y, w)
    ϵ = eps(eltype(y)(1e-7))
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += -(y[i] * log(p[i] + ϵ) + (1 - y[i]) * log(1 - p[i] + ϵ)) * w[i]
    end
    return metric / sum(w)
end

"""
    poisson_deviance(p, y)
    poisson_deviance(p, y, w)

Poisson deviance evaluation metric.
`𝐷 = 2 * (y * log(y/p) + p - y)`

# Arguments

- `p`: predicted value. Assumes that p is on a projected basis (i.e., in the `[0-Inf]` range).
- `y`: observed target variable.
- `w`: vector of weights.
"""
const poisson_deviance = PoissonMetric()
function (::PoissonMetric)(p, y)
    ϵ = eps(eltype(p)(1e-7))
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += 2 * (y[i] * log(y[i] / p[i] + ϵ) + p[i] - y[i])
    end
    return metric / length(p)
end
function (::PoissonMetric)(p, y, w)
    ϵ = eps(eltype(p)(1e-7))
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += 2 * (y[i] * log(y[i] / p[i] + ϵ) + p[i] - y[i]) * w[i]
    end
    return metric / sum(w)
end

"""
    gamma_deviance(p, y)
    gamma_deviance(p, y, w)

Gamma deviance evaluation metric.
`𝐷 = 2 * (log(μ/y) + y/μ - 1)`

# Arguments

- `p`: predicted value. Assumes that p is on a projected basis (i.e., in the `[0-Inf]` range).
- `y`: observed target variable.
- `w`: vector of weights.
"""
const gamma_deviance = GammaMetric()
function (::GammaMetric)(p, y)
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += 2 * (log(p[i] / y[i]) + y[i] / p[i] - 1)
    end
    return metric / length(p)
end
function (::GammaMetric)(p, y, w)
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += 2 * (log(p[i] / y[i]) + y[i] / p[i] - 1) * w[i]
    end
    return metric / sum(w)
end

"""
    tweedie_deviance(p, y)
    tweedie_deviance(p, y, w)

Tweedie deviance at the default power `rho = 1.5`. Same evaluation as [`TweedieMetric`](@ref).
"""
const tweedie_deviance = TweedieMetric()
function (m::TweedieMetric)(p, y)
    rho = eltype(p)(m.rho)
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += 2 * (y[i]^(2 - rho) / (1 - rho) / (2 - rho) - y[i] * p[i]^(1 - rho) / (1 - rho) + p[i]^(2 - rho) / (2 - rho))
    end
    return metric / length(p)
end
function (m::TweedieMetric)(p, y, w)
    rho = eltype(p)(m.rho)
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        metric += 2 * (y[i]^(2 - rho) / (1 - rho) / (2 - rho) - y[i] * p[i]^(1 - rho) / (1 - rho) + p[i]^(2 - rho) / (2 - rho)) * w[i]
    end
    return metric / sum(w)
end

function (m::HuberMetric)(p, y)
    delta = eltype(p)(m.delta)
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        r = y[i] - p[i]
        ar = abs(r)
        metric += ifelse(ar <= delta, r^2, 2 * delta * ar - delta^2)
    end
    return metric / length(p)
end
function (m::HuberMetric)(p, y, w)
    delta = eltype(p)(m.delta)
    metric = zero(eltype(p))
    @turbo for i in eachindex(y)
        r = y[i] - p[i]
        ar = abs(r)
        metric += ifelse(ar <= delta, r^2, 2 * delta * ar - delta^2) * w[i]
    end
    return metric / sum(w)
end

const metric_dict = Dict{Symbol,Metric}(
    :mse => mse,
    :rmse => rmse,
    :mae => mae,
    :logloss => logloss,
    :poisson => poisson_deviance,
    :gamma => gamma_deviance,
    :tweedie => tweedie_deviance,
    :huber => HuberMetric(),
)

"""
    get_metric(name, hp) -> Metric

Metric instance for `name`. `hp` is the hyperparameter source.
`HuberMetric` reads `hp.delta` and `TweedieMetric` reads `hp.rho`.
Other metrics take no parameters from `hp`.
"""
get_metric(name::Symbol, hp) = build_metric(metric_dict[name], hp)
build_metric(::HuberMetric, hp) = HuberMetric(; delta=hp.delta)
build_metric(::TweedieMetric, hp) = TweedieMetric(; rho=hp.rho)
build_metric(m::Metric, hp) = m

is_maximise(::Metric) = false

end # module
