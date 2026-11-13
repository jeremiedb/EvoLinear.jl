"""
    predict(m::EvoLinearModel, data; proj::Bool=true)

Predictions from an EvoLinear model.
"""
function predict(m::EvoLinearModel, data; proj::Bool=true)
    p = m(data; proj)
    return p
end

function (m::EvoLinearModel)(x::AbstractMatrix; proj::Bool=true)
    p = Vector{eltype(x)}(undef, size(x, 1))
    _linpred!(p, m, x)
    proj ? proj!(m.loss, p) : nothing
    return p
end
function (m::EvoLinearModel)(p::AbstractVector, x::AbstractMatrix; proj::Bool=true)
    _linpred!(p, m, x)
    proj ? proj!(m.loss, p) : nothing
    return nothing
end

function _linpred!(p, m, x)
    mul!(p, x, m.coef)
    p .+= m.bias
    return p
end
function (m::EvoLinearModel)(data; proj::Bool=true)

    Tables.istable(data) || error("data must be Table compatible")

    T = Float32
    feature_names = m.info[:feature_names]
    nobs = Tables.DataAPI.nrow(data)
    nfeats = length(feature_names)

    x = zeros(T, nobs, nfeats)
    @threads for j in axes(x, 2)
        @views x[:, j] .= Tables.getcolumn(data, feature_names[j])
    end

    p = Vector{T}(undef, nobs)
    _linpred!(p, m, x)
    proj ? proj!(m.loss, p) : nothing
    return p
end


"""
    proj!(loss, p)

Performs a reprojection from raw linear basis to loss-specific actual prediction.
"""
function proj!(::Union{MSE,Huber}, p)
    return nothing
end
function proj!(::LogLoss, p)
    p .= sigmoid.(p)
    return nothing
end
function proj!(::Union{Poisson,Gamma,Tweedie}, p)
    p .= exp.(p)
    return nothing
end

function project!(::Union{MSE,Huber}, p, η)
    p .= η
    return nothing
end
function project!(::LogLoss, p, η)
    @. p = sigmoid(η)
    return nothing
end
function project!(::Union{Poisson,Gamma,Tweedie}, p, η)
    @. p = exp(η)
    return nothing
end
