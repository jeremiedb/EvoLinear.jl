function make_cache(loss, x, y, w, ∑w)
    T = eltype(x)
    nobs, nfeats = size(x)
    cache = (
        x=x,
        y=y,
        w=w,
        ∑w=∑w,
        η=zeros(T, nobs),
        p=zeros(T, nobs),
        g=zeros(T, nobs),
        h=zeros(T, nobs),
        ∇¹=zeros(T, nfeats),
        ∇²=zeros(T, nfeats),
        ∇b=zeros(T, 2),
    )
    if hessian_constant(loss)
        # β = 0 and b = 0, so η is already the starting linear predictor.
        # Curvature does not depend on the mean; `residuals!` is its only writer.
        project!(loss, cache.p, cache.η)
        residuals!(loss, cache.g, cache.h, y, cache.p, w)
        accumulate_diag!(cache.∇², x, cache.h)
    end
    return cache
end

function init(learner::EvoLinearRegressor; features, target, weight=nothing)

    T = Float32
    Tables.istable(features) || error("EvoLinear.fit(...) only accepts Tables compatible input for `features` (ex: named tuples, DataFrames...)")
    schema = Tables.schema(features)
    feature_names = collect(schema.names)

    nobs = Tables.DataAPI.nrow(features)
    nfeats = length(feature_names)

    x = zeros(T, nobs, nfeats)
    @threads for j in axes(x, 2)
        @views x[:, j] .= Tables.getcolumn(features, feature_names[j])
    end

    y = convert(Vector{T}, target)
    w = isnothing(weight) ? ones(T, nobs) : convert(Vector{T}, weight)
    ∑w = sum(w)

    info = Dict(
        :nrounds => 0,
        :feature_names => feature_names,
        :target_name => nothing,
        :weight_name => nothing)

    loss = build_loss(learner)
    cache = make_cache(loss, x, y, w, ∑w)
    m = EvoLinearModel(loss; coef=zeros(T, size(x, 2)), bias=zero(T), info=info)

    return m, cache
end


function init(learner::EvoLinearRegressor, dtrain; target_name, feature_names=nothing, weight_name=nothing)

    Tables.istable(dtrain) || error("EvoLinear.fit(...) only accepts Tables compatible input for `dtrain` (ex: named tuples, DataFrames...)")
    schema = Tables.schema(dtrain)
    target_name = Symbol(target_name)
    weight_name = isnothing(weight_name) ? nothing : Symbol(weight_name)

    if isnothing(feature_names)
        feature_names = Symbol[]
        for i in eachindex(schema.names)
            if (schema.types[i] <: Real) && (schema.names[i] ∉ [target_name, weight_name])
                push!(feature_names, schema.names[i])
            end
        end
    else
        isa(feature_names, AbstractVector) || error("feature_names must be a vector")
        feature_names = Symbol.(feature_names)
    end
    @assert isa(feature_names, Vector{Symbol})
    @assert Set(feature_names) <= Set(schema.names)

    T = Float32
    nobs = Tables.DataAPI.nrow(dtrain)
    nfeats = length(feature_names)

    x = zeros(T, nobs, nfeats)
    @threads for j in axes(x, 2)
        @views x[:, j] .= Tables.getcolumn(dtrain, feature_names[j])
    end

    y = Tables.getcolumn(dtrain, target_name)
    y = convert(Vector{T}, y)

    w = isnothing(weight_name) ? ones(T, nobs) : convert(Vector{T}, Tables.getcolumn(dtrain, weight_name))
    ∑w = sum(w)

    info = Dict(
        :nrounds => 0,
        :feature_names => feature_names,
        :target_name => target_name,
        :weight_name => weight_name)

    loss = build_loss(learner)
    cache = make_cache(loss, x, y, w, ∑w)
    m = EvoLinearModel(loss; coef=zeros(T, size(x, 2)), bias=zero(T), info=info)

    return m, cache
end


"""
    fit(
        learner::EvoLinearRegressor,
        dtrain;
        target_name,
        feature_names=nothing,
        weight_name=nothing,
        deval=nothing,
        print_every_n=9999,
        verbosity=1,
    )

Train a linear boosted model. `dtrain` is a `Tables.jl` table containing the features, the target, and optionally a weight column.

# Keyword arguments

- `target_name`: target column.
- `feature_names=nothing`: feature columns. When omitted, every real column other than the target and the weight is used.
- `weight_name=nothing`: optional sample-weight column.
- `deval=nothing`: optional evaluation table for the metric and early stopping.
- `print_every_n=9999`: log the evaluation metric every this many rounds.
- `verbosity=1`: `0` stays silent.

The metric, `early_stopping_rounds`, and `early_stopping_tolerance` come from `learner`, not from `fit` keywords.
"""
function fit(
    learner::EvoLinearRegressor,
    dtrain;
    target_name,
    feature_names=nothing,
    weight_name=nothing,
    deval=nothing,
    print_every_n=9999,
    verbosity=1
)

    m, cache = init(learner, dtrain; feature_names, target_name, weight_name)

    if !isnothing(deval)
        cb = CallBack(learner, deval; feature_names=m.info[:feature_names], target_name, weight_name)
        logger = init_logger(;
            learner.metric,
            maximise=is_maximise(cb.feval),
            learner.early_stopping_rounds,
            learner.early_stopping_tolerance,
        )
        update_logger!(logger, m, cb, 0)
        (verbosity > 0) && @info "initialization" metric = logger[:metrics][end]
    else
        logger = nothing
    end

    for iter = 1:learner.nrounds
        fit!(m, cache, learner)
        if !isnothing(logger)
            update_logger!(logger, m, cb, iter)
            if iter % print_every_n == 0 && verbosity > 0
                @info "iter $iter" metric = logger[:metrics][end]
            end
            (logger[:iter_since_best] >= logger[:early_stopping_rounds]) && break
        end
    end

    m.info[:logger] = logger
    return m
end

function fit!(m::EvoLinearModel, cache, learner::EvoLinearRegressor)

    if learner.updater == :all
        # Full Newton step on the unpenalized intercept, then a simultaneous
        # diagonal Newton step on the coefficients. The intercept is refit
        # first so the coefficient step sees the current residual offset.
        mul!(cache.η, cache.x, m.coef)
        cache.η .+= m.bias
        project!(m.loss, cache.p, cache.η)

        residuals!(m.loss, cache.g, cache.h, cache.y, cache.p, cache.w)
        cache.∇b[1] = sum(cache.g)
        cache.∇b[2] = sum(cache.h)
        b0 = m.bias
        update_bias!(m, cache.∇b, cache.∑w)
        Δb = m.bias - b0
        if !iszero(Δb)
            cache.η .+= Δb
            project!(m.loss, cache.p, cache.η)
        end

        residuals!(m.loss, cache.g, cache.h, cache.y, cache.p, cache.w)
        mul!(cache.∇¹, transpose(cache.x), cache.g)
        hessian_constant(m.loss) || accumulate_diag!(cache.∇², cache.x, cache.h)
        update_coef!(m, cache.∇¹, cache.∇², cache.∑w, learner)
    else
        @error "invalid updater"
    end
    m.info[:nrounds] += 1
    return nothing
end

function update_coef!(m, ∇¹, ∇², ∑w, learner)
    # Diagonal Newton step for L + (L2 * Σw / 2) * β², then soft-threshold the
    # target by L1 in coefficient units. `eta` blends toward that target.
    # Curvature at or below roundoff leaves the coefficient unchanged.
    coef = m.coef
    T = eltype(coef)
    λ = T(learner.L2) * T(∑w)
    τ = T(learner.L1)
    η = T(learner.eta)
    tol = eps(T) * max(T(∑w), one(T))
    @inbounds for j in eachindex(coef, ∇¹, ∇²)
        denom = ∇²[j] + λ
        if denom > tol
            θ = coef[j] - (∇¹[j] + λ * coef[j]) / denom
            mag = abs(θ) - τ
            θ = mag > 0 ? copysign(mag, θ) : zero(T)
            coef[j] += η * (θ - coef[j])
        end
    end
    return nothing
end

function update_bias!(m, ∇b, ∑w)
    # One full Newton step. Unpenalized, and not scaled by `eta`: with the
    # coefficients held fixed this is the exact intercept for squared error,
    # and the standard GLM Newton update otherwise.
    g, h = ∇b[1], ∇b[2]
    T = eltype(h)
    tol = eps(T) * max(T(∑w), one(T))
    if h > tol
        m.bias -= g / h
    end
    return nothing
end
