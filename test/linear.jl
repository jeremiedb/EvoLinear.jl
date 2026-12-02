@testset "Constructors" begin
    seed!(121)
    nobs = 1_000
    nfeats = 10
    T = Float32

    x_train = randn(T, nobs, nfeats)
    coef = randn(T, nfeats)
    y_train = x_train * coef .+ rand(T, nobs) * T(0.1)

    config = EvoLinearRegressor(nrounds=10, loss=:mse, L1=0, L2=1)
    m = EvoLinear.EvoLinearModel(:mse; coef=rand(3), bias=rand(), info=Dict{Symbol,Any}())
    m = EvoLinear.EvoLinearModel(:mse; coef=rand(Float32, 3), bias=rand(Float32), info=Dict{Symbol,Any}())
    m = EvoLinear.EvoLinearModel(EvoLinear.loss_types[:mse]; coef=rand(3), bias=rand(), info=Dict{Symbol,Any}())
end

@testset "Parameterized losses and metrics" begin
    p = Float32[0.5, 2, 4]
    y = Float32[0, 1, 2]
    w = Float32[1, 3, 2]
    g, h = similar(p), similar(p)

    for (name, parameter, value) in ((:tweedie, :rho, 1.3), (:huber, :delta, 0.75))
        config = Dict("loss" => String(name), String(parameter) => value)
        learner = EvoLinearRegressor(; (Symbol(k) => v for (k, v) in config)...)
        loss = EvoLinear.build_loss(learner)
        metric = EvoLinear.get_metric(name, learner)
        params = (; (parameter => value,)...)
        loss_constructor = EvoLinear.loss_types[name]
        metric_constructor = name == :tweedie ? EvoLinear.Metrics.TweedieMetric : EvoLinear.Metrics.HuberMetric
        @test loss == loss_constructor(; params...)
        @test metric == metric_constructor(; params...)
        @test EvoLinear.build_loss((; loss=name, params...)) == loss
        @test EvoLinear.get_metric(name, params) == metric
        @test_throws MethodError loss_constructor(; typo=value)
        @test_throws MethodError metric_constructor(; typo=value)
        model = EvoLinearModel(name; coef=Float32[0], bias=0f0,
            info=Dict{Symbol,Any}(), (parameter => value,)...)
        @test getproperty(model.loss, parameter) ≈ value

        value = Float32(value)
        EvoLinear.residuals!(loss, g, h, y, p, w)
        if name == :tweedie
            rho = value
            deviance = 2 .* (y .^ (2 - rho) ./ (1 - rho) ./ (2 - rho) .-
                y .* p .^ (1 - rho) ./ (1 - rho) .+ p .^ (2 - rho) ./ (2 - rho))
            @test g ≈ 2 .* (p .^ (2 - rho) .- y .* p .^ (1 - rho)) .* w
            @test h ≈ 2 .* ((2 - rho) .* p .^ (2 - rho) .-
                (1 - rho) .* y .* p .^ (1 - rho)) .* w
        else
            delta = value
            r = p .- y
            deviance = ifelse.(abs.(r) .<= delta, r .^ 2, 2 .* delta .* abs.(r) .- delta^2)
            @test g ≈ 2 .* clamp.(r, -delta, delta) .* w
            @test h ≈ ifelse.(abs.(r) .<= delta, 2 .* w, 0)
        end
        @test metric(p, y) ≈ sum(deviance) / length(y)
        @test metric(p, y, w) ≈ sum(deviance .* w) / sum(w)
    end

    learner = EvoLinearRegressor(loss=:mse, metric=:tweedie, rho=1.7)
    @test EvoLinear.build_loss(learner) == EvoLinear.MSE()
    metric = EvoLinear.get_metric(learner.metric, learner)
    @test metric(p, y) ≈ EvoLinear.Metrics.TweedieMetric(; rho=1.7)(p, y)

    for constructor in (EvoLinear.Tweedie, EvoLinear.Metrics.TweedieMetric)
        for rho in (1, 2, NaN, Inf, 1 + eps(Float64))
            @test_throws ArgumentError constructor(; rho)
        end
    end
end

@testset "MSE" begin
    seed!(121)
    nobs = 100_000
    nfeats = 100
    T = Float32

    x = randn(T, nobs, nfeats)
    dtrain = DataFrame(x, :auto)
    feature_names = names(dtrain)
    coef = randn(T, nfeats)
    dtrain.y = x * coef .+ rand(T, nobs) * T(0.1)
    target_name = :y

    config = EvoLinearRegressor(nrounds=10, loss=:mse, L1=0, L2=0)
    m0 = EvoLinear.fit(config, dtrain; target_name, feature_names)
    @test m0.coef ≈ coef atol=0.05

    m0B = EvoLinear.fit(config, dtrain; target_name)
    @test m0.coef == m0B.coef

    m1, cache = EvoLinear.init(config, dtrain; target_name, feature_names)
    for i = 1:config.nrounds
        EvoLinear.fit!(m1, cache, config)
    end

    coef_diff = m0.coef .- m1.coef
    @info "max coef diff" maximum(coef_diff)
    @info "min coef diff" minimum(coef_diff)
    @test all(m0.coef .≈ m1.coef)
    p = m0(dtrain)

    metric_mse = EvoLinear.Metrics.mse(p, dtrain[!, target_name])
    metric_mae = EvoLinear.Metrics.mae(p, dtrain[!, target_name])
    @test metric_mse < 0.12
    @test metric_mae < 0.28
end

@testset "L1/L2 regularization" begin
    seed!(121)
    nobs = 100_000
    nfeats = 100
    T = Float32

    x = randn(T, nobs, nfeats)
    dtrain = DataFrame(x, :auto)
    feature_names = names(dtrain)
    coef = randn(T, nfeats)
    dtrain.y = x * coef .+ rand(T, nobs) * T(0.1)
    target_name = :y

    config = EvoLinearRegressor(nrounds=10, loss=:mse, L1=0, L2=0)
    m0 = EvoLinear.fit(config, dtrain; target_name, feature_names)
    @test sum(m0.coef .== 0) >= 0

    config = EvoLinearRegressor(nrounds=10, loss=:mse, L1=1, L2=0)
    m1 = EvoLinear.fit(config, dtrain; target_name, feature_names)
    @test sum(m1.coef .== 0) >= 10

    config = EvoLinearRegressor(nrounds=10, loss=:mse, L1=0, L2=10)
    m2 = EvoLinear.fit(config, dtrain; target_name, feature_names)
    @test sum(abs.(m2.coef)) < sum(abs.(m0.coef))
end

@testset "Penalty fixed point and intercept" begin
    # Two orthogonal ±1 columns. Squared error, so one diagonal Newton step is exact.
    n = 8
    x1 = Float32[1, 1, 1, 1, -1, -1, -1, -1]
    x2 = Float32[1, 1, -1, -1, 1, 1, -1, -1]
    dtrain = DataFrame(x1=x1, x2=x2, y=2 .* x1 .+ Float32(0.2) .* x2)

    m_ols = EvoLinear.fit(EvoLinearRegressor(nrounds=3, loss=:mse, eta=1, L1=0, L2=0), dtrain; target_name=:y)
    @test m_ols.coef ≈ Float32[2, 0.2]
    @test m_ols.bias ≈ 0 atol=1e-6

    # β = 2 β_ols / (2 + L2) for this design. L2 = 2 → half the least-squares coefficients.
    m_l2 = EvoLinear.fit(EvoLinearRegressor(nrounds=3, loss=:mse, eta=1, L1=0, L2=2), dtrain; target_name=:y)
    @test m_l2.coef ≈ Float32[1, 0.1]
    @test m_l2.bias ≈ 0 atol=1e-6

    # Soft threshold of 0.5 keeps the strong feature, shrunk, and drops the weak one.
    m_l1 = EvoLinear.fit(EvoLinearRegressor(nrounds=3, loss=:mse, eta=1, L1=Float32(0.5), L2=0), dtrain; target_name=:y)
    @test m_l1.coef[1] ≈ Float32(1.5)
    @test m_l1.coef[2] == 0
    @test m_l1.bias ≈ 0 atol=1e-6

    # The intercept takes a full unpenalized step even when eta, L1, and L2 would shrink coefficients.
    n2 = 32
    dint = DataFrame(x=zeros(Float32, n2), y=fill(Float32(3), n2))
    m_int = EvoLinear.fit(
        EvoLinearRegressor(nrounds=1, loss=:mse, eta=Float32(0.1), L1=5, L2=5),
        dint;
        target_name=:y,
    )
    @test m_int.bias ≈ 3
    @test m_int.coef[1] == 0

    # A zero column has no curvature. The step must stay finite and at zero.
    dzero = DataFrame(x1=x1, x2=zeros(Float32, n), y=2 .* x1)
    m_zero = EvoLinear.fit(EvoLinearRegressor(nrounds=3, loss=:mse, L1=0, L2=0), dzero; target_name=:y)
    @test all(isfinite, m_zero.coef)
    @test isfinite(m_zero.bias)
    @test m_zero.coef[1] ≈ 2
    @test m_zero.coef[2] == 0
end


@testset "Logistic" begin
    seed!(121)
    nobs = 100_000
    nfeats = 100
    T = Float32

    x = randn(T, nobs, nfeats)
    dtrain = DataFrame(x, :auto)
    feature_names = names(dtrain)
    coef = randn(T, nfeats)
    dtrain.y = EvoLinear.sigmoid.(x * coef .+ rand(T, nobs) * T(0.1))
    dtrain.w = ones(T, nobs)
    target_name = :y
    weight_name = :w

    config = EvoLinearRegressor(nrounds=10, loss=:logloss, L1=1e-2, L2=1e-3)
    m = EvoLinear.fit(config, dtrain; target_name, feature_names)

    p = m(dtrain)
    p1 = EvoLinear.predict(m, dtrain)
    @test all(p .== p1)

    metric = EvoLinear.Metrics.logloss(p, dtrain[!, target_name])
    metric_w = EvoLinear.Metrics.logloss(p, dtrain[!, target_name], dtrain[!, weight_name])
    @test metric ≈ metric_w
    @test metric < 0.2
end


@testset "Poisson" begin
    seed!(121)
    nobs = 100_000
    nfeats = 100
    T = Float32

    x = randn(T, nobs, nfeats)
    dtrain = DataFrame(x, :auto)
    feature_names = names(dtrain)
    coef = randn(T, nfeats) ./ 10
    dtrain.y = exp.(x * coef .+ rand(T, nobs) * T(0.1))
    dtrain.w = ones(T, nobs)
    target_name = :y
    weight_name = :w

    # Penalties are checked in the fixed-point test. L1 = 0.01 shrinks coefficients of this scale.
    config = EvoLinearRegressor(nrounds=10, loss=:poisson, L1=0, L2=0)
    m = EvoLinear.fit(config, dtrain; target_name, feature_names, weight_name)
    p = m(dtrain)

    metric = EvoLinear.Metrics.poisson_deviance(p, dtrain[!, target_name])
    metric_w = EvoLinear.Metrics.poisson_deviance(p, dtrain[!, target_name], dtrain[!, weight_name])

    @test metric ≈ metric_w
    @test metric < 0.005
end

@testset "Gamma" begin
    seed!(121)
    nobs = 100_000
    nfeats = 100
    T = Float32

    x = randn(T, nobs, nfeats)
    dtrain = DataFrame(x, :auto)
    feature_names = names(dtrain)
    coef = randn(T, nfeats) ./ 10
    dtrain.y = exp.(x * coef .+ rand(T, nobs) * T(0.1))
    dtrain.w = ones(T, nobs)
    target_name = :y
    weight_name = :w

    config = EvoLinearRegressor(nrounds=10, loss=:gamma, L1=0, L2=0)
    m = EvoLinear.fit(config, dtrain; target_name, feature_names, weight_name)
    p = m(dtrain)

    metric = EvoLinear.Metrics.gamma_deviance(p, dtrain[!, target_name])
    metric_w = EvoLinear.Metrics.gamma_deviance(p, dtrain[!, target_name], dtrain[!, weight_name])

    @test metric ≈ metric_w
    @test metric < 0.005
end

@testset "Tweedie" begin
    seed!(121)
    nobs = 100_000
    nfeats = 100
    T = Float32

    x = randn(T, nobs, nfeats)
    dtrain = DataFrame(x, :auto)
    feature_names = names(dtrain)
    coef = randn(T, nfeats) ./ 10
    dtrain.y = exp.(x * coef .+ rand(T, nobs) * T(0.1))
    dtrain.w = ones(T, nobs)
    target_name = :y
    weight_name = :w

    config = EvoLinearRegressor(nrounds=10, loss=:tweedie, L1=0, L2=0)
    m = EvoLinear.fit(config, dtrain; target_name, feature_names, weight_name)
    p = m(dtrain)

    @test m.loss == EvoLinear.Tweedie()
    metric = EvoLinear.Metrics.tweedie_deviance(p, dtrain[!, target_name])
    metric_w = EvoLinear.Metrics.tweedie_deviance(p, dtrain[!, target_name], dtrain[!, weight_name])

    @test metric ≈ metric_w
    @test metric < 0.01
end

@testset "Huber" begin
    x1 = Float32[1, 1, 1, 1, -1, -1, -1, -1]
    x2 = Float32[1, 1, -1, -1, 1, 1, -1, -1]
    dtrain = DataFrame(x1=x1, x2=x2, y=2 .* x1 .+ Float32(0.2) .* x2)
    kw = (; nrounds=3, eta=1, L1=0, L2=0)
    m_mse = EvoLinear.fit(EvoLinearRegressor(; loss=:mse, kw...), dtrain; target_name=:y)
    m_h = EvoLinear.fit(EvoLinearRegressor(; loss=:huber, delta=1f6, kw...), dtrain; target_name=:y)
    @test m_h.coef ≈ m_mse.coef
    @test m_h.bias ≈ m_mse.bias atol=1e-5

    # Seven inliers at 0 and one outlier at 100. δ = 1, so one Newton step
    # lands on b = δ / n_inliers = 1/7 and stays there.
    y = zeros(Float32, 8)
    y[end] = 100
    dloc = DataFrame(x=zeros(Float32, 8), y=y)
    m_loc = EvoLinear.fit(EvoLinearRegressor(nrounds=3, loss=:huber, delta=1), dloc; target_name=:y)
    @test m_loc.bias ≈ 1 / 7
    @test m_loc.coef[1] == 0

    @test m_h.loss == EvoLinear.Huber(; delta=1f6)
    @test m_mse.loss == EvoLinear.MSE()
    @test m_loc.loss == EvoLinear.Huber(; delta=1)

    p = Float32[0.5, 2]
    yy = zeros(Float32, 2)
    huber = EvoLinear.Metrics.HuberMetric(; delta=1)
    @test huber(p, yy) ≈ (0.25 + 3) / 2
    w = Float32[1, 3]
    @test huber(p, yy, w) ≈ (0.25 + 9) / 4
    @test huber(p, yy, ones(Float32, 2)) ≈ huber(p, yy)
    for constructor in (EvoLinear.Huber, EvoLinear.Metrics.HuberMetric)
        for delta in (0, 0f0, -1.0, NaN, nextfloat(0.0))
            @test_throws ArgumentError constructor(; delta)
        end
    end
    @test_throws ErrorException EvoLinearRegressor(loss=:huber, delta=0)
    @test_throws ErrorException EvoLinearRegressor(loss=:huber, delta=-1)
end

@testset "Interface" begin
    @test_throws ErrorException EvoLinearRegressor(loss=:logistic)
    @test_throws ErrorException EvoLinearRegressor(loss=:linear)
    @test_throws ErrorException EvoLinearRegressor(early_stopping_tolerance=-0.1)
    @test_throws ErrorException EvoLinearRegressor(early_stopping_rounds=-1)

    x1 = Float32[1, 1, 1, 1, -1, -1, -1, -1]
    d = DataFrame(x1=x1, y=2 .* x1)
    kw = (; target_name=:y, deval=d, verbosity=0)
    m_tol = EvoLinear.fit(
        EvoLinearRegressor(nrounds=5, eta=1, L1=0, L2=0, early_stopping_rounds=1, early_stopping_tolerance=1e9),
        d; kw...,
    )
    m_tight = EvoLinear.fit(
        EvoLinearRegressor(nrounds=5, eta=1, L1=0, L2=0, early_stopping_rounds=1, early_stopping_tolerance=0),
        d; kw...,
    )
    @test m_tol.info[:nrounds] == 1
    @test m_tight.info[:nrounds] == 2
end
