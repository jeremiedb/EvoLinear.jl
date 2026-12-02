using EvoLinear: logit, sigmoid
using StatsBase: sample
using MLJBase
using Random: Xoshiro

##################################################
### Regression - small data
##################################################
features = rand(10_000) .* 5 .- 2
X = reshape(features, (size(features)[1], 1))
Y = sin.(features) .* 0.5 .+ 0.5
Y = logit(Y) + randn(size(Y))
Y = sigmoid(Y)
y = Y
X = MLJBase.table(X)

# linear regression
model = EvoLinearRegressor(loss=:mse, nrounds=10)
# logistic regression
model = EvoLinearRegressor(loss=:logloss, nrounds=4)

mach = machine(model, X, y)
train, test = partition(eachindex(y), 0.7, shuffle=true); # 70:30 split
fit!(mach, rows=train, verbosity=1)

mach.model.nrounds += 2
fit!(mach, rows=train, verbosity=1)
mach.fitresult.info[:nrounds]

# predict on train data
pred_train = predict(mach, selectrows(X, train))
mean(abs.(pred_train - selectrows(Y, train)))

# predict on test data
pred_test = predict(mach, selectrows(X, test))
mean(abs.(pred_test - selectrows(Y, test)))

@test MLJBase.iteration_parameter(EvoLinearRegressor) == :nrounds


####################################################################################
# tests that `update` handles data correctly in the case of a cold restart:
####################################################################################
X = MLJBase.table(rand(5, 2))
y = rand(5)
model = EvoLinearRegressor(loss=:mse)
data = MLJBase.reformat(model, X, y);
f, c, r = MLJBase.fit(model, 2, data...);
f.info
model.L2 = 0.1
model.nrounds += 2
MLJBase.update(model, 2, f, c, data...)
f.info[:nrounds]

X = rand(5, 2)
y = rand(5)
model = EvoLinearRegressor(loss=:mse)
data = MLJBase.reformat(model, X, y);
f, c, r = MLJBase.fit(model, 2, data...);
model.L2 = 0.1
model.nrounds += 2
MLJBase.update(model, 2, f, c, data...)
MLJBase.update(model, 2, f, c, data...)

@testset "update cold restart" begin
    rng = Xoshiro(42)
    X = MLJBase.table(rand(rng, 40, 3))
    y = rand(rng, 40)
    w = rand(rng, 40)

    model = EvoLinearRegressor(; nrounds=3, eta=0.5, L2=0)
    data = MLJBase.reformat(model, X, y, w)
    f, c, r = MLJBase.fit(model, 0, data...)
    @test r.features == r.names
    @test f.info[:nrounds] == 3
    p0 = MLJBase.predict(model, f, X)

    model2 = EvoLinearRegressor(; nrounds=3, eta=0.5, L2=1)
    f2, _, _ = MLJBase.update(model2, 0, f, c, data...)
    f3, _, _ = MLJBase.fit(model2, 0, data...)
    p2 = MLJBase.predict(model2, f2, X)
    @test p2 ≈ MLJBase.predict(model2, f3, X)
    @test !(p2 ≈ p0)

    model3 = EvoLinearRegressor(; nrounds=1, eta=0.5, L2=0)
    f4, _, _ = MLJBase.update(model3, 0, f, c, data...)
    @test f4.info[:nrounds] == 1

    model4 = EvoLinearRegressor(; nrounds=5, eta=0.5, L2=0)
    f5, _, _ = MLJBase.update(model4, 0, f, c, data...)
    f6, _, _ = MLJBase.fit(model4, 0, data...)
    @test f5.info[:nrounds] == 5
    @test MLJBase.predict(model4, f5, X) ≈ MLJBase.predict(model4, f6, X)
end
