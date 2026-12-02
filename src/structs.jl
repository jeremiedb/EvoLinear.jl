mutable struct EvoLinearRegressor <: MMI.Deterministic
    loss::Symbol
    metric::Symbol
    updater::Symbol
    nrounds::Int
    eta::Float32
    L1::Float32
    L2::Float32
    delta::Float32
    rho::Float32
    early_stopping_rounds::Int
    early_stopping_tolerance::Float64
    seed::Int
end

"""
    EvoLinearRegressor(; kwargs...)


A model type for constructing an EvoLinearRegressor, based on [EvoLinear.jl](https://github.com/jeremiedb/EvoLinear.jl), and implementing both an internal API and the MLJ model interface.

# Keyword arguments

- `loss=:mse`: loss function to be minimised. 
    Can be one of:

    - `:mse`
    - `:logloss`
    - `:poisson`
    - `:gamma`: gamma deviance. The Newton step uses the Fisher weight `2` (expected curvature under a log link). The gradient stays the observed deviance gradient.
    - `:tweedie`
    - `:huber`: Huber loss on the same scale as `:mse`. Residuals within `delta` use squared error. Beyond `delta` the loss is linear, so those rows contribute to the gradient and not to the curvature.
- `metric`:     The evaluation metric used to track evaluation data and serves as a basis for early stopping. Supported metrics are: 
  - `:mse`:     Mean squared error. Adapted for general regression models.
  - `:rmse`:    Root mean squared error. Adapted for general regression models.
  - `:mae`:     Mean absolute error. Adapted for general regression models.
  - `:logloss`: Adapted for `logistic` regression models.
  - `:poisson`: Poisson deviance. Adapted for count models.
  - `:gamma`:   Gamma deviance. Adapted to regression problems on Gamma-like, positively distributed targets.
  - `:tweedie`: Tweedie deviance. Adapted to regression problems on Tweedie-like, positively distributed targets with probability mass at `y == 0`.
  - `:huber`: Huber loss, with the learner's `delta`. Adapted for regression with occasional large residuals.
- `nrounds=10`: maximum number of training rounds.
- `early_stopping_rounds=typemax(Int)`: consecutive evaluation rounds without a sufficient metric improvement after which fitting stops. Used only when `deval` is passed to `fit`.
- `early_stopping_tolerance=0`: an evaluation metric must improve by more than this amount to reset the early-stopping counter. `0` counts any strict improvement.
- `eta=1`: Learning rate on the coefficient step. Typically in the range `[1e-2, 1]`. The intercept is not scaled by `eta`.
- `L1=0`: Soft threshold, in coefficient units, applied to each feature's diagonal Newton target. A target with absolute value at most `L1` is set to 0; a larger target is shrunk toward 0 by `L1`. The intercept is not penalized. Typically in the `[0, 1]` range on normalized features.
- `L2=0`: Ridge penalty `(L2 * Σw / 2) * βⱼ²` on each coefficient, where `Σw` is the sum of observation weights. The Newton step adds `L2 * Σw * βⱼ` to the gradient and `L2 * Σw` to the curvature. The intercept is not penalized. Typically in the `[0, 1]` range on normalized features.
- `delta=1`: Positive threshold for `:huber`, in the units of `y`. Residuals at most `delta` are squared. Larger residuals are linear. Stored on the Huber loss and the Huber metric. Other losses and metrics do not read it.
- `rho=1.5`: Power for `:tweedie`, with `1 < rho < 2`, shared by the Tweedie loss and the Tweedie metric. Other losses and metrics do not read it.
- `seed::Int=123`: random seed.
- `updater=:all`: training method. Only `:all` is supported. Each round takes a full Newton step on the unpenalized intercept, recomputes predictions, then updates every coefficient from that snapshot with a diagonal Newton step (`eta`, `L1`, and `L2` apply to the coefficients only).

With the coefficients held fixed, that intercept step is the exact minimizer for squared error and the standard GLM Newton update for the other losses. Refitting it before the coefficients clears the residual offset, including when features are not centered. A coefficient or intercept whose curvature is numerically zero is left unchanged, so a zero column or a saturated probability cannot produce an infinite step.

# Internal API

Use `config = EvoLinearRegressor()` to construct a hyperparameter struct with default hyperparameters.
Provide keyword arguments as listed above to override defaults, for example:

```julia
EvoLinearRegressor(loss=:logloss, L1=1e-3, L2=1e-2, nrounds=100)
```

## Training model

A model is built using [`fit`](@ref):

```julia
config = EvoLinearRegressor()
m = fit(config, data; feature_names, target_name)
```

## Inference

The fitted result is an `EvoLinearModel` which acts as a prediction function when passed a feature matrix as an argument.  

```julia
preds = m(x)
```

# MLJ Interface

From MLJ, the type can be imported using:

```julia
EvoLinearRegressor = @load EvoLinearRegressor pkg=EvoLinear
```

Use `model = EvoLinearRegressor()` to construct an instance with default hyperparameters.
Provide keyword arguments to override hyperparameter defaults, as in `EvoLinearRegressor(loss=...)`.

## Training model

In MLJ or MLJBase, bind an instance `model` to data with `mach = machine(model, X, y)` where: 

- `X`: any table of input features (e.g., a `DataFrame`) whose columns
  each have one of the following element scitypes: `Continuous`,
  `Count`, or `<:OrderedFactor`; check column scitypes with `schema(X)`
- `y`: is the target, which can be any `AbstractVector` whose element
  scitype is `<:Continuous`; check the scitype
  with `scitype(y)`

Train the machine using `fit!(mach, rows=...)`.

## Operations

  - `predict(mach, Xnew)`: return predictions of the target given
  features `Xnew` having the same scitype as `X` above. Predictions
  are deterministic.

## Fitted parameters

The fields of `fitted_params(mach)` are:

- `:fitresult`: the `EvoLinearModel` object returned by the EvoLinear.jl fitting algorithm.

## Report

The fields of `report(mach)` are:

- `:coef`: Vector of coefficients (βs) associated to each of the features.
- `:bias`: Value of the bias.
- `:features`: Names of each of the features. Same key as EvoTrees and NeuroTabModels.
- `:names`: The same names as `:features`.

"""
function EvoLinearRegressor(; kwargs...)

    # default arguments
    args = Dict{Symbol,Any}(
        :loss => :mse,
        :metric => nothing,
        :updater => :all,
        :nrounds => 10,
        :eta => 1,
        :L1 => 0,
        :L2 => 0,
        :delta => 1,
        :rho => 1.5,
        :early_stopping_rounds => typemax(Int),
        :early_stopping_tolerance => 0.0,
        :seed => 123
    )

    args_ignored = setdiff(keys(kwargs), keys(args))
    length(args_ignored) > 0 &&
        @info "The following kwargs are not supported and will be ignored: $(args_ignored)."

    args_override = intersect(keys(args), keys(kwargs))
    for arg in args_override
        args[arg] = kwargs[arg]
    end

    _loss_list = [:mse, :logloss, :poisson, :gamma, :tweedie, :huber]
    loss = Symbol(args[:loss])
    if loss ∉ _loss_list
        error("Invalid loss. Must be one of: $_loss_list")
    end

    _metric_list = [:mse, :rmse, :mae, :logloss, :poisson, :gamma, :tweedie, :huber]
    if isnothing(args[:metric])
        metric = loss
    else
        metric = Symbol(args[:metric])
    end
    if metric ∉ _metric_list
        error("Invalid metric. Must be one of: $_metric_list")
    end

    delta = Float32(args[:delta])
    delta > 0 || error("delta must be positive. Got $(args[:delta]).")
    early_stopping_rounds = Int(args[:early_stopping_rounds])
    early_stopping_rounds >= 0 ||
        error("early_stopping_rounds must be non-negative. Got $(args[:early_stopping_rounds]).")
    early_stopping_tolerance = Float64(args[:early_stopping_tolerance])
    early_stopping_tolerance >= 0 ||
        error("early_stopping_tolerance must be non-negative. Got $(args[:early_stopping_tolerance]).")

    model = EvoLinearRegressor(
        loss,
        metric,
        args[:updater],
        args[:nrounds],
        args[:eta],
        args[:L1],
        args[:L2],
        delta,
        Float32(args[:rho]),
        early_stopping_rounds,
        early_stopping_tolerance,
        args[:seed])

    return model
end

mutable struct EvoLinearModel{L<:Loss,A,B}
    loss::L
    coef::A
    bias::B
    info::Dict{Symbol,Any}
end
EvoLinearModel(loss::Loss; coef, bias, info) = EvoLinearModel(loss, coef, bias, info)
EvoLinearModel(loss::Type{<:Loss}; coef, bias, info) = EvoLinearModel(loss(); coef, bias, info)
function EvoLinearModel(loss::Symbol; coef, bias, info, delta=1.0f0, rho=1.5f0)
    return EvoLinearModel(build_loss((; loss, delta, rho)); coef, bias, info)
end

const EvoLinearTypes = Union{EvoLinearRegressor}
