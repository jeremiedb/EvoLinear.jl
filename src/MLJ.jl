function MMI.fit(learner::EvoLinearRegressor, verbosity::Int, A, y, w=nothing)
    A = isa(A, AbstractMatrix) ? Tables.columntable(Tables.table(A)) : Tables.columntable(A)
    m, cache = init(learner; features=A, target=y, weight=w)
    while m.info[:nrounds] < learner.nrounds
        fit!(m, cache, learner)
    end
    report = _mlj_report(m)
    return m, (cache=cache, model=deepcopy(learner)), report
end

"""
    okay_to_continue(model, fitresult, cache)

Whether `MMI.update` may extend the existing fit instead of retraining.

Boosting can only append rounds to an existing coefficient path, so continuing is valid only
when the requested model differs from the fitted one in `nrounds` alone, and `nrounds` has not
been reduced below the rounds already taken. Any other hyperparameter change requires a cold
restart, since the coefficients already fitted were updated under the previous values.
"""
function okay_to_continue(model, fitresult, cache)
    return MMI.is_same_except(model, cache.model, :nrounds) &&
           model.nrounds >= fitresult.info[:nrounds]
end

function MMI.update(learner::EvoLinearRegressor, verbosity::Integer, m, cache, A, y, w=nothing)
    if okay_to_continue(learner, m, cache)
        while m.info[:nrounds] < learner.nrounds
            fit!(m, cache.cache, learner)
        end
        cache = (cache=cache.cache, model=deepcopy(learner))
        report = _mlj_report(m)
    else
        m, cache, report = MMI.fit(learner, verbosity, A, y, w)
    end
    return m, cache, report
end

function _mlj_report(m)
    names = m.info[:feature_names]
    return (coef=m.coef, bias=m.bias, features=names, names=names)
end

predict(::EvoLinearRegressor, m::EvoLinearModel, A) = m(A)

# For EarlyStopping.jl supportm
MMI.iteration_parameter(::Type{<:EvoLinearTypes}) = :nrounds

# Metadata
MMI.metadata_pkg.(
    (EvoLinearRegressor),
    name="EvoLinear",
    uuid="ab853011-1780-437f-b4b5-5de6f4777246",
    url="https://github.com/jeremiedb/EvoLinear.jl",
    julia=true,
    license="MIT",
    is_wrapper=false,
)

MMI.metadata_model(
    EvoLinearRegressor,
    input_scitype=Union{
        MMI.Table(MMI.Continuous, MMI.Count, MMI.OrderedFactor),
    },
    target_scitype=AbstractVector{<:MMI.Continuous},
    supports_weights=true,
    path="EvoLinear.EvoLinearRegressor",
)
