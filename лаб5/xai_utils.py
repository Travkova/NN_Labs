import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.base import BaseEstimator
from pathlib import Path

SEED = 42


def save_plot(folder, filename):
    plt.savefig(Path(folder) / (filename + '.png'), dpi=150, bbox_inches='tight')
    plt.show()
    plt.close('all')


def save_table(table, folder, filename):
    table.to_csv(Path(folder) / (filename + '.csv'), encoding='utf-8-sig')
    display_table(table)


def display_table(table):
    from IPython.display import display
    display(table.round(4))


def select_model(name, estimator, grids, preprocessor, X_train, y_train, X_val, y_val, classification):
    from sklearn.base import clone
    from sklearn.model_selection import ParameterGrid
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import mean_squared_error
    rows = []
    best_score = -np.inf
    best = None
    for params in ParameterGrid(grids):
        model = Pipeline([
            ('preprocessor', clone(preprocessor)),
            ('model', clone(estimator).set_params(**params))
        ])
        model.fit(X_train, y_train)
        if classification:
            score = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        else:
            score = -np.sqrt(mean_squared_error(y_val, model.predict(X_val)))
        rows.append({'model': name, 'params': str(params), 'validation_score': score})
        print(name, params, round(score, 4), flush=True)
        if score > best_score:
            best, best_score = model, score
    print('Лучшие параметры:', best.named_steps['model'].get_params())
    return best, pd.DataFrame(rows)


def make_predict(pipeline, classification):
    if classification:
        return lambda X: pipeline.predict_proba(X)[:, 1]
    return lambda X: pipeline.predict(X)


class PredictionAdapter(BaseEstimator):
    # Адаптер для sklearn.inspection: принимает исходные признаки.
    def __init__(self, predict_function):
        self.predict_function = predict_function

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return self.predict_function(X)


def permutation_table(predict, X, y, classification, repeats=10):
    def score(estimator, features, target):
        prediction = estimator.predict(features)
        if classification:
            return roc_auc_score(target, prediction)
        return -mean_absolute_error(target, prediction)
    result = permutation_importance(
        PredictionAdapter(predict), X, y, scoring=score,
        n_repeats=repeats, random_state=SEED, n_jobs=1
    )
    return pd.DataFrame({'importance': result.importances_mean,
                         'std': result.importances_std}, index=X.columns).sort_values('importance', ascending=False)


def plot_importance(table, title, folder, filename, xlabel, error=False, top=10):
    part = table.head(top).iloc[::-1]
    plt.figure(figsize=(9, max(4, .35 * len(part))))
    plt.barh(part.index, part['importance'], xerr=part['std'] if error else None, capsize=3)
    plt.axvline(0, color='gray', linewidth=.8)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    save_plot(folder, filename)


def plot_pdp(predict, X, features, name, folder, classification):
    # Для каждого значения признака меняем только его во всех объектах.
    # Затем усредняем прогнозы; предобработка применяется внутри predict.
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4), squeeze=False)
    rows = []
    for ax, feature in zip(axes.ravel(), features):
        column = X[feature].dropna()
        if pd.api.types.is_numeric_dtype(column) and column.nunique() > 15:
            values = np.unique(column.quantile(np.linspace(.05, .95, 20)).to_numpy())
        else:
            values = np.sort(column.unique())
        means = []
        for value in values:
            changed = X.copy()
            changed[feature] = value
            means.append(float(np.mean(predict(changed))))
        if pd.api.types.is_numeric_dtype(column):
            ax.plot(values, means, marker='o', markersize=3)
        else:
            ax.plot([str(v) for v in values], means, marker='o', markersize=3)
            ax.tick_params(axis='x', labelrotation=60)
        ax.set_title(feature)
        ax.set_xlabel('Значение признака')
        ax.set_ylabel('Вероятность класса 1' if classification else 'Аренд за сутки')
        ax.grid(alpha=.3)
        rows.extend({'feature': feature, 'value': v, 'average_prediction': m} for v, m in zip(values, means))
    fig.suptitle(name + ': PDP')
    fig.tight_layout()
    save_plot(folder, name + '_pdp')
    pd.DataFrame(rows).to_csv(Path(folder) / (name + '_pdp.csv'), index=False, encoding='utf-8-sig')


def feature_groups(preprocessor):
    # Сопоставление столбцов One-Hot с исходными признаками по порядку ColumnTransformer.
    groups = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == 'remainder':
            continue
        steps = getattr(transformer, 'named_steps', {})
        encoder = next((s for s in steps.values() if hasattr(s, 'categories_')), None)
        if encoder is None:
            groups.extend(columns)
        else:
            for col, categories in zip(columns, encoder.categories_):
                groups.extend([col] * len(categories))
    names = preprocessor.get_feature_names_out()
    assert len(groups) == len(names)
    return np.array(groups)


def impurity_tables(pipeline):
    prep = pipeline.named_steps['preprocessor']
    model = pipeline.named_steps['model']
    values = model.feature_importances_
    encoded = pd.DataFrame({'importance': values}, index=prep.get_feature_names_out()).sort_values('importance', ascending=False)
    grouped = pd.Series(values, index=feature_groups(prep)).groupby(level=0).sum()
    return encoded, grouped.sort_values(ascending=False).to_frame('importance')


def to_encoded(prep, X):
    return pd.DataFrame(prep.transform(X), index=X.index, columns=prep.get_feature_names_out())


def classical_shap(pipeline, background, sample, classification, linear=False):
    prep = pipeline.named_steps['preprocessor']
    model = pipeline.named_steps['model']
    bg = to_encoded(prep, background)
    test = to_encoded(prep, sample)
    if linear:
        explainer = shap.LinearExplainer(model, bg)
        output = 'log-odds класса 1'
        actual = model.decision_function(test.to_numpy())
    else:
        explainer = shap.TreeExplainer(model, data=bg, feature_perturbation='interventional',
                                       model_output='probability' if classification else 'raw')
        output = 'вероятность класса 1' if classification else 'аренд за сутки'
        actual = model.predict_proba(test.to_numpy())[:, 1] if classification else model.predict(test.to_numpy())
    explanation = explainer(test)
    if explanation.values.ndim == 3:
        explanation = explanation[:, :, 1]
    return explanation, output, actual


def permutation_shap(predict_encoded, prep, background, sample, output):
    bg = to_encoded(prep, background)
    test = to_encoded(prep, sample)
    def predict(values):
        return np.asarray(predict_encoded(np.asarray(values))).reshape(-1)
    explainer = shap.Explainer(predict, bg, algorithm='permutation', seed=SEED)
    explanation = explainer(test, max_evals=5 * (2 * test.shape[1] + 1), silent=True)
    return explanation, output, predict(test.to_numpy())


def keras_shap(model, prep, background, sample):
    bg = to_encoded(prep, background).astype('float32')
    test = to_encoded(prep, sample).astype('float32')
    def predict(values):
        return model(np.asarray(values, dtype='float32'), training=False).numpy().ravel()
    try:
        explainer = shap.GradientExplainer(model, bg.to_numpy())
        values = np.asarray(explainer.shap_values(test.to_numpy(), nsamples=500, rseed=SEED))
        if values.ndim == 3:
            values = values[:, :, 0]
        if values.shape != test.shape:
            raise ValueError('Некорректная форма SHAP: ' + str(values.shape))
        base = np.full(len(test), predict(bg.to_numpy()).mean())
        explanation = shap.Explanation(values=values, base_values=base,
                                       data=test.to_numpy(), feature_names=list(test.columns))
        actual = predict(test.to_numpy())
        if not np.all(np.isfinite(values)):
            raise ValueError('SHAP содержит NaN или Inf')
        print('GradientExplainer: приближённое объяснение (expected gradients).')
        return explanation, 'вероятность класса 1', actual
    except (ValueError, TypeError, RuntimeError, AttributeError, LookupError, AssertionError, NotImplementedError) as error:
        print('GradientExplainer не сработал:', error)
        print('Переходим к модельно-независимому PermutationExplainer.')
        return permutation_shap(predict, prep, background, sample, 'вероятность класса 1')


def shap_sample(X, local_indices, size):
    local = X.loc[list(local_indices)]
    rest = X.drop(index=local_indices)
    return pd.concat([local, rest.sample(n=min(max(size - len(local), 0), len(rest)), random_state=SEED)])


def choose_local_objects(X, y, prediction, classification, threshold=.5):
    y = np.asarray(y)
    prediction = np.asarray(prediction)
    error = np.abs(y - prediction)
    if classification:
        correct = (prediction >= threshold).astype(int) == y
        good = np.flatnonzero(correct)
        bad = np.flatnonzero(~correct)
        typical = good[np.argmin(np.abs(prediction[good] - np.median(prediction[good])))] if len(good) else np.argmin(error)
        unusual = bad[np.argmax(error[bad])] if len(bad) else np.argmax(error)
    else:
        typical = np.argmin(np.abs(error - np.median(error)))
        unusual = np.argmax(error)
    if typical == unusual:
        unusual = np.argsort(error)[-2]
    return [X.index[typical], X.index[unusual]]


def plot_shap(explanation, output, actual, prep, sample, y, prediction, local_indices, name, folder):
    values = np.asarray(explanation.values)
    base = np.asarray(explanation.base_values).reshape(-1)
    reconstructed = base + values.sum(axis=1)
    residual = np.asarray(actual) - reconstructed
    print(name, '| шкала SHAP:', output, '| max |невязка|:', np.max(np.abs(residual)))
    # Для expected gradients невязка допустима: метод приближённый.
    checks = pd.DataFrame({'actual_output': actual, 'base_value': base, 'sum_shap': values.sum(axis=1),
                           'reconstructed_output': reconstructed, 'residual': residual}, index=sample.index)
    checks.to_csv(Path(folder) / (name + '_shap_additivity.csv'), encoding='utf-8-sig')
    shap.summary_plot(values, explanation.data, feature_names=list(explanation.feature_names), show=False, max_display=15)
    plt.title(name + ' — ' + output)
    save_plot(folder, name + '_shap_summary')
    encoded = pd.DataFrame({'importance': np.abs(values).mean(axis=0)}, index=explanation.feature_names).sort_values('importance', ascending=False)
    encoded.to_csv(Path(folder) / (name + '_shap_encoded.csv'), encoding='utf-8-sig')
    groups = feature_groups(prep)
    # Сначала складываем знаковые вклады всех OHE-столбцов одного признака в каждом объекте.
    # Затем берём среднее абсолютное значение — для сопоставления с PFI.
    grouped = {col: np.abs(values[:, groups == col].sum(axis=1)).mean() for col in pd.unique(groups)}
    ranking = pd.Series(grouped, name='importance').sort_values(ascending=False).to_frame()
    ranking.to_csv(Path(folder) / (name + '_shap_grouped.csv'), encoding='utf-8-sig')
    local_rows = []
    for label, index in zip(['typical', 'unusual'], local_indices):
        pos = sample.index.get_loc(index)
        item = explanation[pos]
        local_rows.append({'type': label, 'index': index, 'true': y.loc[index],
                           'prediction': prediction.loc[index], 'explained_output': actual[pos],
                           'scale': output, 'base': base[pos], 'sum_shap': values[pos].sum(), 'residual': residual[pos]})
        print(label, 'индекс:', index, 'факт:', y.loc[index], 'прогноз:', prediction.loc[index], 'выход SHAP:', actual[pos])
        display_table(sample.loc[[index]])
        contributions = pd.DataFrame({'shap': values[pos], 'value': np.asarray(item.data)}, index=explanation.feature_names)
        contributions = contributions.loc[contributions['shap'].abs().sort_values(ascending=False).index]
        contributions.to_csv(Path(folder) / (name + '_' + label + '_contributions.csv'), encoding='utf-8-sig')
        shap.plots.waterfall(item, max_display=12, show=False)
        save_plot(folder, name + '_' + label + '_waterfall')
        shap.force_plot(float(base[pos]), values[pos], np.asarray(item.data), feature_names=list(explanation.feature_names),
                        matplotlib=True, show=False, contribution_threshold=.08)
        save_plot(folder, name + '_' + label + '_force')
    save_table(pd.DataFrame(local_rows), folder, name + '_local_objects')
    return ranking


def compare_rankings(permutation, impurity, shap_rank, folder):
    rows = []
    for name, table in permutation.items():
        for method, rankings in [('Permutation', permutation), ('Impurity', impurity), ('SHAP', shap_rank)]:
            if name in rankings:
                rows.append({'model': name, 'method': method,
                             **{f'top_{i+1}': f for i, f in enumerate(rankings[name].head(5).index)}})
    result = pd.DataFrame(rows)
    save_table(result, folder, 'top5_comparison')
    top = pd.Series([feature for table in shap_rank.values() for feature in table.head(5).index], dtype='object').value_counts()
    save_table(top.to_frame('models_in_top5'), folder, 'stable_shap_features')
    # Попарное совпадение топ-5 между методами внутри каждой модели.
    overlaps = []
    for name in permutation:
        a, b = set(permutation[name].head(5).index), set(shap_rank[name].head(5).index)
        row = {'model': name, 'PFI_SHAP_overlap': len(a & b), 'common': ', '.join(sorted(a & b)),
               'only_PFI': ', '.join(sorted(a - b)), 'only_SHAP': ', '.join(sorted(b - a))}
        if name in impurity:
            c = set(impurity[name].head(5).index)
            row['impurity_SHAP_overlap'] = len(c & b)
        overlaps.append(row)
    save_table(pd.DataFrame(overlaps), folder, 'method_overlap')


def compare_pdp(model_names, features, folder, classification):
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4), squeeze=False)
    rows = []
    for ax, feature in zip(axes.ravel(), features):
        for name in model_names:
            table = pd.read_csv(Path(folder) / (name + '_pdp.csv'))
            part = table.loc[table['feature'] == feature]
            numeric = pd.to_numeric(part['value'], errors='coerce')
            is_numeric = numeric.notna().all()
            x = numeric if is_numeric else part['value'].astype(str)
            pred = part['average_prediction']
            ax.plot(x, pred, marker='o', markersize=3, label=name)
            low, high = pred.idxmin(), pred.idxmax()
            diff = np.diff(pred.to_numpy())
            if not is_numeric:
                trend = 'категориальный признак'
            elif np.all(diff >= -1e-8):
                trend = 'неубывающая'
            elif np.all(diff <= 1e-8):
                trend = 'невозрастающая'
            else:
                trend = 'немонотонная'
            rows.append({'model': name, 'feature': feature, 'shape': trend,
                         'value_at_min': part.loc[low, 'value'], 'min_prediction': pred.loc[low],
                         'value_at_max': part.loc[high, 'value'], 'max_prediction': pred.loc[high],
                         'range': pred.max() - pred.min()})
        ax.set_title(feature); ax.set_xlabel('Значение признака')
        ax.set_ylabel('Вероятность класса 1' if classification else 'Аренд за сутки')
        ax.tick_params(axis='x', labelrotation=30)
        ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.suptitle('Сравнение PDP разных моделей'); fig.tight_layout()
    save_plot(folder, 'pdp_comparison')
    save_table(pd.DataFrame(rows), folder, 'pdp_comparison')
