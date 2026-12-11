"""Plot logged average precision and rebuild PR curves from saved settings."""
import inspect
import json

import common as base
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


LABELS = ['Dummy', 'Unoptimized logistic regression', 'Optimized logistic regression',
          'Unoptimized XGBoost', 'Optimized XGBoost']
COLORS = ['#777777', '#2878B5', '#AAAAAA', '#E58B24', '#28976A']


def main():
    raw, meta = base.load_sample()
    data = base.clean(raw, meta["distance_search_miles"] * 1609.344)
    train, test = base.split_months(data)
    base.OUT.mkdir(exist_ok=True)
    y = test[base.TARGET].to_numpy()
    dummy = DummyClassifier(strategy='prior').fit(train[base.CLIMATE], train[base.TARGET])
    dummy_scores = dummy.predict_proba(test[base.CLIMATE])[:, 1]
    dummy_path = sorted((base.ROOT / 'logs').glob('*_baseline_dummy_class_prior.json'))[-1]
    dummy_ap = json.loads(dummy_path.read_text())['metrics']['pr_auc']
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout='constrained')
    bars, bax = plt.subplots(1, 3, figsize=(18, 6), layout='constrained')
    records, curve_frames = [], []
    for ax, bar, (feature, (numeric, categorical)) in zip(axes, bax, base.FEATURES.items()):
        suffix = feature.replace(' + ', '_').replace(' ', '_')
        entries = [(0, dummy_scores, dummy_ap, dummy_path.name)]
        for index, prefix in [(1, 'baseline_logreg'), (3, 'baseline_xgboost'),
                              (4, 'optimized_xgboost_tuned_settings' if feature == 'landscape only' else 'optimized_xgboost_tuned')]:
            path = sorted((base.ROOT / 'logs').glob(f'*_{prefix}_{suffix}.json'))[-1]
            log = json.loads(path.read_text())
            params = log['hyperparameters']
            if index == 1:
                accepted = inspect.signature(LogisticRegression).parameters
                estimator = LogisticRegression(**{k: v for k, v in params.items() if k in accepted})
            else:
                estimator = XGBClassifier(**{k: v for k, v in params.items() if v is not None})
            model = Pipeline([('prep', base.make_preprocessor(numeric, categorical)), ('model', estimator)])
            print(f'Fitting {LABELS[index]}: {feature}', flush=True)
            model.fit(train[numeric + categorical], train[base.TARGET])
            entries.append((index, model.predict_proba(test[numeric + categorical])[:, 1], log['metrics']['pr_auc'], path.name))
        for index, scores, logged_ap, source in entries:
            precision, recall, _ = precision_recall_curve(y, scores)
            rebuilt_ap = average_precision_score(y, scores)
            ax.step(recall, precision, where='post', color=COLORS[index], lw=1.7,
                    label=f'{LABELS[index]} (AP {rebuilt_ap:.4f})')
            curve_frames.append(pd.DataFrame({'feature_set': feature, 'model': LABELS[index],
                                              'recall': recall, 'precision': precision}))
            bar.barh(index, logged_ap, color=COLORS[index])
            bar.text(logged_ap + .0004, index, f'{logged_ap:.5f}', va='center', fontsize=9)
            records.append({'feature_set': feature, 'model': LABELS[index], 'logged_auprc_ap': logged_ap,
                            'rebuilt_auprc_ap': rebuilt_ap, 'difference': rebuilt_ap - logged_ap, 'source_log': source})
        records.append({'feature_set': feature, 'model': LABELS[2], 'source_log': 'Not available'})
        ax.set(title=feature.title(), xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc='upper right')
        ax.text(.03, .48, 'Optimized logistic regression: not available', transform=ax.transAxes, fontsize=9)
        bar.text(.0005, 2, 'Not available', va='center', color='#666666')
        bar.set(title=feature.title(), xlabel='Logged AUPRC (average precision)',
                yticks=range(5), yticklabels=LABELS, xlim=(0, .036))
        bar.invert_yaxis()
        bar.grid(axis='x', alpha=.2)
        bar.set_axisbelow(True)
    fig.suptitle('Precision-recall curves rebuilt from logged model settings', fontsize=16)
    fig.supxlabel('10% stratified sample; test months August–December 2024. Curve legends show rebuilt AP.\nLandscape-only optimized XGBoost uses tuned settings from the combined feature model.', fontsize=10)
    bars.suptitle('Model AUPRC from the saved test logs', fontsize=16)
    bars.supxlabel('AUPRC is average precision in these logs. Missing results are not zero scores.\nLandscape-only optimized XGBoost uses tuned settings from the combined feature model.', fontsize=10)
    for figure, name in [(fig, 'wildfire_model_pr_curves'), (bars, 'wildfire_model_auprc')]:
        figure.savefig(base.OUT / f'{name}.png', dpi=200)
        figure.savefig(base.OUT / f'{name}.pdf')
        if figure is fig:
            for ax in axes:
                ax.set_ylim(0, .12)
                ax.texts[0].set_visible(False)
            figure.suptitle('Precision-recall curves: detail at precision 0–0.12', fontsize=16)
            figure.savefig(base.OUT / 'wildfire_model_pr_curves_detail.png', dpi=200)
        plt.close(figure)
    pd.DataFrame(records).to_csv(base.OUT / 'wildfire_model_auprc.csv', index=False)
    pd.concat(curve_frames, ignore_index=True).to_csv(base.OUT / 'wildfire_model_pr_curve_points.csv', index=False)
    print(pd.DataFrame(records).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
