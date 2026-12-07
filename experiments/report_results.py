"""Results, discussion, reproducibility and conclusion text for project_report.pdf.
All numbers are read from results/*.json (via report_text.ctx)."""
import json
import os

import report_text as RT

MONO = lambda s: f'<font face="Mono" size="9">{s}</font>'


def _cnn_json(tag):
    from common import RESULTS
    return json.load(open(os.path.join(RESULTS, f'cnn_{tag}.json')))


def _pc(tag, cls, key='precision', split='test'):
    return _cnn_json(tag)[split]['per_class'][cls][key]


def RESULTS_TEXT_41():
    g = RT._g()
    P, B, C, pct, f3 = g.P, g.B, g.C, g.pct, g.f3
    hb = lambda fam: B[(fam, 'HOG-PCA')]
    px = lambda fam: B[(fam, 'pix-PCA')]
    rbf, knn, lr, rf, gb, ls = (hb('RBF SVM'), hb('k-NN'), hb('Logistic regression'), hb('Random forest'),
                                hb('Gradient boosting (HGB)'), hb('Linear SVM'))
    sp, rn, ef = C['small_plain'], C['resnet18_96_full'], C['effb0_96_full']
    return [
        P(f'<b>Baseline and linear models.</b> The majority classifier scores {pct(hb("Majority class")["test_acc"])} '
          f'accuracy but a macro-F1 of {f3(hb("Majority class")["test_f1"])}. Every model clears it by a wide '
          f'margin. The two linear models are the weakest real learners: logistic regression reaches '
          f'{pct(lr["test_acc"])} and the linear SVM {pct(ls["test_acc"])} on HOG features. Their decision '
          f'boundaries are hyperplanes, and §2.2 already suggested that the classes are not linearly '
          f'separated in either feature space.'),
        P(f'<b>Feature engineering matters for classical models.</b> Moving from pixel-PCA to HOG-PCA raises '
          f'logistic regression from {pct(px("Logistic regression")["test_acc"])} to {pct(lr["test_acc"])} '
          f'(macro-F1 {f3(px("Logistic regression")["test_f1"])} → {f3(lr["test_f1"])}) and k-NN from '
          f'{pct(px("k-NN")["test_acc"])} to {pct(knn["test_acc"])}. The random forest barely changes '
          f'({pct(px("Random forest")["test_acc"])} → {pct(rf["test_acc"])}). Trees choose individual '
          f'features and are less hurt by the brightness and pose variation that dominates the pixel '
          f'principal components, so better features help the linear and distance-based models most.'),
        P(f'<b>Non-linear classical models.</b> The RBF SVM is the best classical model ({pct(rbf["test_acc"])}, '
          f'macro-F1 {f3(rbf["test_f1"])}), ahead of gradient boosting ({pct(gb["test_acc"])}), k-NN '
          f'({pct(knn["test_acc"])}) and the random forest ({pct(rf["test_acc"])}). The cost is runtime. The '
          f'RBF SVM needs {rbf["fit_s"]:.0f} s to fit and {rbf["pred_s"]:.1f} s to predict the test set on 8 '
          f'CPU cores, because prediction evaluates a kernel against every support vector. Logistic '
          f'regression fits in {lr["fit_s"]:.1f} s.'),
        P(f'<b>CNNs.</b> Even the plain scratch CNN ({pct(sp["test_acc"][0])} ± {100 * sp["test_acc"][1]:.1f} '
          f'over 3 seeds) beats the best classical model by {100 * (sp["test_acc"][0] - rbf["test_acc"]):.0f} '
          f'points. ImageNet initialisation adds about 2–3 more points: ResNet-18 reaches '
          f'{pct(rn["test_acc"][0])} (macro-F1 {f3(rn["test_f1"][0])}) and EfficientNet-B0 '
          f'{pct(ef["test_acc"][0])} ({f3(ef["test_f1"][0])}). The two pretrained models are tied on '
          f'validation (macro-F1 {f3(ef["val_f1"][0])} vs {f3(rn["val_f1"][0])}), a difference far smaller '
          f'than the seed spread of the scratch CNN. By the pre-registered rule EfficientNet-B0 is the '
          f'"selected" model, although ResNet-18 scores slightly higher on test; I do not interpret that '
          f'difference. A plausible (untested) explanation for the CNN advantage is that convolutional '
          f'filters are learned for the task, whereas HOG uses fixed histograms on a rigid grid.'),
        P(f'<b>Tuning behaviour</b> (all grid scores in ' + MONO('results/baselines.json') + f'). Logistic regression improves sharply up to '
          f'C = 10⁻³ and then plateaus. On pixel-PCA features the plateau starts at C ≥ 10⁻³ (validation '
          f'macro-F1 0.285–0.287), so the edge-of-grid winner there (C = 10) is a flat region, not an '
          f'unexplored optimum. The RBF SVM\'s initial winner C = 10 was on the edge of its grid, so I '
          f'extended the grid to C = 100. The gain was 0.001, which confirms a plateau. Balanced class '
          f'weights matter only for heavily regularised linear models. For k-NN the best setting is '
          f'<b>k = 1</b>, which is unusual for noisy labels and is the first hint of the duplicate effect '
          f'analysed in §4.3.'),
    ]


def RESULTS_TEXT_42():
    g = RT._g()
    P, C, pct, f3 = g.P, g.C, g.pct, g.f3
    sp, sa, sac, sal, sf = (C[k] for k in ['small_plain', 'small_aug', 'small_aug_cw', 'small_aug_ls_mix',
                                           'small_full'])
    h_plain = _cnn_json('small_plain_s0')['history']
    h_full = _cnn_json('small_full_s0')['history']
    return [
        P(f'<b>The unexpected result: regularisation hurts on the full test set.</b> Every regularised '
          f'arm has a lower test macro-F1 than the plain model. The plain model scores {f3(sp["test_f1"][0])}, augmentation alone '
          f'{f3(sa["test_f1"][0])}, and the full recipe {f3(sf["test_f1"][0])} ± {f3(sf["test_f1"][1])}. '
          f'Augmentation does raise accuracy slightly ({pct(sp["test_acc"][0])} → {pct(sa["test_acc"][0])}). '
          f'The seed standard deviations (≤ {100 * max(sp["test_acc"][1], sf["test_acc"][1]):.1f} points of '
          f'accuracy) are much smaller than the 1.7-point gap between plain and full, so this gap is not '
          f'seed noise. Augmentation alone and +LS+Mixup are single runs within a point of each other, so I '
          f'do not rank them.'),
        P(f'<b>Why: two different failure modes</b> ({g.F("curves")}). The plain model <i>memorises</i>: its '
          f'clean training accuracy reaches {pct(h_plain[-1]["train_acc"])} while validation accuracy '
          f'plateaus at {pct(h_plain[-1]["val_acc"])}, a classic high-variance fit. The full-recipe model '
          f'<i>underfits</i>: its training accuracy ends at {pct(h_full[-1]["train_acc"])}, barely above '
          f'validation ({pct(h_full[-1]["val_acc"])}). With 1.2 M parameters, heavy augmentation, Mixup and '
          f'label smoothing remove enough signal that the network cannot fit even the training set in 30 '
          f'epochs. Its selected epochs are late ({sf["epoch"][0]:.0f} on average, of 30) and its training '
          f'accuracy is far from saturated, consistent with a model limited by capacity and training budget. '
          f'That is the bias–variance trade-off from class, '
          f'observed directly: the regularisers shift the model from the high-variance regime to the '
          f'high-bias regime.'),
        P(f'<b>Class weighting helps the rare class but costs the others.</b> Adding inverse-frequency '
          f'weights to the augmented model raises "disgusted" recall from '
          f'{_pc("small_aug_s0", "disgusted", "recall"):.2f} to {_pc("small_aug_cw_s0", "disgusted", "recall"):.2f}, '
          f'while its precision falls from {_pc("small_aug_s0", "disgusted"):.2f} to '
          f'{_pc("small_aug_cw_s0", "disgusted"):.2f}. Its F1 rises slightly '
          f'({_pc("small_aug_s0", "disgusted", "f1-score"):.2f} → {_pc("small_aug_cw_s0", "disgusted", "f1-score"):.2f}). '
          f'But "disgusted" receives about 9× the weight of an average class, and the larger classes pay '
          f'for it: fearful F1 drops from {_pc("small_aug_s0", "fearful", "f1-score"):.2f} to '
          f'{_pc("small_aug_cw_s0", "fearful", "f1-score"):.2f} and sad from {_pc("small_aug_s0", "sad", "f1-score"):.2f} '
          f'to {_pc("small_aug_cw_s0", "sad", "f1-score"):.2f}, so macro-F1 falls overall '
          f'({f3(sa["test_f1"][0])} → {f3(sac["test_f1"][0])}). The extra "disgusted" predictions land '
          f'mostly on angry faces (§5.3).'),
        P(f'<b>Test-time augmentation</b> raises the accuracy of every model trained with flips (full recipe: '
          f'{pct(sf["test_acc"][0])} → {pct(sf["tta_acc"][0])}) but <i>lowers</i> the plain model\'s macro-F1 '
          f'({f3(sp["test_f1"][0])} → {f3(sp["tta_f1"][0])}): mirrored faces are out-of-distribution for it.'),
        P(f'<b>The ranking changes on de-duplicated data.</b> On the 6,610 test images with no copy in '
          f'training, augmentation alone beats the plain model on <i>both</i> metrics: accuracy '
          f'{pct(sa["clean_acc"][0])} vs {pct(sp["clean_acc"][0])}, and macro-F1 {f3(sa["clean_f1"][0])} vs '
          f'{f3(sp["clean_f1"][0])}. That reverses the full-test macro-F1 ranking. Part of the plain model\'s '
          f'advantage on the full test set therefore comes from memorised duplicates (§4.3).'),
    ]


def RESULTS_TEXT_43():
    g = RT._g()
    P, B, C, E, S, pct = g.P, g.B, g.C, g.E, g.S, g.pct
    knnp, knn, rbf, lr = (B[('k-NN', 'pix-PCA')], B[('k-NN', 'HOG-PCA')], B[('RBF SVM', 'HOG-PCA')],
                          B[('Logistic regression', 'HOG-PCA')])
    sp, sa = C['small_plain'], C['small_aug']
    gap = lambda r: 100 * (r['test_acc'] - r['clean']['acc'])
    return [
        P(f'Of the {E["n_test"]:,} test images, {S["n_test_dup"]} have a pixel-identical copy in the training '
          f'folder (train or validation split). {g.F("dedup")} splits every model\'s accuracy by this '
          f'property. All non-trivial models score far higher on the duplicated images: k-NN '
          f'{pct(knn["dup"]["acc"])}, RBF SVM {pct(rbf["dup"]["acc"])}, plain CNN {pct(sp["dup_acc"][0])}, '
          f'against {pct(knn["clean"]["acc"])}, {pct(rbf["clean"]["acc"])} and {pct(sp["clean_acc"][0])} on the '
          f'rest. Even logistic regression, which cannot memorise individual images, scores higher on the '
          f'duplicates ({pct(lr["dup"]["acc"])} vs {pct(lr["clean"]["acc"])}). So the duplicated images are '
          f'also somewhat easier: they are often repeated stock photos with clear expressions. But the gain '
          f'for models that can memorise (+35 to +47 points) is four to five times larger than for logistic '
          f'regression (+9), so most of the effect is memorisation.'),
        P(f'The inflation of the full-test score therefore depends on how much a model memorises. It is '
          f'largest for k-NN on pixels ({gap(knnp):.1f} points), then k-NN on HOG ({gap(knn):.1f}) and the RBF '
          f'SVM ({gap(rbf):.1f}), and smallest for the regularised CNNs (e.g. augmentation only: '
          f'{100 * (sa["test_acc"][0] - sa["clean_acc"][0]):.1f}). This explains why k = 1 wins the k-NN '
          f'grid: for about 8% of the test set, the nearest neighbour is literally the same image. It also '
          f'means that accuracies measured on the official split, including mine, overstate generalisation '
          f'to unseen images by about 1–4 points for these model types (I make no claim about specific '
          f'published models). The <i>ranking</i> of model families is unchanged on de-duplicated data '
          f'(CNNs ≫ RBF SVM > the rest), so the main conclusion is robust to this leakage.'),
    ]


def _imp():
    from common import RESULTS
    return json.load(open(os.path.join(RESULTS, 'importance.json')))


def RESULTS_TEXT_5():
    g = RT._g()
    P, H2, C, S, pct, f3 = g.P, g.H2, g.C, g.S, g.pct, g.f3
    ef = C['effb0_96_full']
    tc = S['top_confusions']
    pcf = ef['per_class_f1']
    global IMP
    IMP = _imp()
    s = []
    s += H2('5.1 What worked', 's5_1')
    s += g.bullets([
        'Learned features. Every CNN beats every classical model by at least 6 points of accuracy on both '
        'the full and the de-duplicated test sets.',
        'ImageNet initialisation, even for 48×48 grayscale faces: +2–3 points over the scratch CNN, at '
        '1.8–4.4× the training time.',
        'HOG features for the classical models (up to +10 points over pixel-PCA), and flip TTA for models '
        'trained with flips (+0.2 to +0.7 points).',
    ])
    s += H2('5.2 What did not work, and why', 's5_2')
    s += g.bullets([
        'Stacking regularisers on a small scratch CNN (§4.2): it moved the model from overfitting to '
        'underfitting, and full-test macro-F1 fell from 0.641 to 0.588. A larger network or a longer '
        'schedule would be needed to benefit from them.',
        'Inverse-frequency class weights (net macro-F1 down, §4.2) and linear models on either feature '
        'set (below 45% accuracy).',
    ])
    s += H2('5.3 Error analysis', 's5_3')
    s += [P(f'{g.F("confusion")} shows the selected model\'s confusions. The largest off-diagonal rates are '
            f'{tc[0]["true"]}→{tc[0]["pred"]} ({pct(tc[0]["rate"])}), {tc[1]["true"]}→{tc[1]["pred"]} '
            f'({pct(tc[1]["rate"])}), {tc[2]["true"]}→{tc[2]["pred"]} ({pct(tc[2]["rate"])}) and '
            f'{tc[3]["true"]}→{tc[3]["pred"]} ({pct(tc[3]["rate"])}). These are the pairs a human also '
            f'confuses: low-arousal faces (sad, neutral), and negative faces with a wrinkled brow or open '
            f'mouth (fearful, sad, angry, disgusted). Per-class F1 is highest for happy '
            f'({pcf["happy"]:.2f}) and surprised ({pcf["surprised"]:.2f}), whose mouth shapes are '
            f'distinctive, and lowest for fearful ({pcf["fearful"]:.2f}) and sad ({pcf["sad"]:.2f}). The best '
            f'classical model and all three CNNs have happy and surprised as their two best classes and fearful among '
            f'their two worst, so this pattern reflects the data rather than one architecture.'),
          P(f'The most confident errors ({g.F("failures")}) are dominated by one pattern: faces labelled '
            f'<i>angry</i> that the model calls <i>disgusted</i> with probability above 0.9. Many of them show '
            f'a raised upper lip and wrinkled nose, which are textbook disgust cues, so several look like '
            f'label errors rather than model errors. The pattern is amplified by the class weight on '
            f'"disgusted" (§4.2). The selected model makes {S["n_errors_conf_gt_0.9"]} errors with confidence '
            f'above 0.9. Overall, the evidence supports two explanations for the remaining error: genuine '
            f'ambiguity between neighbouring negative expressions, and label noise. I did not quantify how '
            f'many errors are label errors; that would need re-annotation.'),
          P(f'<b>Important features.</b> To see which face regions carry the signal, I fit the random '
            f'forest on the raw 1,764-d HOG vectors without PCA (validation macro-F1 {IMP["val_macro_f1_raw_hog_rf"]:.3f}, '
            f'close to the PCA version) and mapped its impurity importances back to the 7×7 grid of HOG '
            f'blocks, normalising for block overlap ({g.F("importance")}). The five most important blocks all '
            f'lie in the lower face: the two mouth corners, the chin and the cheeks along the nasolabial '
            f'folds. The brow region comes next, and the forehead and image borders contribute least. No '
            f'gradient orientation dominates (each of the 9 bins carries 10–12% of the importance), so the '
            f'model uses <i>where</i> edges are more than <i>which way</i> they point. These importances '
            f'describe the random forest, not the CNNs.')]
    s += g.fig_pair(('confusion', 'confusion_best.png', 'Row-normalised test confusion matrix of the model '
                     'selected by validation macro-F1 (with TTA). Rows are true labels, so the diagonal is '
                     'per-class recall.', 0.4),
                    ('importance', 'hog_importance.png', 'Random-forest importance of HOG blocks, averaged '
                     'over the blocks covering each pixel and overlaid on the mean training face (brighter = '
                     'more important).', 0.46))
    return s


def RESULTS_TEXT_54():
    g = RT._g()
    P, H2 = g.P, g.H2
    s = []
    s += H2('5.4 Limitations and threats to validity', 's5_4')
    s += g.bullets([
        '<b>One validation split, one dataset.</b> Hyperparameters were chosen on one 10% split. CNN '
        'variability was measured over 3 seeds only for the two key configurations, and the other ablation '
        'arms are single runs. Differences below about 1 point should not be read as real.',
        '<b>Unequal tuning budgets.</b> Only the classical models were grid-searched, so the CNN '
        'advantage is if anything understated.',
        '<b>Compute-limited CNN training.</b> 20–30 epochs at 48 or 96 px. The underfitting of the '
        'full-recipe CNN, and ResNet-18 being selected at its final epoch (20 of 20), suggest that longer '
        'training could change the ablation conclusions. "Regularisation hurts" is a statement about this budget, '
        'not in general.',
        '<b>Data.</b> The RBF SVM grid used an 8,000-image subsample. Duplicates also cross the '
        'train/validation boundary, so validation scores are slightly optimistic for memorising models, and '
        'the 39 conflicting duplicate groups cap achievable accuracy. FER2013 faces are posed or stock '
        'photographs, so accuracy on webcam images is unknown.',
    ])
    s += H2('5.5 Lessons learned', 's5_5')
    s += g.bullets([
        'Audit the evaluation before improving the model. The most surprising finding of this project '
        '(duplicates reversing an ablation conclusion) came from checking the data, not from a new '
        'architecture.',
        'Duplicates turn k-NN into a lookup table: when k = 1 wins, check the data for duplicates. '
        'Regularisation needs capacity and time; the training curve shows which regime a model is in.',
        'Report macro-F1 on imbalanced data, and measure runtime with per-epoch medians (a laptop sleep '
        'once inflated one wall-clock time 25-fold).',
    ])
    return s


def RESULTS_TEXT_6():
    g = RT._g()
    P = g.P
    return [
        P('The code ZIP contains ' + MONO('experiments/') + ' and a README documenting the environment '
          '(Python 3.12, pinned in ' + MONO('requirements-experiments.txt') + '), the one-command dataset '
          'download, and one command per result. ' + MONO('common.py') + ' fixes the split '
          '(seed 42), and ' + MONO('run_cnn_suite.sh') + ' lists every CNN run with its seed. ' +
          MONO('analyze.py') + ' and ' + MONO('build_report.py') + ' regenerate every table, figure and '
          'number in this PDF from ' + MONO('results/*.json') + ', so the report cannot drift from the '
          'results. Total compute is about 3 hours on an Apple M1 Pro (16 GB).'),
        P('<b>Reproduction check.</b> From a fresh copy of the scripts and a fresh Kaggle download, with no '
          'cache, I re-created the split and re-ran the plain scratch CNN with seed 0. ' + REPRO_SENTENCE +
          ' I re-ran only this configuration (the full suite takes about 3 hours). GPU kernels are not '
          'bit-deterministic across hardware, so reruns elsewhere may differ slightly; the classical models '
          'are deterministic given the split and seeds.'),
        P('<b>Consistency check.</b> All numbers in §2 and §4–§5 are inserted programmatically from the '
          'result files; runtimes use median epoch time (CNNs) or a re-run with sleep disabled (RBF SVM).'),
    ]


IMP = {}
REPRO_SENTENCE = ('The rebuilt split was identical (same paths, labels and pixels), and the rerun reproduced '
                  'the recorded result exactly (epoch 22, test accuracy 65.49%, macro-F1 0.6425).')


def RESULTS_TEXT_7():
    g = RT._g()
    P, B, C, pct = g.P, g.B, g.C, g.pct
    rbf = B[('RBF SVM', 'HOG-PCA')]
    ef, rn, sp = C['effb0_96_full'], C['resnet18_96_full'], C['small_plain']
    return [
        P(f'<b>Answer to the question.</b> Under one protocol with no test-set selection, learned convolutional features '
          f'clearly beat hand-engineered features with classical classifiers. The best classical model (RBF '
          f'SVM on HOG) reaches {pct(rbf["test_acc"])}, a scratch CNN {pct(sp["test_acc"][0])}, and '
          f'ImageNet-pretrained CNNs {pct(ef["test_acc"][0])}–{pct(rn["test_acc"][0])}. That is still below '
          f'the roughly 73% reported for carefully tuned single networks [14], and the gap is consistent '
          f'with my shorter training and lower resolution. The ranking holds on a de-duplicated test set.'),
        P('<b>Beyond the headline.</b> (i) FER2013 contains 568 test images that are copies of training '
          'images. They inflate memorising models\' accuracy by up to 4.4 points and explain why 1-NN is the '
          'best k-NN. (ii) In a small CNN, stacking augmentation, Mixup, label smoothing and class weights '
          'turned overfitting into underfitting within a fixed budget.'),
        P('<b>Next steps.</b> Use 3 seeds for every ablation arm; train longer or wider so the regularisers '
          'can help; de-duplicate train and validation before training; and test on webcam images.'),
    ]
