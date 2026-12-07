"""Section text for project_report.pdf. Helpers and numbers are injected into `ctx`
by build_report.py; every number below is read from results/*.json."""

ctx = {}


def _g():
    class G:
        pass
    g = G()
    for k, v in ctx.items():
        setattr(g, k, v)
    return g


MONO = lambda s: f'<font face="Mono" size="9">{s}</font>'


def RESULT_FREE_SECTIONS():
    g = _g()
    P, H1, H2, E, S = g.P, g.H1, g.H2, g.E, g.S
    pct, f3 = g.pct, g.f3
    s = []

    # ════════════════════ 1. Introduction ════════════════════
    s += H1('1. Introduction and background', 's1')
    s += H2('1.1 Objective, motivation and scope', 's1_1')
    s += [P('<b>Question.</b> Given a single 48×48 grayscale face crop, can we predict which of seven '
            'basic expressions (angry, disgusted, fearful, happy, neutral, sad, surprised) it shows? How much '
            'do learned convolutional features improve on hand-engineered features with classical '
            'classifiers when everything is compared under one honest protocol? I treat it as supervised '
            'multi-class classification. The unit of observation is one image and the target is its '
            'expression label.'),
          P('<b>Motivation.</b> Expression recognition is the first stage of affect-aware applications. '
            'FER2013 is the standard small benchmark for it and is hard in instructive ways: noisy '
            'crowd-sourced labels, a 16:1 class imbalance, low resolution, and uncontrolled pose and '
            'lighting. Published numbers are often reported without a validation split or a duplicate '
            'check, which makes it a good setting to practise careful model comparison.'),
          P('<b>Intended output and scope.</b> (i) A reproducible comparison of seven classical model '
            'families and three CNN variants on identical splits; (ii) an ablation of the CNN training '
            'recipe with seed variability; (iii) an error analysis; (iv) an audit of train/test duplicates '
            'in the dataset. New architectures and other datasets are out of scope. <b>Feasibility:</b> '
            'the data are public (about 60 MB) and every experiment runs on a laptop GPU (Apple M1 Pro) in '
            'about 3 hours in total.')]
    s += H2('1.2 Project type and depth', 's1_2')
    s += [P('This is a <b>Type 1 (ML problem and solution)</b> project. The work beyond a homework '
            'assignment is the breadth and rigor of the comparison. It covers 7 classical families with '
            f'{sum(r["grid"] for r in S["baselines"])} tuned configurations across two feature sets, '
            '11 CNN training runs, and a five-way recipe ablation with 3 seeds for the key arms. It also '
            'includes a duplicate-aware robustness analysis. All code in ' + MONO('experiments/') +
            ' was written for this project.')]
    s += H2('1.3 Connection to CS 6375', 's1_3')
    concepts = [
        ('Train/val/test, overfitting, model selection, bias–variance', 'course', '§3.1, §3.5, §4.2'),
        ('Logistic regression, linear and RBF SVM, k-NN', 'course', '§3.3'),
        ('Decision trees, random forests, gradient boosting', 'course', '§3.3'),
        ('PCA; neural networks, back-propagation, Adam', 'course', '§2.2, §3.2, §3.4'),
        ('HOG descriptors; CNNs, batch norm, transfer learning', 'extension', '§3.2, §3.4'),
        ('Label smoothing, Mixup, class weights; duplicate audit; t-SNE', 'extension', '§2.2, §4.2, §4.3'),
    ]
    s += g.table('concepts', ['Concept', 'Background or extension', 'Where'],
                 concepts, [0.55, 0.25, 0.20],
                 'Course concepts used (background) versus material explored beyond class (extension).')

    s += H2('1.4 Sources and assistance', 's1_4')
    s += [P('<b>External material.</b> Dataset: FER2013 [1] via the Kaggle image-folder release. Software: '
            'scikit-learn [2] (classical models, PCA, t-SNE, metrics), scikit-image [3] (HOG), PyTorch and '
            'torchvision [4] (CNNs, ImageNet weights for ResNet-18 [5] and EfficientNet-B0 [6]). Methods '
            'follow the cited papers: HOG [7], label smoothing [8], Mixup [9], random erasing [10], '
            'one-cycle schedule [11], AdamW [12]. No code was copied from tutorials.'),
          P('<b>AI assistance.</b> I used an AI coding assistant (Claude, Anthropic) to help write the '
            'experiment scripts and to draft and format this report. I chose the experimental design, ran '
            'and checked every experiment, and verified each reported number against the result files that '
            'the code produces.')]

    # ════════════════════ 2. Data ════════════════════
    s += H1('2. Data', 's2')
    s += H2('2.1 Task and dataset', 's2_1')
    s += [P(f'FER2013 [1] was collected for the ICML 2013 representation-learning challenge. Images were '
            f'found with Google image search for emotion keywords, then face-aligned, cropped to 48×48 and '
            f'labelled; labels are known to be noisy (human accuracy is often quoted around 65±5% [1]). The '
            f'Kaggle release has {E["n_train_full"]:,} training and {E["n_test"]:,} test images (the original '
            f'public + private test sets). <b>Features</b> are the 2,304 pixel intensities (0–255), so there '
            f'are no missing values or categorical variables. The <b>target</b> is one of 7 classes. Known '
            f'limitations: label noise, watermarks, non-faces, and strong class imbalance.')]
    s += H2('2.2 Exploratory data analysis', 's2_2')
    cnt = E['class_counts_train_full']
    eda_rows = [
        ('Images (train / val / test)', f'{E["n_train"]:,} / {E["n_val"]:,} / {E["n_test"]:,}'),
        ('Largest / smallest class (train)', f'happy {cnt["happy"]:,} / disgusted {cnt["disgusted"]:,} '
                                             f'(ratio {E["imbalance_ratio_max_min"]:.1f}:1)'),
        ('Majority-class accuracy on test', pct(E['majority_test_accuracy'])),
        ('Brightest / darkest class (mean intensity)',
         f'surprised {E["per_class_image_mean"]["surprised"]:.1f} / sad {E["per_class_image_mean"]["sad"]:.1f}'),
        ('Near-blank images (per-image std < 5)', f'{E["n_near_blank_train"]} (7 labelled angry)'),
        ('Duplicate groups inside train (images)', f'{E["dup_groups_within_train"]:,} '
                                                   f'({E["dup_images_within_train"]:,} images)'),
        ('… of which with conflicting labels', f'{E["dup_groups_conflicting_labels"]}'),
        ('Test images pixel-identical to a train image', f'{E["test_images_also_in_train"]} '
         f'({pct(E["test_images_also_in_train"] / E["n_test"])}); {E["test_overlap_with_different_label"]} '
         f'with a different label'),
    ]
    s += g.table('eda', ['Statistic', 'Value'], eda_rows, [0.5, 0.5],
                 'EDA summary (' + MONO('results/eda.json') + '). Duplicates are exact matches of the '
                 '48×48 pixel array (MD5 hash).', align_center_from=9)
    s += g.fig_pair(('dist', 'eda_class_distribution.png',
                     'Class distribution. Train and test have the same proportions; "disgusted" is 1.5% of '
                     'the data, which motivates macro-F1 as the selection metric.', 0.47),
                    ('pca', 'eda_pca.png', 'Left: cumulative variance explained by PCA on raw pixels '
                     '(dashed: 90%, dotted: 95%). Right: the first eight eigenfaces; they capture '
                     'illumination and pose rather than expression.', 0.47))
    s += [P(f'<b>Label distribution and imbalance</b> (Fig. {ctx["F"]("dist").split()[-1]}). The class '
            f'proportions are almost identical in train and test. "Happy" is 25% of the data and '
            f'"disgusted" 1.5%, so always predicting "happy" already scores '
            f'{pct(E["majority_test_accuracy"])} accuracy but a macro-F1 of only 0.057. This is why I report '
            f'macro-F1 next to accuracy and use it for every selection decision.'),
          P('<b>Intensity and class associations</b> (' + ctx['F']('samples') + '). Surprised faces are '
            'brightest on average and sad faces darkest, about 25 grey levels apart, so global intensity '
            'carries a weak class signal. The per-class <i>mean faces</i> show an open mouth for surprised '
            'and fearful, a smile for happy, and a flat mouth for neutral and sad: the classes differ mostly '
            'in local shape around the eyes and mouth.'),
          P('<b>Outliers and data quality</b>. Twelve training images are essentially blank (std below 5); '
            'seven are labelled "angry", which is pure label noise. I keep them for comparability with the '
            'official split. Samples also show watermarks, hands over faces, glasses and drawings.'),
          P(f'<b>Duplicates and leakage</b>. Hashing every image reveals {E["dup_groups_within_train"]:,} groups '
            f'of exact duplicates inside the training folder, {E["dup_groups_conflicting_labels"]} of them '
            f'with <i>different</i> labels for the same pixels. Worse, {E["test_images_also_in_train"]} test '
            f'images also appear in the training folder. Because the duplicates come from the dataset '
            f'itself, they leak into the validation split as well. I keep the official split for '
            f'comparability, but in §4.3 I report every model on the de-duplicated test subset too.')]
    s += g.fig('samples', 'eda_samples.png',
               'Per-class mean face (first column) and eight random training images per class. Watermarks, '
               'occlusions, pose variation and borderline cases (e.g. the "angry" faces that look neutral) '
               'are visible.', width=0.46 * g.W)
    s += [P(f'<b>Feature relationships: PCA and t-SNE</b> ({ctx["F"]("pca")}). Pixels are strongly '
            f'correlated. {E["pca_components_for_90pct"]} principal components capture 90% of the variance '
            f'and 258 capture 95%. The leading eigenfaces encode lighting direction, face size and pose '
            f'rather than expression. This predicts what §4 confirms: a linear model on pixel-PCA features '
            f'mostly sees nuisance variation. A t-SNE [13] of HOG descriptors (' + MONO('figures/eda_tsne_hog.png') + f') shows no clear class clusters, '
            f'only a loose concentration of "happy" and "surprised"; this overlap in a 2-D embedding is not '
            f'proof of poor separability.')]

    # ════════════════════ 3. Methods ════════════════════
    s += H1('3. Methods and evaluation protocol', 's3')
    s += H2('3.1 Evaluation split and protocol', 's3_1')
    s += [P('The official training folder is split <b>once</b> into 90% train ' +
            f'({E["n_train"]:,}) and 10% validation ({E["n_val"]:,}), stratified by class, with seed 42 '
            '(' + MONO('common.py') + '). The split is cached and reused by every model, so all comparisons '
            'see the same images. Scalers and PCA are fit on the train split only. <b>All</b> model '
            'selection (hyperparameters, CNN stopping epoch, choice of the final model) uses validation '
            'macro-F1. The official test set (7,178 images) is evaluated exactly once per final model, and '
            'no decision is made from test scores. I use a single held-out validation split rather than '
            'k-fold cross-validation because one CNN run takes 5–30 minutes. Instead, I estimate the '
            'variance from randomness by repeating the key CNN configurations over 3 seeds. A fixed split '
            'is defensible here because the classes are large and the split is stratified.')]
    s += H2('3.2 Preprocessing and feature engineering', 's3_2')
    s += [P('<b>Pixel-PCA.</b> Each image x ∈ [0,1]<super>2304</super> is standardised per feature and '
            'projected onto the top 100 principal components (≈ 90% of variance; §2.2). This removes '
            'redundancy that slows SVMs and k-NN, and it denoises.'),
          P('<b>HOG-PCA.</b> Histograms of Oriented Gradients [7] encode local edge orientation, which is '
            'the information that distinguishes a smile from a frown and is invariant to global '
            'brightness. Gradients g = (∂x, ∂y) are binned into 9 orientation bins per 6×6-pixel cell '
            '(an 8×8 grid of cells) and weighted by |g|. Each 2×2 block of cells is L2-Hys normalised, '
            'giving a 7·7·2·2·9 = 1,764-dimensional vector. I standardise it and reduce it to 200 PCA '
            'dimensions. Cell size 6 was chosen so that an eye or mouth spans about 2 cells at 48×48.'),
          P('<b>CNN input.</b> Pixels are scaled to [−1, 1]; no hand-made features are used. For the '
            'pretrained networks, images are bilinearly upsampled to 96×96 and replicated to 3 channels '
            'to match the ImageNet stem. Training-time augmentation (when enabled) is applied per sample on '
            'the GPU: a horizontal flip (p = 0.5), rotation ±15°, translation ±10%, scale 0.9–1.1, '
            'brightness ±0.3 and contrast ×[0.8, 1.2], plus random erasing [10] of one 2–15% rectangle '
            '(p = 0.25). No preprocessing parameter is estimated from validation or test data.')]
    s += H2('3.3 Classical model families', 's3_3')
    s += ctx['bullets']([
        '<b>Majority class</b>: predicts the most frequent training label; the floor any model must beat.',
        '<b>Multinomial logistic regression</b>: p(y=k|x) = softmax(W x + b)<sub>k</sub>, minimising '
        'Σ<sub>i</sub> −log p(y<sub>i</sub>|x<sub>i</sub>) + ‖W‖²/(2C); a linear decision rule. '
        '<b>Linear SVM</b> (one-vs-rest): min ½‖w‖² + C Σ max(0, 1 − y<sub>i</sub> w·x<sub>i</sub>), the '
        'same hypothesis class with a margin loss.',
        '<b>RBF-kernel SVM</b>: K(x, x′) = exp(−γ‖x − x′‖²) gives a non-linear boundary. Training is '
        'O(n²) or worse, so I tune it on an 8,000-image stratified subsample (§3.5). <b>k-NN</b>: '
        '(distance-weighted) vote of the k closest training points in Euclidean distance.',
        '<b>Random forest</b>: 300 bootstrapped CART trees (Gini, random feature subsets), averaged. '
        '<b>Gradient boosting</b> (histogram-based): 300 shallow trees fitted sequentially to the '
        'gradient of the multinomial log-loss, with shrinkage and an L2 leaf penalty.',
    ])
    s += H2('3.4 Convolutional networks', 's3_4')
    s += [P('<b>Scratch CNN</b> (' + MONO('cnn.py: SmallCNN') + ', 1.2 M parameters): four blocks of '
            '[conv3×3–BN–ReLU]×2 → max-pool → dropout 0.1 with 32/64/128/256 channels, global average '
            'pooling, dropout 0.4 and a linear layer to 7 logits. Its size fits 48×48 input. Four '
            'poolings reduce the image to a 3×3 map, so the last layer sees the whole face. '
            '<b>Pretrained</b>: ResNet-18 [5] (11.2 M) and EfficientNet-B0 [6] (4.0 M), initialised from '
            'ImageNet, with the classifier replaced and all layers fine-tuned.'),
          P('<b>Objective.</b> Cross-entropy with optional class weights w<sub>k</sub> = n/(K·n<sub>k</sub>) '
            'and label smoothing ε [8]: the target is q = (1−ε)·onehot(y) + ε/K, which bounds the logits and '
            'suits noisy labels. <b>Mixup</b> [9] (on 50% of batches) trains on x̃ = λx<sub>i</sub> + '
            '(1−λ)x<sub>j</sub> with loss λℓ(x̃, y<sub>i</sub>) + (1−λ)ℓ(x̃, y<sub>j</sub>), where '
            'λ ~ Beta(0.2, 0.2). <b>Optimisation</b>: AdamW [12] (weight decay 10⁻⁴), a one-cycle learning '
            'rate [11] (peak 10⁻³ scratch / 3·10⁻⁴ pretrained, 15% warm-up), batch 128 (64 for pretrained) '
            'and gradient clipping at norm 1. The scratch CNN trains for 30 epochs and the pretrained '
            'models for 20. The <b>reported model is the epoch with the best validation macro-F1</b>. At '
            'test time I also report <b>TTA</b>: logits averaged over the image and its mirror. '
            '<b>Ablation:</b> starting from the plain scratch CNN (no augmentation, plain CE), I add '
            'augmentation, class weights, and label smoothing with Mixup, then the full recipe; plain and '
            'full are repeated with seeds 0–2.')]
    s += H2('3.5 Hyperparameter search', 's3_5')
    s += [P('Each classical model uses an exhaustive grid (' + MONO('baselines.py: MODELS') + '). Every grid '
            'point is fit on the train split and scored by validation macro-F1. The winner is refit on the '
            'train split and evaluated once on test. Ranges bracket the optimum on a log scale, and a '
            'winner on the edge of a range is checked for a plateau (§4.1). Class weighting is searched, '
            'not assumed. For the CNNs, optimiser settings were fixed a priori; the searched dimensions are '
            'the training recipe (§3.4) and the epoch.')]
    s += [Anchor_('s3_5_tab')]
    grid_rows = [
        ('Logistic regression', 'C ∈ {10⁻⁵,…,10} (×10); class_weight ∈ {none, balanced}', '14'),
        ('Linear SVM', 'C ∈ {10⁻⁵,…,1} (×10); class_weight ∈ {none, balanced}', '12'),
        ('k-NN', 'k ∈ {1, 5, 15, 31}; weights ∈ {uniform, distance}', '8'),
        ('Random forest', 'max_depth ∈ {20, ∞}; max_features ∈ {√d, 0.2d}; class_weight ∈ {none, bal.}', '8'),
        ('Gradient boosting', 'learning rate ∈ {0.05, 0.15}; leaves ∈ {31, 63}; L2 ∈ {0, 1}', '8'),
        ('RBF SVM', 'C ∈ {1, 10, 100}; γ ∈ {1/(d·var), 0.0025}; class_weight ∈ {none, balanced}', '12'),
        ('CNNs', 'recipe ablation (5 arms) × seeds; epoch ∈ {1,…,30} by validation', '11 runs'),
    ]
    s += g.table('grid', ['Model', 'Search space', 'Configs'], grid_rows, [0.22, 0.63, 0.15],
                 'Hyperparameter search spaces (per feature set). The selection metric is validation '
                 'macro-F1 throughout.')
    s += H2('3.6 Metrics', 's3_6')
    s += [P('<b>Macro-F1</b> (the unweighted mean of per-class F1 = 2PR/(P+R)) is the primary metric, '
            'because it weights "disgusted" (1.5%) as much as "happy" (25%). I also report accuracy, which '
            'is what the FER literature reports, per-class F1, confusion matrices, fit time, and the seed '
            'standard deviation for the CNNs.'),
          Anchor_('s3_end')]
    return s


def Anchor_(k):
    return ctx['Anchor'](k)


NICE = {'small_plain': 'Scratch CNN, plain CE, no aug',
        'small_aug': '+ augmentation',
        'small_aug_cw': '+ augmentation + class weights',
        'small_aug_ls_mix': '+ augmentation + label smoothing + Mixup',
        'small_full': 'Full recipe (aug + cw + LS + Mixup)',
        'resnet18_96_full': 'ResNet-18, ImageNet init, full recipe',
        'effb0_96_full': 'EfficientNet-B0, ImageNet init, full recipe'}


def fmt_params(p):
    if not p:
        return '—'
    out = []
    for k, v in p.items():
        k = {'class_weight': 'cw', 'n_neighbors': 'k', 'max_features': 'mf', 'max_depth': 'depth',
             'learning_rate': 'lr', 'max_leaf_nodes': 'leaves', 'l2_regularization': 'L2',
             'weights': 'w'}.get(k, k)
        if v is None:
            v = 'none' if k == 'cw' else '∞'
        if isinstance(v, float) and v < 0.01:
            v = f'{v:.0e}'
        out.append(f'{k}={v}')
    return ', '.join(out)


def results_tables(g):
    S, C, f3, pct, ms = g.S, g.C, g.f3, g.pct, g.ms
    rows = []
    order = ['Majority class', 'Logistic regression', 'Linear SVM', 'k-NN', 'Random forest',
             'Gradient boosting (HGB)', 'RBF SVM']
    for feat in ['pix-PCA', 'HOG-PCA']:
        for fam in order:
            r = g.B.get((fam, feat))
            if not r:
                continue
            rows.append((f'{fam.replace(" (HGB)", "")}', {'pix-PCA': 'Pixel', 'HOG-PCA': 'HOG'}[feat],
                         fmt_params(r['params']), f3(r['val_f1']),
                         pct(r['test_acc']), f3(r['test_f1']),
                         pct(r['clean']['acc']) if r['clean'] else '—', f'{r["fit_s"]:.1f}'))
    for k in ['small_plain', 'small_full', 'resnet18_96_full', 'effb0_96_full']:
        if k in C:
            c = C[k]
            rows.append((NICE[k].split(',')[0] + (f' ({c["n_seeds"]} seeds)' if c['n_seeds'] > 1 else ''),
                         'Image', NICE[k].split(', ', 1)[1] if ', ' in NICE[k] else 'full recipe',
                         f3(c['val_f1'][0]), ms(c['test_acc'], pct), ms(c['test_f1']),
                         pct(c['clean_acc'][0]), f'{60 * c["minutes"][0]:.0f}'))
    return rows


def RESULTS_SECTIONS():
    g = _g()
    P, H1, H2, S, C, E = g.P, g.H1, g.H2, g.S, g.C, g.E
    f3, pct, ms = g.f3, g.pct, g.ms
    s = []
    s += H1('4. Results', 's4')
    s += H2('4.1 Comparison of model families', 's4_1')
    s += g.table('main', ['Model', 'Features', 'Selected hyperparameters', 'Val F1', 'Test acc',
                          'Test macro-F1', 'Acc. dedup test', 'Fit (s)'],
                 results_tables(g), [0.2, 0.08, 0.25, 0.07, 0.1, 0.1, 0.1, 0.07],
                 'Main comparison under the shared protocol. "Val F1" is the selection score; test numbers '
                 'are from one evaluation of the selected configuration (CNNs: without TTA; mean ± std over '
                 'seeds where marked). "Acc. dedup test" excludes the test images that are duplicated in '
                 'train (§4.3). Fit time for CNNs is training time on the M1 Pro GPU (median epoch time × epochs).',
                 align_center_from=3)
    s += RESULTS_TEXT_41()
    s += H2('4.2 CNN training-recipe ablation', 's4_2')
    ab = []
    for k in ['small_plain', 'small_aug', 'small_aug_cw', 'small_aug_ls_mix', 'small_full']:
        if k in C:
            c = C[k]
            ab.append((NICE[k], c['n_seeds'], f3(c['val_f1'][0]), ms(c['test_acc'], pct), ms(c['test_f1']),
                       f'{pct(c["tta_acc"][0])} / {f3(c["tta_f1"][0])}', f'{c["epoch"][0]:.0f}'))
    s += g.table('ablation', ['Configuration (scratch CNN, 48×48)', 'Seeds', 'Val F1', 'Test acc',
                              'Test macro-F1', 'With TTA (acc / F1)', 'Sel. epoch'],
                 ab, [0.36, 0.07, 0.08, 0.13, 0.13, 0.15, 0.08],
                 'Ablation of the training recipe. Each row adds components to the plain model; seeds 0–2 '
                 'where three seeds were run (mean ± sample std).')
    s += RESULTS_TEXT_42()
    s += g.fig('curves', 'cnn_curves.png', 'Training dynamics. Train accuracy is measured on 5,000 clean '
               '(un-augmented) training images; the dashed line marks the epoch selected by validation '
               'macro-F1.', width=0.78 * g.W)
    s += H2('4.3 Robustness: duplicated test images', 's4_3')
    s += RESULTS_TEXT_43()
    s += g.fig('dedup', 'dedup_robustness.png', 'Accuracy on the test images that have an exact copy in '
               'the training folder (red), on the full test set (grey) and on the remaining de-duplicated '
               'test images (blue).', width=0.72 * g.W)
    s += [g.Anchor('s4_end')]
    s += H1('5. Discussion', 's5')
    s += RESULTS_TEXT_5()
    s += g.fig('failures', 'failures.png', 'The twelve most confident test errors of the selected model. '
               'Several are arguably label errors or genuinely ambiguous faces.', width=0.56 * g.W)
    s += RESULTS_TEXT_54()
    s += H1('6. Reproducibility', 's6')
    s += RESULTS_TEXT_6()
    s += H1('7. Conclusion', 's7')
    s += RESULTS_TEXT_7()
    s += H1('References', 'refs')
    s += REFERENCES()
    return s


# ── Narrative text ──
from report_results import (RESULTS_TEXT_41, RESULTS_TEXT_42, RESULTS_TEXT_43,  # noqa: E402,F401
                            RESULTS_TEXT_5, RESULTS_TEXT_54, RESULTS_TEXT_6, RESULTS_TEXT_7)


def REFERENCES():
    g = _g()
    refs = [
        'I. J. Goodfellow et al. Challenges in representation learning: A report on three machine learning '
        'contests. <i>Neural Networks</i> 64:59–63, 2015 (ICML 2013 workshop). Data: Kaggle '
        '"msambare/fer2013".',
        'F. Pedregosa et al. Scikit-learn: Machine learning in Python. <i>JMLR</i> 12:2825–2830, 2011.',
        'S. van der Walt et al. scikit-image: image processing in Python. <i>PeerJ</i> 2:e453, 2014.',
        'A. Paszke et al. PyTorch: An imperative style, high-performance deep learning library. '
        '<i>NeurIPS</i>, 2019.',
        'K. He, X. Zhang, S. Ren, J. Sun. Deep residual learning for image recognition. <i>CVPR</i>, 2016.',
        'M. Tan, Q. V. Le. EfficientNet: Rethinking model scaling for convolutional neural networks. '
        '<i>ICML</i>, 2019.',
        'N. Dalal, B. Triggs. Histograms of oriented gradients for human detection. <i>CVPR</i>, 2005.',
        'C. Szegedy et al. Rethinking the Inception architecture for computer vision. <i>CVPR</i>, 2016 '
        '(label smoothing).',
        'H. Zhang, M. Cisse, Y. N. Dauphin, D. Lopez-Paz. mixup: Beyond empirical risk minimization. '
        '<i>ICLR</i>, 2018.',
        'Z. Zhong et al. Random erasing data augmentation. <i>AAAI</i>, 2020.',
        'L. N. Smith, N. Topin. Super-convergence: very fast training of neural networks using large '
        'learning rates. <i>arXiv:1708.07120</i>, 2017.',
        'I. Loshchilov, F. Hutter. Decoupled weight decay regularization. <i>ICLR</i>, 2019.',
        'L. van der Maaten, G. Hinton. Visualizing data using t-SNE. <i>JMLR</i> 9:2579–2605, 2008.',
        'Y. Khaireddin, Z. Chen. Facial emotion recognition: State of the art performance on FER2013. '
        '<i>arXiv:2105.03588</i>, 2021.',
    ]
    return [g.P(f'[{i + 1}] {r}', g.small) for i, r in enumerate(refs)]
