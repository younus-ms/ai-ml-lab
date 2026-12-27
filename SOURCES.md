# المصادر · Sources — station by station

لكل محطة المصدر الذي تتبعه، وما تم تبسيطه. كل رقم داخل المحطة يُحسب في الصفحة من البيانات
والنموذج، ولا يوجد جدول أرقام مكتوب بخط اليد.

Every station lists the paper or textbook it follows and what was simplified. Every number
on screen is computed in the page from the data and the model; no hand-written result tables.

| # | Station | Follows | Simplified |
|---|---------|---------|------------|
| 1 | Linear regression | Bishop, *Pattern Recognition and Machine Learning* (2006), §3.1 | 1-D input, full-batch gradient descent, no normal-equation solver |
| 2 | Loss surface & gradient descent | Goodfellow, Bengio & Courville, *Deep Learning* (2016), §4.3 | two parameters (slope, intercept) so the surface can be drawn; fixed learning-rate schedule |
| 3 | Learning rate | Bengio, *Practical recommendations for gradient-based training* (2012), §2.3 | one hidden size, tanh, three rates only, momentum fixed at 0.9 |
| 4 | Overfitting / underfitting | Hastie, Tibshirani & Friedman, *ESL* (2009), §2.9 | 1-D polynomial basis, least squares, single 70/30 split |
| 5 | Bias–variance | Geman, Bienenstock & Doursat, *Neural Computation* 4(1) (1992) | bootstrap resampling instead of the true data distribution; noise taken as the generator's σ² |
| 6 | Train / validation / test | *ESL* (2009), §7.2 | small MLP, fixed architecture, shares changed by slider |
| 7 | Cross-validation | Kohavi, *A study of cross-validation and bootstrap* (IJCAI 1995) | k-fold only (no stratified or repeated CV), MLP retrained per fold |
| 8 | L1 / L2 regularisation | Tibshirani, *Regression shrinkage and selection via the lasso* (JRSS-B 1996) | penalty applied by gradient descent, not coordinate descent; polynomial basis |
| 9 | Confusion matrix | Provost & Fawcett, *Data Science for Business* (2013), ch. 8 | synthetic 2-D scores from a small MLP, not a real clinical dataset |
| 10 | ROC & AUC | Fawcett, *An introduction to ROC analysis* (Pattern Recognition Letters 2006) | 50 threshold steps, trapezoid AUC on the empirical curve |
| 11 | Logistic regression | Bishop, *PRML* (2006), §4.3 | linear boundary only, no feature basis; gradient descent, not IRLS |
| 12 | Perceptron | Rosenblatt, *The perceptron* (Psych. Review 1958) | fixed step, single pass order, no averaging or pocket variant |
| 13 | Class imbalance | He & Garcia, *Learning from imbalanced data* (IEEE TKDE 2009) | 4% positives; class weighting and naive oversampling only (no SMOTE) |
| 14 | kNN | Cover & Hart, *Nearest neighbor pattern classification* (1967) | Euclidean distance, 2-D only, no weighting of neighbours |
| 15 | Naive Bayes | Zhang, *The optimality of naive Bayes* (FLAIRS 2004) | Gaussian likelihoods per class, two features, no smoothing |
| 16 | Decision tree | Breiman et al., *CART* (1984) | Gini impurity, axis-aligned binary splits, depth limit |
| 17 | Random forest | Breiman, *Random Forests* (Machine Learning 2001) | bootstrap resampling only (feature subsampling is not varied) |
| 18 | Gradient boosting | Friedman, *Greedy function approximation* (2001) | regression trees of depth 2, fixed shrinkage, no subsampling |
| 19 | SVM margin | Cortes & Vapnik, *Support-vector networks* (1995) | subgradient descent on the hinge loss, linear kernel only here |
| 20 | Kernel trick | Boser, Guyon & Vapnik, *COLT* (1992) | explicit z = x²+y² lift instead of a full RBF kernel expansion |
| 21 | k-means | Lloyd, *Least squares quantization in PCM* (1982) | Lloyd's algorithm with random point initialisation, no k-means++ |
| 22 | PCA | Jolliffe, *Principal Component Analysis* (2002) | two components by power iteration on the covariance matrix |
| 23 | Autoencoder | Hinton & Zemel, *Autoencoders and MDL* (NIPS 1994) | 2-8-k-8-2 tanh network trained on reconstruction MSE only |
| 24 | EM / Gaussian mixture | Dempster, Laird & Rubin, *Maximum likelihood from incomplete data* (1977) | one-dimensional mixture of two Gaussians, 40 EM steps |
| 25 | Curse of dimensionality | Beyer et al., *When is “nearest neighbor” meaningful?* (ICDT 1999) | uniform samples in a cube, one query at the centre |
| 26 | Feature scaling | LeCun et al., *Efficient BackProp* (1998), §4.3 | two features on extreme scales, one architecture, fixed learning rate |
| 27 | Hidden layer | Cybenko, *Approximation by superpositions of a sigmoidal function* (1989) | 2-D input, one hidden layer, tanh, two hidden coordinates shown |
| 28 | Backpropagation | Rumelhart, Hinton & Williams, *Back-propagating errors* (Nature 1986) | 2-3-1 network, sigmoid output, half-squared loss, numeric check on one weight |
| 29 | Activation functions | Glorot, Bordes & Bengio, *Deep sparse rectifier networks* (2011) | ReLU / tanh / sigmoid / linear, identical architecture and data |
| 30 | Initialisation | He, Zhang, Ren & Sun, *Delving deep into rectifiers* (ICCV 2015) | zero / small / He / large scalings on an 8-layer ReLU network |
| 31 | Vanishing gradients | Hochreiter (1991); Bengio, Simard & Frasconi (1994) | numeric gradient of one weight per layer, 2–10 hidden layers |
| 32 | Exploding gradients & clipping | Pascanu, Mikolov & Bengio, *On the difficulty of training recurrent networks* (ICML 2013) | global-norm clipping at 1.0, deliberately large initialisation |
| 33 | Batch size | Keskar et al. (ICLR 2017); Bottou (2012) | batches 1 / 16 / 160 on one dataset, same architecture |
| 34 | Momentum | Polyak (1964) | classical momentum only (no Nesterov) |
| 35 | Adam | Kingma & Ba, *Adam* (ICLR 2015) | two-parameter quadratic loss surface, analytic gradients |
| 36 | Learning-rate schedule | Loshchilov & Hutter, *SGDR* (ICLR 2017) | fixed vs exponential vs step decay, no warm restarts |
| 37 | Batch normalisation | Ioffe & Szegedy, *Batch Normalization* (ICML 2015) | one hidden layer written by hand; γ, β fixed at 1, 0; inference uses the last batch statistics |
| 38 | Dropout | Srivastava et al., *Dropout* (JMLR 2014) | input-level dropout on a two-input network (hidden-unit dropout is not simulated) |
| 39 | Early stopping | Prechelt, *Early stopping — but when?* (1998) | validation log-loss monitored, best copy tracked, patience window |
| 40 | Hyperparameter search | Bergstra & Bengio, *Random search* (JMLR 2012) | degree × λ space with polynomial fits, 12 trials per method |
| 41 | Convolution (1-D) | LeCun et al., *Gradient-based learning applied to document recognition* (1998) | three-tap kernel trained on a synthetic edge target |
| 42 | CNN feature maps | Krizhevsky, Sutskever & Hinton, *AlexNet* (NIPS 2012), §3 | 10×10 binary image, one 3×3 kernel, 2×2 max pooling, no learning |
| 43 | Pooling / translation | Scherer, Müller & Behnke, *Evaluation of pooling operations* (ICANN 2010) | 12×12 binary shape, shifts 0–4, mean absolute difference as the measure |
| 44 | RNN memory | Elman, *Finding structure in time* (1990) | one hidden unit, fixed input weight, single pulse, no training |
| 45 | LSTM gates | Hochreiter & Schmidhuber, *Long short-term memory* (1997) | two units with fixed random weights, forget-gate bias adjustable |
| 46 | BPTT | Bengio, Simard & Frasconi, *Learning long-term dependencies…* (IEEE TNN 1994) | one-unit RNN, gradient by central finite difference |
| 47 | Attention | Vaswani et al., *Attention is all you need* (NIPS 2017), §3.2 | four tokens, 2-D queries/keys/values, sharpness as an adjustable 1/√d substitute |
| 48 | Self-attention | Vaswani et al. (2017); Devlin et al., *BERT* (NAACL 2019) | four tokens, 2-D projections, one head, no training |
| 49 | Multi-head attention | Vaswani et al. (2017), §3.2.2 | two heads, 2-D projections, no output projection matrix |
| 50 | Transformer block | Vaswani et al. (2017); Xiong et al., *On layer normalization in the transformer* (ICML 2020) | 2-D tokens, one attention head, pre-norm order, fixed FFN weights |
| 51 | Positional encoding | Vaswani et al. (2017), §3.5 | sinusoid formula with adjustable base, cosine similarity between positions |
| 52 | Embeddings & cosine | Mikolov et al. (NIPS 2013); Levy & Goldberg (NIPS 2014) | PPMI over a 13-sentence corpus with a 10-word vocabulary, no training |
| 53 | Tokenisation (BPE) | Sennrich, Haddow & Birch, *Subword units* (ACL 2016); Karpathy, *minbpe* | merges trained on a 40-word toy corpus, no byte-level fallback |
| 54 | Softmax & temperature | Hinton, Vinyals & Dean, *Distilling the knowledge* (2015), §3 | six fixed logits, temperature applied to probabilities after softmax |
| 55 | Top-k sampling | Fan, Lewis & Dauphin, *Hierarchical neural story generation* (ACL 2018), §5 | eight fixed logits, 30 real draws per press, temperature 1 |
| 56 | Top-p (nucleus) | Holtzman et al., *The curious case of neural text degeneration* (ICLR 2020) | eight fixed logits, sharpness adjustable, cut p adjustable |
| 57 | Beam search | Freitag & Al-Onaizan, *Beam search strategies for neural machine translation* (2017) | bigram computed from a small corpus, beam width 1–5, length 3–9 |
| 58 | Perplexity | Jurafsky & Martin, *Speech and Language Processing* 3rd ed., ch. 3 | bigram model, train/test split fixed in the file, unknown-token count shown |
| 59 | Fine-tuning vs retrieval | Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP* (NeurIPS 2020) | memory is a lookup table over ten facts, not a neural LM; retrieval is cosine over bag-of-words |
| 60 | LoRA | Hu et al., *LoRA: Low-Rank Adaptation* (ICLR 2022) | 8×8 linear layer, analytic gradients, task change fixed at rank 3 |
| 61 | Quantisation | Dettmers et al., *LLM.int8()* (2022) | 6×6 weight tensor, symmetric quantisation, per-tensor or per-row scale |
| 62 | Hallucination and abstention | Geifman & El-Yaniv, *Selective Classification for Deep Neural Networks* (NeurIPS 2017) | 240 synthetic questions with a known confidence–correctness link |
| 63 | Calibration | Guo et al., *On Calibration of Modern Neural Networks* (ICML 2017) | real logistic regression, temperature fitted by grid search on a separate split |
| 64 | Adversarial examples | Goodfellow, Shlens & Szegedy, *Explaining and Harnessing Adversarial Examples* (ICLR 2015) | linear classifier, FGSM step, 90 points |
| 65 | Data leakage | Kaufman et al., *Leakage in Data Mining* (2012) | 120 rows, 40 pure-noise features, 5-fold CV; target is random so any score above 50% is leakage |
| 66 | Distribution shift | Quiñonero-Candela et al., *Dataset Shift in Machine Learning* (2009) | one-dimensional logistic classifier, mean-shifted test set |
| 67 | Fairness | Hardt, Price & Srebro, *Equality of Opportunity in Supervised Learning* (NeurIPS 2016) | one-feature logistic model, two synthetic groups with different base rates |
| 68 | Guardrails | Inan et al., *Llama Guard* (2023) | 800 synthetic inputs with overlapping risk scores |
| 69 | In-context examples | Brown et al., *Language Models are Few-Shot Learners* (NeurIPS 2020) | nearest neighbour over character bigrams, not a language model; task rule is word length |
| 70 | Retrieval with TF-IDF | Robertson & Zaragoza, *The Probabilistic Relevance Framework* (2009) | ten short documents, log-smoothed IDF, cosine on unit vectors |
| 71 | Diffusion | Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models* (NeurIPS 2020) | 40-step linear β schedule, 1-D Gaussian mixture, reverse path uses the analytic score |
| 72 | GAN | Goodfellow et al., *Generative Adversarial Nets* (NeurIPS 2014) | 1-D generator `a·z+b`, two-feature logistic discriminator, alternating SGD |
| 73 | Latent space (PPCA) | Tipping & Bishop, *Probabilistic PCA* (JRSS-B 1999) | linear Gaussian latent model, closed-form eigen-decomposition; the VAE is its nonlinear generalisation |
| 74 | Character generation | Karpathy, *The Unreasonable Effectiveness of RNNs* (2015) | trigram character table over a short Arabic corpus, temperature sampling |
| 75 | Bandit | Sutton & Barto, *Reinforcement Learning: An Introduction*, ch. 2 | five arms, ε-greedy, 100–2000 pulls, reward noise 0.25 |
| 76 | Q-learning | Watkins & Dayan, *Q-learning* (Machine Learning, 1992) | 6×6 grid with four walls, tabular Q-learning, ε-greedy 0.2 |
| 77 | Discount factor | Sutton & Barto, *Reinforcement Learning: An Introduction*, ch. 3 | closed-form chain values γ^d, no learning loop |
| 78 | Exploration decay | Sutton & Barto, ch. 2 (decaying ε) | four arms, ε_t = ε0/(1+t/τ), same seed for both schedules |
| 79 | Policy gradient (REINFORCE) | Williams, *Simple Statistical Gradient-Following Algorithms* (1992) | three actions, softmax policy, reward noise 0.3, running-mean baseline |
| 80 | Ensembles | Breiman, *Random Forests* (2001) | 220 training points, forest depth 6, vote accuracy on a fixed test split |
| 81 | Bagging vs boosting | Friedman, *Greedy Function Approximation* (2001) | 1-D regression trees, bootstrap averaging against residual boosting (lr 0.3) |
| 82 | Pruning | Breiman et al., *Classification and Regression Trees* (1984) | CART with depth and min-leaf limits, fixed train/test split |
| 83 | Distillation | Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network* (2015) | teacher 2-24-24-2, student 2-6-2, same seed for both students, temperature softening |
| 84 | Federated averaging | McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (AISTATS 2017) | six clients with shifted inputs, weighted weight averaging, centralised run at matched step count |
| 85 | Differential privacy | Dwork & Roth, *The Algorithmic Foundations of Differential Privacy* (2014) | 60 binary records, mean query, Laplace mechanism, 400 draws to show the release distribution |
| 86 | Active learning | Settles, *Active Learning Literature Survey* (2010) | 3-NN on 2-D data, uncertainty by vote tie against random selection, 300-point pool |
| 87 | Recommender (matrix factorisation) | Koren, Bell & Volinsky, *Matrix Factorization Techniques for Recommender Systems* (2009) | 8 users × 10 items generated from three true factors, 65% observed, SGD with bias terms |
| 88 | DBSCAN | Ester et al., *A Density-Based Algorithm for Discovering Clusters* (KDD 1996) | 167 points in three shapes plus noise, BFS expansion, ε and minPts adjustable |
| 93 | بطاقة النموذج | Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019) | نموذج لوجستي ثابت، مجموعتا اختبار بتركيبين، 12% ضجيج تسميات في محطة 92 |
| 94 | تحليل الأخطاء بالشرائح | Chung et al., *Automated Data Slicing* (2020)؛ Sagawa et al., *Group DRO* (ICLR 2020) | أربع شرائح بتداخل مختلف، موازنة بأخذ عينات متساوٍ |
| 95 | حدّ قرار بتكلفة | Provost & Fawcett, *Robust Classification for Imprecise Environments* (2001) | نسبة 5% موجبة، 100 حدّ، تكلفة محسوبة على مجموعة اختبار |
| 96 | متعدد الملصقات مقابل متعدد الفئات | Tsoumakas & Katakis, *Multi-Label Classification: An Overview* (2007) | سيجمود مستقل لكل ملصق مقابل softmax على 4 تركيبات، نفس البيانات ونفس البذرة |
| 97 | تسلسل إلى تسلسل | Sutskever, Vinyals & Le, *Sequence to Sequence Learning with Neural Networks* (NeurIPS 2014) | مُرمِّز/مُفكِّك RNN بأبعاد 10، BPTT مكتوب يدويًا مع قصّ معيار، مفردات 4+EOS |
| 98 | خريطة الانتباه | Vaswani et al., *Attention Is All You Need* (NeurIPS 2017) | متجهات PPMI+SVD من مدونة 8 جمل؛ Q وK إسقاطان ثابتان ببذرة (مش رأس مدرَّب) |
| 99 | قانون القياس | Kaplan et al., *Scaling Laws* (2020)؛ Hestness et al., *Deep Learning Scaling is Predictable* (2017) | متعددة حدود درجة 9 بأصغر مربعات على 20→1280 نقطة؛ المحور هو البيانات، ومحور حجم النموذج يحتاج تدريبًا أضخم |
| 100 | خط الأنابيب الكامل | Guo et al., *On Calibration of Modern Neural Networks* (ICML 2017)؛ Sculley et al., *Hidden Technical Debt* (2015) | لوجستي على ميزتين، معايرة درجة حرارة على التحقق، حدّ بتكلفة، تقييم على اختبار منفصل |

## ملاحظات · Notes

- الأرقام المعروضة كلها ناتجة عن الحساب: الخسارة، الدقة، الأوزان، AUC، المصفوفة.
  Where a station shows a constant (a threshold, a critical value), it is labelled in the text and
  repeated here with its origin.
- الرسومات توضيحية، والمحاور بمقاييس حقيقية للبيانات المعروضة.
  Drawings are schematics; axes use the real scale of the plotted values.
