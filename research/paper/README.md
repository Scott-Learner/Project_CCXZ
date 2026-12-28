# ClockLift: How Much History Should a Multi-Horizon Forecaster See?

[Read the complete PDF](clocklift.pdf) · [LaTeX](clocklift.tex) · [Sources and calculations](BUILD.md) · [中文改进报告](../IMPROVEMENTS.zh.pdf)

[Published task rows](published_ett.csv) · [ClockLift means](clocklift_means.csv) · [Channel statistics](ett_context.csv) · [Diagnostic code](ett_context.py)

## Abstract

A fixed observation count imposes different time budgets on sensors with different sampling rates. We study this choice on the Electricity Transformer Temperature benchmark using ClockLift, a forecaster that combines 21 days of history, four globally shared lifting parameters and one neural predictor per dataset for four horizons. Across three seeds and sixteen tasks, its mean squared error is 0.31000 and its mean absolute error is 0.35638. Relative to the published WPMixer task rows these values are lower by 2.28% and 2.29%. We contextualize the result using four published comparison tables and an analysis of all 28 dataset–channel pairs. The largest squared-error gap occurs on ETTm2, where seven-day correlation barely exceeds the average of the adjacent daily lags. When both methods receive 512 samples, only two datasets retain a lead on both metrics. The evidence supports the complete forecasting procedure, with substantial uncertainty about how much of its performance comes from weekly alignment or the learned transform.

## Introduction

A forecast made on Monday at noon can use earlier Mondays to estimate the load expected at the same time next week. The last 512 hourly readings contain three such observations. At fifteen-minute resolution, 512 readings reach back only to the preceding Wednesday. A model that never receives earlier Mondays must infer weekly regularity through other inputs or through parameters learned across training windows.

This difference complicates a familiar question in long-term forecasting. When a multiscale model performs well, how much credit belongs to its representation, and how much to the portion of history made available to it? The Electricity Transformer Temperature (ETT) benchmark (Zhou et al., 2021) offers a way to investigate the question. It contains two sources observed at two sampling frequencies, with six load variables and an oil-temperature series. The same horizon in steps corresponds to different physical durations. Both the information available to a predictor and the task it faces change with sampling rate.

ClockLift fixes the input duration at three weeks. It uses a learnable reversible transform with four shared parameters and trains a single forecasting network across four horizons within each dataset. The representation can change with forecast supervision while the inverse follows directly from the forward operations. The small number of degrees of freedom in the transform makes fixed Haar and direct time-domain prediction informative controls.

We address three questions. First, how does the procedure compare with wavelet, linear, mixer and attention models under their documented protocols? Second, does a three-week history expose distinctive structure at weekly lags? Third, what can the observed controls tell us about invertibility, generalization and the cost of sharing? We answer the first with a reconstruction of published task-level benchmarks, the second with direct measurements on the training period, and the third with context controls, transform ablations and later-period results. The standard ETT test set informed model selection. We treat the standard results as exploratory.

## Forecasting across representations and time scales

### What is the temporal unit of a prediction?

**Linear projections and explicit cycles.**
A direct linear map from a context to a forecast is a useful starting point because each output can place weight on a different lag. DLinear (Zeng et al., 2023) separates a moving-average trend from a residual and applies linear forecasting maps to the two components. With fixed linear smoothing, the composition is still linear. Its usefulness comes from how the problem is parameterized and optimized. A weekly lag can receive a direct weight only when the input spans that lag. CycleNet (Lin et al., 2024) takes a different approach by learning a repeating template and forecasting the residual. A template can store recurring structure across training windows even when any one input is short. ClockLift instead supplies the corresponding observations within each example. The two choices have different failure modes when the phase or amplitude of a cycle changes.

**Patches and variable tokens.**
PatchTST (Nie et al., 2023) divides each variable into patches and shares a Transformer across variables. A token can summarize a short local trajectory, and attention can compare trajectories separated by many steps. With patch length 16 and stride 8, its supervised 512-step and 336-step variants use 64 and 42 tokens under the paper's padding convention. A patch spans 16 hours on ETTh and four hours on ETTm. Holding patch length constant in samples changes the scale at which local evidence enters the model. The self-supervised variant masks patches and learns to reconstruct them. Our comparisons use the supervised variants so that pretraining and history length remain distinguishable.

iTransformer (Liu et al., 2024) embeds an entire variable history into one token and applies attention across variables. This can be useful when load measurements give information about future temperature, but the temporal encoder must preserve the relevant lag structure before variables interact. Informer (Zhou et al., 2021) reduces the cost of long temporal attention using a sparse query mechanism. The three designs allocate computation to different relationships. An error table alone cannot identify which relationships were used.

### Decomposition, mixing and spectral representations

**Trend, seasonality and periodicity.**
Autoformer (Wu et al., 2021) repeatedly separates smooth and residual components and aggregates shifted subseries through autocorrelation. FEDformer (Zhou et al., 2022) combines decomposition with operations on selected spectral components, including Fourier and wavelet constructions. A narrow spectral representation is attractive for recurrent oscillations. When the timing of a peak moves, its phase can matter as much as its amplitude. TimesNet (Wu et al., 2023) uses dominant periods to reshape a series into two-dimensional arrays so that convolution can operate within and across periods. Unlike a predetermined weekly context, its period estimates depend on the observed series.

**MLP forecasters.**
TSMixer (Chen et al., 2023) alternates mixing along the time and feature axes. TimeMixer (Wang et al., 2024) creates a hierarchy of sampled signals, mixes components across scales and combines forecasts from multiple predictors. Coarse inputs make a long trend economical to represent, but downsampling without a complementary detail stream may discard timing information. WPMixer (Murad et al., 2024) retains detail bands, applies patch and embedding mixing in separate resolution branches and synthesizes the forecast. Its published ETT configurations use 512 input steps throughout, but their filters, depths and training schedules vary with the task. This makes it the most relevant reference for a learned multiresolution front end.

### What is gained by learning a wavelet?

**Fixed filter banks.**
A discrete wavelet transform (DWT) filters and downsamples an approximation sequence. In standard notation, for $a_0=x$,

$$
 a_{j+1}[k]=\sum_n h_0[n-2k]a_j[n],\qquad
 d_{j+1}[k]=\sum_n h_1[n-2k]a_j[n].
$$

The output at depth $J$ consists of $a_J$ and $d_1,\ldots,d_J$ (Mallat, 1989). Wavelet packets also allow recursion on detail nodes. A packet basis corresponds to a partition of the tree that covers every path exactly once (Coifman & Wickerhauser, 1992). A richer partition can isolate a narrow oscillation, although the criterion for selecting it matters. Minimizing a reconstruction cost on observed inputs and minimizing error on future targets can favor different partitions.

**Trainable filter banks.**
DeSpaWN (Michau et al., 2022) learns filters and thresholds for unsupervised monitoring. Learnable wavelet packets (Frusque & Fink, 2022a, Frusque & Fink, 2022b) adapt time–frequency representations for spectrograms and denoising. Both lines of work address a representation question that precedes forecasting. A short-lived spike may have high reconstruction cost and little predictive value. Conversely, an onset of small amplitude may anticipate a large load change. We use future values as the supervised signal and impose reversibility through lifting (Daubechies & Sweldens, 1998). Appendix A derives the inverse and gives a counterexample to energy as a proxy for predictability.

**Wavelet forecasting.**
W-Transformers (Sasal et al., 2022) use maximal-overlap wavelets and local Transformers for univariate prediction. Retaining samples at each scale trades redundancy for less sensitivity to decimation phase. WaveletMixer (Zhang et al., 2025) combines multiresolution features with MLP mixing. WDformer (Wang et al., 2025) uses wavelet analysis and differential attention, taking a difference between attention maps to reduce shared responses. FEDformer and WDformer use distinct mechanisms and have separate entries in our comparisons. ClockLift concentrates adaptation in a small shared transform and shares forecast parameters across horizons. This choice raises a testable question about whether an adaptive basis adds predictive value once input duration is controlled.

## ClockLift

### Time budgets

Let $q$ be the number of observations per day and $C=7$. At forecast origin $t$, we observe $X_t=x_{t-L+1:t}$ and predict $Y_{t,H}=x_{t+1:t+H}$ for $H\in\mathcal H=\{96,192,336,720\}$. We set $L=21q$. Table 1 shows the asymmetry that remains after fixing the duration. At the hourly rate, the longest target extends nine days beyond the duration of the observed history. At the faster rate even the longest target spans less than eight days.

**Table 1.** Time budgets in days. The last four columns convert the benchmark horizons into elapsed time. $L$ is the ClockLift input length in observations.

| Series | $q$ | $L$ | 512 steps | 96 | 192 | 336 | 720 |
|---|---|---|---|---|---|---|---|
| ETTh1, ETTh2 | 24 | 504 | 21.33 | 4 | 8 | 14 | 30 |
| ETTm1, ETTm2 | 96 | 2,016 | 5.33 | 1 | 2 | 3.5 | 7.5 |

[**Figure 1 in the PDF**](clocklift.pdf) — Available history at the forecast origin. Circles mark preceding weekly phases of the first target. The bars show elapsed coverage, independent of how a model encodes the observations.

For any target position $j$, the historical points at its weekly phase have indices $t+j-kP$ with $P=7q$ and integer $k\geq1$. The number accessible to a predictor is

$$
 N_L(j)=\left\lfloor\frac{j+L-1}{P}\right\rfloor-
         \left\lfloor\frac{j-1}{P}\right\rfloor.
$$

This count follows by restricting each index to $[t-L+1,t]$. For $L=3P$, it equals three at every lead. For $L=512$ and $P=672$, the first 160 targets have zero matches. Some later leads have one. Figure 1 therefore concerns the beginning of the forecast. Weekly coverage can vary within a single long target window.

### Reversible analysis and shared prediction

ClockLift has a global set of four trainable lifting scalars $\phi$ and neural forecasting parameters $\theta$ shared by the four horizon tasks within a dataset. Write $F_{\theta,\phi}(X_t;H)$ for the resulting forecast of length $H$. This notation identifies the requested output. It does not require that a shorter forecast be a prefix of a longer one.

A lifting pair can be described by splitting a channel into even and odd samples $e$ and $o$. A prediction operation $P_\phi$ uses the even samples to predict the odd samples. An update $U_\phi$ transfers information from the resulting detail into the coarse representation. In operator notation,

$$
 d=o-P_\phi(e),\qquad a=e+U_\phi(d),\qquad
 e=a-U_\phi(d),\qquad o=d+P_\phi(e).
$$

The last two operations recover the original pair if coefficient values and boundary conventions agree. The identity follows by substitution for any compatible operators. In particular, the inverse need not be learned separately. This equation describes the lifting construction at the operator level. The four-scalar parameter count alone does not identify the filter taps or boundary rule.

[**Figure 2 in the PDF**](clocklift.pdf) — Parameter sharing and supervision. The arrows describe information and gradient flow. The four horizons use one fitted model per dataset.

### Training and inference

For a training window, the prediction loss is the average squared error over its forecast positions and variables,

$$
 \ell_{t,H}(\theta,\phi)=\frac{1}{HC}\sum_{j=1}^H\sum_{c=1}^C
 \left[F_{\theta,\phi}(X_t;H)_{j,c}-x_{t+j,c}\right]^2.
$$

The training examples supply supervision across the four lengths. Both parameter groups receive gradients from the forecast loss. A separate reconstruction pretraining phase is unnecessary for the main specification. In an exactly reversible transform, a pure round-trip loss with every coefficient retained would be zero for every admissible setting of the lifting parameters. A forecast loss can distinguish those settings because a finite-capacity predictor may exploit one representation more easily than another.

The effective importance of a target position depends on the sampling of horizons. Let $\pi_H$ denote the probability of sampling length $H$. When origins are shared, the total coefficient on position $j$ under separate per-horizon means is proportional to $\sum_{H\ge j}\pi_H/H$. Thus a model trained on uniform horizon draws can emphasize short leads even with ordinary MSE. Appendix B quantifies this effect and distinguishes it from explicit distance weighting.

At evaluation the fitted parameters for a dataset are reused for each requested length. The grid requires four fitted models per seed, twelve across three seeds. Each contains 2,904 or 4,136 trainable parameters. The lifting scalars account for at most 0.14% of the total. Parameter count measures storage for weights. It leaves open the cost of activations, history retrieval and processing 2,016 values per channel.

## Data and evaluation

### What the observations contain

ETTh1 and ETTm1 refer to one source, ETTh2 and ETTm2 to another. We evaluate multivariate forecasts of all seven channels. A temperature-only score would be a different target. The conventional chronological benchmark uses twelve months for training and four each for validation and testing (Zhou et al., 2021). For our independent descriptive analysis we take precisely the first $360q$ records in each public ETT-small file. We check timestamp spacing and channel order before computing statistics. All descriptive results below use that prefix, without model fitting or access to future test observations.

For each channel $c$ and day lag $k$, we compute the Pearson correlation $r_c(k)$ between $x_{s,c}$ and $x_{s-kq,c}$ on a common set of target indices, days 22 through 360. Averaging the seven correlations gives $\bar r(k)$. To distinguish broad persistence from a peak around a weekly lag we define

$$
 B_7=\bar r(7)-\tfrac12\{\bar r(6)+\bar r(8)\}.
$$

This local difference cancels a linear slope in the lag curve. Curvature, shifts in operating regimes and other cycles can all influence it. A large value would justify looking more closely at weekly recurrence. A small value is compatible with substantial information at long lags.

**Table 2.** Training-period diagnostics. Correlations are averaged across seven channels. The last column is the average fraction of centered energy in the finest fixed Haar detail.

| Dataset | 1 day | 7 days | 14 days | 21 days | $B_7$ | Detail (%) |
|---|---|---|---|---|---|---|
| ETTh1 | .7723 | .6777 | .6036 | .5569 | .01001 | 2.73 |
| ETTh2 | .8199 | .5886 | .4958 | .4399 | .00034 | 2.30 |
| ETTm1 | .7678 | .6756 | .6020 | .5535 | .01043 | 1.19 |
| ETTm2 | .8215 | .5895 | .4968 | .4394 | .00018 | 0.77 |

Table 2 shows nearly identical weekly correlations within each source across sampling rates. In contrast, adjacent samples differ less at the faster rate, as reflected in the Haar detail fraction. A fixed number of samples therefore changes both the history available and the physical meaning of fine-scale variation. Appendix C shows why the small mean $B_7$ of the second source conceals opposing channel effects.

### Metrics and comparison design

For errors $e_{t,j,c}$ on $n_H$ evaluation origins, define

$$
 E_p(H)=\frac{1}{n_HHC}\sum_t\sum_{j=1}^H\sum_{c=1}^C |e_{t,j,c}|^p.
$$

We use $E_2$ (MSE) and $E_1$ (MAE) on the benchmark scale. Each horizon contributes one score regardless of its number of target values. We average the three ClockLift seed scores and the four horizons per dataset, then average the four datasets. A joint win requires both metrics to be strictly lower at the specified aggregation level. We make no conversion from standardized error to physical degrees or kilowatts.

**Sources.**
We extracted sixteen horizon rows per configuration from four papers. Source W is the tuned comparison of Murad et al. (2024), Table 2, version 1. Its TimeMixer results come from Wang et al. (2024). Source P is the supervised comparison of Nie et al. (2023), Table 3. It includes fixed patch settings, a 336-step linear baseline and a search over several input lengths for decomposition Transformers. Source I is the common 96-step protocol in Table 10 of Liu et al. (2024). Source D is Table 2 of Wang et al. (2025), also with 96 input steps. We cross-checked the repeated iTransformer entries. WPMixer's Table 7 fixes the ETT look-back at 512 in all sixteen configurations. Its training criterion is Smooth L1, whereas ClockLift uses MSE. Even matching the look-back leaves other training choices free to differ.

**Table 3.** Multivariate ETT errors (MSE/MAE). Each dataset cell averages the same four horizons. W, P, I and D identify the source tables in the text. Tuned and search denote source-specific choices. The last row is our three-seed result with $L=504$ or $2{,}016$. The blocks represent different experimental conditions.

| Method | Source | Steps | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Macro  |
|---|---|---|---|---|---|---|---|
| WPMixer | W | 512 | .3788/.4088 | .3085/.3700 | .3360/.3733 | .2458/.3070 | .3173/.3648  |
| TimeMixer | W | tuned | .4113/.4233 | .3155/.3840 | .3483/.3758 | .2563/.3155 | .3328/.3746  |
| TSMixer | W | tuned | .4120/.4283 | .3548/.4005 | .3468/.3750 | .2668/.3220 | .3451/.3814  |
| PatchTST/64 | P | 512 | .4130/.4343 | .3308/.3813 | .3528/.3820 | .2563/.3165 | .3382/.3785  |
| PatchTST/42 | P | 336 | .4173/.4305 | .3308/.3793 | .3520/.3818 | .2575/.3153 | .3394/.3767  |
| DLinear | P | 336 | .4228/.4370 | .4313/.4468 | .3570/.3788 | .2673/.3315 | .3696/.3985  |
| FEDformer | P | search | .4280/.4538 | .3878/.4340 | .3823/.4220 | .2915/.3433 | .3724/.4133  |
| Autoformer | P | search | .4730/.4768 | .4220/.4428 | .5153/.4930 | .3100/.3568 | .4301/.4423  |
| iTransformer | I | 96 | .4543/.4475 | .3830/.4065 | .4070/.4095 | .2883/.3320 | .3831/.3989  |
| PatchTST | I | 96 | .4688/.4545 | .3868/.4068 | .3873/.4003 | .2808/.3260 | .3809/.3969  |
| TimesNet | I | 96 | .4580/.4500 | .4140/.4270 | .4000/.4058 | .2913/.3325 | .3908/.4038  |
| DLinear | I | 96 | .4558/.4518 | .5588/.5153 | .4030/.4068 | .3500/.4008 | .4419/.4436  |
| FEDformer | I | 96 | .4403/.4598 | .4365/.4493 | .4483/.4523 | .3045/.3490 | .4074/.4276  |
| Autoformer | I | 96 | .4960/.4873 | .4498/.4593 | .5875/.5173 | .3270/.3708 | .4651/.4586  |
| WDformer | D | 96 | .4603/.4523 | .3855/.4073 | .4085/.4140 | .2898/.3315 | .3860/.4013  |
| ClockLift | This work | $21q$ | .3728/.3995 | .3058/.3576 | .3289/.3687 | .2325/.2997 | .3100/.3564 |

## Results

### Published benchmarks and the importance of context

Table 3 reports all four dataset means for fifteen published configurations. Each mean is calculated from the task entries in its stated source. Appendix D gives the individual horizons for the key comparisons. These numbers describe what each paper reports. We did not retrain the literature baselines for this comparison.

**Even the order of models can change with the protocol.**
At 96 steps, PatchTST has a mean MSE of 0.38088 and FEDformer 0.40738. On ETTh1 alone, FEDformer scores 0.44025 versus PatchTST's 0.46875. In source P, PatchTST/64 scores 0.41300 on ETTh1 and FEDformer 0.42800. The ETTh1 ordering reverses. Selecting a preferred row separately for each dataset would describe a procedure with access to the outcomes. We preserve the full configurations.

**Longer patch sequences do not win uniformly.**
PatchTST/64 has a slightly lower macro MSE than PatchTST/42 (0.33819 versus 0.33938) and higher MAE (0.37850 versus 0.37669). Across the sixteen tasks, the longer variant strictly wins both metrics once and the shorter one five times. The remaining comparisons split the metrics or tie. In contrast, the published WPMixer values are lower on both metrics for all sixteen tasks relative to PatchTST/64 at the same input count. This is one reason for using WPMixer as the primary reference.

**Short-window attention models.**
WDformer has a macro MSE of 0.38600, close to the iTransformer value of 0.38313 under a 96-step input. At 336 steps ahead their dataset-averaged MSEs both equal 0.41300. The equality hides differences by source and by metric. WDformer gives 0.425 on ETTh2 and 0.491 on ETTh1, compared with 0.428 and 0.487 for iTransformer. Neither a wavelet decomposition nor cross-variable attention supplies a uniform advantage here.

**Table 4.** Primary comparison at the precision of the recorded ClockLift summaries. Gains are relative decreases from WPMixer. Gains use the dataset rows before rounding the macro means.

| Dataset | WPMixer MSE | WPMixer MAE | ClockLift MSE | ClockLift MAE | MSE gain (%) | MAE gain (%) |
|---|---|---|---|---|---|---|
| ETTh1 | .37875 | .40875 | .37284 | .39954 | 1.56 | 2.25 |
| ETTh2 | .30850 | .37000 | .30581 | .35760 | 0.87 | 3.35 |
| ETTm1 | .33600 | .37325 | .32889 | .36869 | 2.12 | 1.22 |
| ETTm2 | .24575 | .30700 | .23248 | .29971 | 5.40 | 2.37 |
| Macro | .31725 | .36475 | .31000 | .35638 | 2.28 | 2.29 |

### ClockLift relative to WPMixer

The four dataset means favor ClockLift on both metrics (Table 4). The largest absolute MSE difference is 0.01327 on ETTm2. This one series group contributes 45.8% of the summed difference across the four datasets. Excluding it leaves 0.33585 versus 0.34108, a descriptive 1.54% reduction. ETTh2 gives the smallest relative MSE decrease and the largest MAE decrease. A model could produce this pattern by reducing many small deviations while retaining a few large misses. Aggregate metrics cannot establish the residual distribution.

A second way to examine concentration is to group the differences by frequency. The hourly pair contributes $0.00591+0.00269=0.00860$ of the summed MSE gap. The quarter-hourly pair contributes $0.00711+0.01327=0.02038$, or 70.3% of the total. For MAE the same pair contributes only $0.01185/0.03346=35.4%$. An account based entirely on additional quarter-hourly context would have to explain the sizeable hourly MAE differences as well.

### Controls and temporal generalization

**Which unit wins?**
The dataset-level direction holds across the three reported seeds. Comparing individual horizon tasks at seed 42 with the published WPMixer rows gives 14 joint wins out of 16. A separate local WPMixer training comparison gives 15 out of 16 for each seed. A later period of approximately 126 days, set aside before its evaluation, gives 14 out of 16 against the corresponding reference. The three comparisons involve different references, initializations or test periods. We report them separately. The retained summaries contain no per-horizon ClockLift values from which a reader could identify the two exceptions to the first count.

**Holding the sample budget fixed.**
With 512 inputs for both methods, two of the four datasets retain a ClockLift lead in both mean metrics. The control adds eight hourly observations but removes 1,504 quarter-hourly observations. At the faster rate, three observations at every weekly phase become zero or one. At the same time, the predictor loses many examples of daily transitions and a longer estimate of the local level. This control cannot isolate weekly recurrence from those alternatives.

**Holding the representation fixed.**
The reported learned filters have a small consistent edge over fixed Haar, while direct time-domain prediction remains competitive. The aggregate record provides no paired confidence interval for this comparison. The four-scalar transform is an economical choice, but its parameter count gives no estimate of its contribution to error. A fully crossed study would fit direct, fixed Haar and learned lifting models at both context lengths using common origins, forecast losses and tuning budgets.

## Discussion

**Is three-week coverage useful because of weekly seasonality?**
ETTm2 presents the strongest challenge to this interpretation. It has the largest MSE gap and a seven-day correlation of 0.5895. Its six- and eight-day correlations are 0.6065 and 0.5722. The seven-day value exceeds their midpoint by only about 0.00018. ETTh1 and ETTm1 have larger local increments but smaller MSE gains. Four related datasets cannot support a regression of accuracy on periodicity. They do show why calendar coverage and a pronounced weekly peak should be treated as separate hypotheses. A model might benefit from several weeks of data by estimating a slowly changing level even in the absence of a strong weekday effect.

**What should be shared?**
A common temporal map pools examples across forecast lengths. It can also tie together tasks requiring different features. Consider a brief load excursion that is informative for the next few hours but irrelevant two weeks later. A loss emphasizing short positions can preserve that cue at the expense of a stable long-term estimate. Conversely, a model tuned for a smooth long horizon may underestimate an abrupt excursion. Reporting an error curve by lead and a consistency score on overlapping forecast prefixes would directly test these possibilities.

**External validity and risk.**
Separate dataset checks favored the procedure on Weather but did not show a lead over WPMixer on Electricity. Those outcomes concern the transfer of a training recipe. They leave zero-shot transfer of one fitted network untested. Further, hourly and quarter-hourly observations from one source are related. The sixteen tasks provide sixteen forecasting conditions, far fewer independent environments. Standard errors based on independent sliding windows would also ignore overlap between adjacent targets. A convincing uncertainty analysis would use paired forecast errors on shared origins and blocks long enough to retain temporal dependence.

## Conclusion

ClockLift places three weeks of observations in every context and shares one compact predictor across four horizons. The complete procedure yields lower MSE and MAE than the published WPMixer reference on the four ETT dataset means. The 512-step control, opposing channel-level weekly contrasts and strong time-domain alternative limit what can be inferred about the cause. The most informative comparison for further work is to vary representation and context independently on a prospectively held-out source.

## Reproducibility statement

Sections 3–5 specify the input rule, supervision, evaluation units and reference tables. Appendices C and D define the data calculations and give the extracted scores. Accompanying files contain the CPU diagnostic, all public comparison rows and the recorded model means. The aggregate experiment record does not specify the precise neural layer layout, filter stencils, horizon sampler, optimizer schedule or seed-level residuals. Independent verification of the descriptive calculations and reproduction of model training therefore require different evidence.

## Ethics statement

Average error can obscure rare peaks. Operational use in transformer monitoring would require checks on large misses, sensor outages and changes in load patterns. No deployment decision follows from this benchmark.

## Writing assistance

A language model assisted with drafting, source comparison, numerical aggregation and preparation of the analysis code.

## References

- Si-An Chen, Chun-Liang Li, Nate Yoder, Sercan O. Arik, and Tomas Pfister. [TSMixer: An All-MLP Architecture for Time Series Forecasting](https://arxiv.org/abs/2303.06053). arXiv:2303.06053, 2023.
- Ronald R. Coifman and M. Victor Wickerhauser. [Entropy-Based Algorithms for Best Basis Selection](https://doi.org/10.1109/18.119732). IEEE Transactions on Information Theory, 1992.
- Ingrid Daubechies and Wim Sweldens. [Factoring Wavelet Transforms into Lifting Steps](https://doi.org/10.1007/BF02476026). Journal of Fourier Analysis and Applications, 1998.
- Gaetan Frusque and Olga Fink. [Learnable Wavelet Packet Transform for Data-Adapted Spectrograms](https://arxiv.org/abs/2201.11069). ICASSP, 2022a.
- Gaetan Frusque and Olga Fink. [Robust Time Series Denoising with Learnable Wavelet Packet Transform](https://arxiv.org/abs/2206.06126). arXiv:2206.06126, 2022b.
- Shengsheng Lin, Weiwei Lin, Xinyi Hu, Wentai Wu, Ruichao Mo, and Haocheng Zhong. [CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns](https://arxiv.org/abs/2409.18479). NeurIPS, 2024.
- Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma, and Mingsheng Long. [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625). ICLR, 2024.
- Stéphane G. Mallat. [A Theory for Multiresolution Signal Decomposition: The Wavelet Representation](https://doi.org/10.1109/34.192463). IEEE Transactions on Pattern Analysis and Machine Intelligence, 1989.
- Gabriel Michau, Gaetan Frusque, and Olga Fink. [Fully Learnable Deep Wavelet Transform for Unsupervised Monitoring of High-Frequency Time Series](https://doi.org/10.1073/pnas.2106598119). PNAS, 2022.
- Md Mahmuddun Nabi Murad, Mehmet Aktukmak, and Yasin Yilmaz. [WPMixer: Efficient Multi-Resolution Mixing for Long-Term Time Series Forecasting](https://arxiv.org/abs/2412.17176v1). arXiv:2412.17176v1, 2024.
- Yuqi Nie, Nam H. Nguyen, Phanwadee Sinthong, and Jayant Kalagnanam. [A Time Series Is Worth 64 Words: Long-Term Forecasting with Transformers](https://arxiv.org/abs/2211.14730). ICLR, 2023.
- Lena Sasal, Tanujit Chakraborty, and Abdenour Hadid. [W-Transformers: A Wavelet-Based Transformer Framework for Univariate Time Series Forecasting](https://arxiv.org/abs/2209.03945). arXiv:2209.03945, 2022.
- Shiyu Wang, Haixu Wu, Xiaoming Shi, Tengge Hu, Huakun Luo, Lintao Ma, James Y. Zhang, and Jun Zhou. [TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting](https://arxiv.org/abs/2405.14616). ICLR, 2024.
- Xiaojian Wang, Chaoli Zhang, Zhonglong Zheng, and Yunliang Jiang. [WDformer: A Wavelet-Based Differential Transformer Model for Time Series Forecasting](https://arxiv.org/abs/2509.25231). arXiv:2509.25231, 2025.
- Haixu Wu, Jiehui Xu, Jianmin Wang, and Mingsheng Long. [Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting](https://arxiv.org/abs/2106.13008). NeurIPS, 2021.
- Haixu Wu, Tengge Hu, Yong Liu, Hang Zhou, Jianmin Wang, and Mingsheng Long. [TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis](https://arxiv.org/abs/2210.02186). ICLR, 2023.
- Ailing Zeng, Muxi Chen, Lei Zhang, and Qiang Xu. [Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504). AAAI, 2023.
- Zichi Zhang, Tuan Dung Pham, Yimeng An, Ngoc Phu Doan, Majed Alsharari, Viet-Hung Tran, Anh-Tuan Hoang, Hans Vandierendonck, and Son T. Mai. [WaveletMixer: A Multi-Resolution Wavelets Based MLP-Mixer for Multivariate Long-Term Time Series Forecasting](https://doi.org/10.1609/aaai.v39i21.34434). AAAI, 2025.
- Haoyi Zhou, Shanghang Zhang, Jieqi Peng, Shuai Zhang, Jianxin Li, Hui Xiong, and Wancai Zhang. [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/abs/2012.07436). AAAI, 2021.
- Tian Zhou, Ziqing Ma, Qingsong Wen, Xue Wang, Liang Sun, and Rong Jin. [FEDformer: Frequency Enhanced Decomposed Transformer for Long-Term Series Forecasting](https://arxiv.org/abs/2201.12740). ICML, 2022.

## Appendix A. Reversibility, conditioning and forecast error

### A lifting pair as a change of coordinates

For finite even and odd vectors, the forward steps map $(e,o)$ to $(e,d)$ and then to $(a,d)$. For linear operators with compatible shapes, the combined matrix is

$$
 \begin{pmatrix}I&U\\0&I\end{pmatrix}
 \begin{pmatrix}I&0\\-P&I\end{pmatrix}
 =
 \begin{pmatrix}I-UP&U\\-P&I\end{pmatrix}.
$$

Each triangular factor has unit determinant. Inverting the factors in reverse order recovers $e=a-Ud$ and $o=d+Pe$. The same substitution works for nonlinear operators because each subtracted quantity is evaluated at an available input. At boundaries, the extension rule must agree between the forward and inverse operations. Cropping, quantizing or thresholding a detail sequence may remove information needed for inversion.

A concrete example is the unnormalized Haar construction $P(e)=e$, $U(d)=d/2$. Then $a=(e+o)/2$ and $d=o-e$. For $e=4$ and $o=10$ we obtain $a=7$, $d=6$. Subtracting half the detail recovers 4, and adding the detail recovers 10. The normalized Haar coefficients used for energy calculations below differ by scale factors. This example illustrates the algebra without specifying the learned filters.

### Why exact recovery need not yield stable prediction

Suppose forecast coefficients have perturbations $\delta a,\delta d$ and the update and prediction operations have Lipschitz constants $K_U,K_P$. Applying the triangle inequality at each inverse step yields

$$
 \|\delta e\|\leq\|\delta a\|+K_U\|\delta d\|,\qquad
 \|\delta o\|\leq K_P\|\delta a\|+(1+K_PK_U)\|\delta d\|.
$$

For example, a linear update $U(d)=b d$ can amplify a unit detail error by $|b|$ in the reconstructed even sample while the round trip remains exact. Parameter sharing limits the number of free coefficients but places no general bound on their magnitudes. For an orthonormal transform, squared error is preserved when both targets and predictions are represented in the same fixed basis. A general lifting map lacks this guarantee. Evaluating the final signal therefore avoids implicit weighting by a learned coordinate system.

### Energy and predictable variation

Consider future observations $y_{t+1}=s_t+\epsilon_{t+1}$ where $s_t$ is known from the history and the noise is independent with zero mean. Let $\operatorname{Var}(s_t)=1$ and $\operatorname{Var}(\epsilon_{t+1})=99$. If both components have zero mean, the signal accounts for only one percent of the target energy. Nevertheless the optimal squared-error forecast is exactly $s_t$. The expected MSE of predicting zero is 100, whereas that of predicting $s_t$ is 99. A representation optimized to retain the largest-energy component can retain all the unpredictable variation and lose the entire forecastable component.

This distinction matters for qualitative reconstructions. A coarse reconstruction can follow the observed envelope closely without preserving an event that anticipates a future change. A test of forecasting relevance would keep the trained predictor fixed, remove one band at a time and compare future errors at the same origins. Such a test should include a control for the distribution shift created by masking.

## Appendix B. Horizon weighting and evaluation units

### What each training position contributes

Assume a common set of origins and a uniform draw from the four horizon lengths. For a given lead $j$, let $w_j$ be the coefficient of its channel-averaged squared error when the four losses are averaged. If predictions differ by requested horizon, $w_j$ describes total supervision allocated to that lead, rather than the coefficient of one common residual. Then

$$
 w_j=\frac14\sum_{H\in\mathcal H}\frac{\mathbf{1}\{j\le H\}}{H},
 \qquad \sum_{j=1}^{720} w_j=1 .
$$

**Table 5.** Illustrative weighting for uniform horizon draws and separate means. Relative weight divides each $w_j$ by $w_{720}$. These values follow from the loss definition under the stated assumptions.

| Leads | Horizon tasks | Relative weight per step | Total mass (%) |
|---|---|---|---|
| 1–96 | 4 | 14.393 | 47.98 |
| 97–192 | 3 | 6.893 | 22.98 |
| 193–336 | 2 | 3.143 | 15.71 |
| 337–720 | 1 | 1.000 | 13.33 |

This difference arises before applying any explicit forecast-distance weighting. If a weighting profile $v_{j,H}$ is introduced, its effective contribution is $\sum_{H\ge j}\pi_H (v_{j,H}/\sum_{k=1}^H v_{k,H})$. The effect of a loss function thus depends on how horizon tasks are sampled. A schedule emphasizing long horizons will partially offset the overlap of shorter targets.

### Origin sets and consistency

A series of length $T$ supplies $T-L-H+1$ contiguous windows if both input and target must fit inside it. With a 360-day training prefix and no stride greater than one, ETTh gives 8,041 possible windows at 96 steps and 7,417 at 720. ETTm gives 32,449 and 31,825. A common-origin comparison restricts every horizon to the 720-step origin set. A horizon-specific comparison can use the extra recent examples. The totals here are counts of possible windows, independent of any training sampler.

One way to check consistency at an origin $t$ is to compare two independently requested horizons with $H<K$:

$$
 D_{H,K}(t)=\frac{1}{HC}\sum_{j=1}^{H}\sum_c
 \left|\widehat Y_{t,H}[j,c]-\widehat Y_{t,K}[j,c]\right|.
$$

An architecture that slices all forecasts from one common output will have $D=0$ identically. Parameter sharing alone need not have this property. Reporting this diagnostic with error by lead would distinguish a disagreement between forecasts from an error relative to the target.

### Precision and aggregation

For each metric we compute $B=\sum_{d,H}b_{d,H}/16$ using published rows and compare with $M$, the mean of the four displayed three-seed dataset scores. The relative decrease is $100(B-M)/B$. For ETTh1, the WPMixer reference MSE is $(.347+.381+.382+.405)/4=.37875$. The four rounded ClockLift rows give .310005 and .356385 when averaged, differing from the recorded .31000 and .35638 by five millionths. Using .310005 yields a 2.284% decrease, whereas using .31000 yields 2.285%. The last digit of a reported percentage is sensitive to rounding. Reference rows are printed to three decimals. Additional digits on their means describe arithmetic precision only.

## Appendix C. Calendar-lag and wavelet diagnostics

For each channel we center using its full 360-day prefix mean $\bar x$. The fraction of centered energy captured by first-level orthonormal Haar details is

$$
 R_{\rm detail}=
 \frac{\sum_{k=0}^{N/2-1}(x_{2k+1}-x_{2k})^2/2}{\sum_{s=0}^{N-1}(x_s-\bar x)^2}.
$$

We use non-overlapping pairs beginning at the first row. A shift of one sample can change this statistic. The duration of a pair also differs between ETTh and ETTm. It is a description of the inputs, independent of any learned filter.

[**Figure 3 in the PDF**](clocklift.pdf) — Mean channel correlation on a common set of target days. Dashed verticals mark successive weeks. ETTm2 starts with stronger one-day persistence but decays faster. The seven-day value alone cannot distinguish a weekly cycle from this broad decay.

**Effect of the source.**
In source 1 the ETTm1 load channel LUFL has a positive local weekly contrast of 0.0393. In source 2, ETTm2 HUFL has a contrast of 0.0188 and MULL has a contrast of $-0.0220$. Their contributions nearly cancel in the channel mean. A small mean therefore does not rule out a useful weekday feature for an individual channel. Temperature is a separate example. Its one-week correlation exceeds 0.82 in all four datasets, but that alone does not identify a weekly peak.

**Effect of the sampling rate.**
Changing from hourly to quarter-hourly samples reduces the mean finest-detail fraction from 2.73% to 1.19% for source 1 and from 2.30% to 0.77% for source 2. Meanwhile, within each source the seven-day correlation changes by less than 0.003. A representation spanning a fixed number of adjacent observations thus faces a different local signal at each resolution, even though day-scale persistence remains similar. Comparing filters in cycles per sample would obscure this distinction. Frequency response should also be expressed in cycles per day.

**Scope.**
All four files come from the public [ETT-small collection](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small). The diagnostic takes the first 8,640 or 34,560 rows. Each correlation uses $339q$ paired values with the same terminal window for every lag. The accompanying calculation reports all lags from one through 21 days. Since the sample pairs overlap, the correlations are descriptive. There is no independence assumption or associated significance test.

### Channel-level results

**Table 6.** Pearson correlations at selected day lags and first-level Haar detail energy. $B_7$ is calculated before rounding the correlations. The final column reports $100R_{\rm detail}$. The first six variables are load measurements and OT is oil temperature.

| Series | Field | Day 1 | 6 | 7 | 8 | 14 | 21 | $B_7$ | Detail (%) |
|---|---|---|---|---|---|---|---|---|---|
| ETTh1 | HUFL | 0.801 | 0.716 | 0.701 | 0.673 | 0.661 | 0.663 | 0.0068 | 3.570  |
| ETTh1 | HULL | 0.843 | 0.758 | 0.746 | 0.728 | 0.661 | 0.589 | 0.0035 | 3.005  |
| ETTh1 | MUFL | 0.807 | 0.736 | 0.719 | 0.696 | 0.684 | 0.689 | 0.0027 | 3.635  |
| ETTh1 | MULL | 0.869 | 0.803 | 0.789 | 0.773 | 0.718 | 0.641 | 0.0005 | 3.072  |
| ETTh1 | LUFL | 0.348 | 0.369 | 0.377 | 0.303 | 0.279 | 0.291 | 0.0413 | 4.104  |
| ETTh1 | LULL | 0.815 | 0.580 | 0.566 | 0.536 | 0.382 | 0.238 | 0.0079 | 1.389  |
| ETTh1 | OT | 0.923 | 0.838 | 0.845 | 0.838 | 0.840 | 0.787 | 0.0075 | 0.322  |
| ETTh2 | HUFL | 0.715 | 0.464 | 0.447 | 0.392 | 0.306 | 0.302 | 0.0184 | 2.602  |
| ETTh2 | HULL | 0.648 | 0.381 | 0.379 | 0.371 | 0.319 | 0.340 | 0.0032 | 4.564  |
| ETTh2 | MUFL | 0.940 | 0.787 | 0.768 | 0.748 | 0.589 | 0.412 | 0.0002 | 0.706  |
| ETTh2 | MULL | 0.612 | 0.193 | 0.178 | 0.204 | 0.184 | 0.222 | -0.0210 | 6.564  |
| ETTh2 | LUFL | 0.931 | 0.792 | 0.764 | 0.738 | 0.707 | 0.656 | -0.0008 | 1.148  |
| ETTh2 | LULL | 0.963 | 0.797 | 0.765 | 0.734 | 0.554 | 0.358 | $-0.00002$ | 0.192  |
| ETTh2 | OT | 0.930 | 0.825 | 0.820 | 0.811 | 0.813 | 0.788 | 0.0024 | 0.325  |
| ETTm1 | HUFL | 0.799 | 0.714 | 0.700 | 0.672 | 0.662 | 0.659 | 0.0074 | 1.156  |
| ETTm1 | HULL | 0.842 | 0.757 | 0.748 | 0.728 | 0.662 | 0.587 | 0.0053 | 1.684  |
| ETTm1 | MUFL | 0.806 | 0.732 | 0.716 | 0.693 | 0.683 | 0.683 | 0.0033 | 1.157  |
| ETTm1 | MULL | 0.869 | 0.804 | 0.792 | 0.775 | 0.722 | 0.641 | 0.0022 | 1.597  |
| ETTm1 | LUFL | 0.325 | 0.360 | 0.365 | 0.292 | 0.268 | 0.280 | 0.0393 | 1.877  |
| ETTm1 | LULL | 0.810 | 0.578 | 0.563 | 0.533 | 0.377 | 0.238 | 0.0081 | 0.805  |
| ETTm1 | OT | 0.922 | 0.837 | 0.845 | 0.838 | 0.839 | 0.788 | 0.0074 | 0.079  |
| ETTm2 | HUFL | 0.719 | 0.467 | 0.450 | 0.396 | 0.309 | 0.305 | 0.0188 | 0.950  |
| ETTm2 | HULL | 0.651 | 0.384 | 0.381 | 0.374 | 0.321 | 0.339 | 0.0024 | 1.519  |
| ETTm2 | MUFL | 0.940 | 0.787 | 0.767 | 0.748 | 0.589 | 0.412 | 0.0001 | 0.244  |
| ETTm2 | MULL | 0.616 | 0.196 | 0.179 | 0.206 | 0.186 | 0.219 | -0.0220 | 1.954  |
| ETTm2 | LUFL | 0.931 | 0.791 | 0.763 | 0.737 | 0.706 | 0.655 | -0.0007 | 0.604  |
| ETTm2 | LULL | 0.963 | 0.796 | 0.765 | 0.734 | 0.554 | 0.358 | 0.0001 | 0.068  |
| ETTm2 | OT | 0.930 | 0.825 | 0.821 | 0.812 | 0.814 | 0.788 | 0.0025 | 0.038  |

**Interpreting differences between channels.**
For ETTm2, OT has a first-level detail fraction below 0.04%, while MULL is near 1.95%. A single transform must serve both a very smooth sensor and a more variable channel. The number of trainable lifting parameters makes sharing inexpensive, but the dispersion in this table suggests a useful control. One could match the predictor size and compare global sharing with a small number of groups formed from training-only channel statistics. A grouping selected from test errors would compromise that comparison.

**Distinguishing recurrence from drift.**
A local maximum at seven days is stronger evidence of a weekly effect than a large correlation at seven days considered alone. The contrast in this table measures departure from the line through days six and eight. To investigate drift, an additional analysis could subtract a rolling level estimated from past observations, repeat the lag calculation and evaluate errors separately before and after sustained load changes. This would test whether level tracking or recurring shape explains the predictive signal.

## Appendix D. Published results at each horizon

We list the multivariate task entries behind the main comparison. The source of each column is fixed across the rows. A 512-step input covers substantially less time on ETTm than the ClockLift context. These rows cannot be paired with unreported ClockLift task scores. The companion file also includes the two remaining 96-step columns for DLinear and Autoformer.

**Table 7.** WPMixer, TimeMixer and TSMixer from source W, Table 2. Supervised PatchTST/64 from source P, Table 3. WPMixer and PatchTST/64 both receive 512 samples. Each cell gives MSE/MAE.

| Dataset | $H$ | WPMixer | TimeMixer | TSMixer | PatchTST/64 |
|---|---|---|---|---|---|
| ETTh1 | 96 | .347/.383 | .361/.390 | .361/.392 | .370/.400  |
|  | 192 | .381/.408 | .409/.414 | .404/.418 | .413/.429  |
|  | 336 | .382/.412 | .430/.429 | .420/.431 | .422/.440  |
|  | 720 | .405/.432 | .445/.460 | .463/.472 | .447/.468  |
| ETTh2 | 96 | .253/.328 | .271/.330 | .274/.341 | .274/.337  |
|  | 192 | .303/.364 | .317/.402 | .339/.385 | .341/.382  |
|  | 336 | .305/.371 | .332/.396 | .361/.406 | .329/.384  |
|  | 720 | .373/.417 | .342/.408 | .445/.470 | .379/.422  |
| ETTm1 | 96 | .275/.333 | .291/.340 | .285/.339 | .293/.346  |
|  | 192 | .319/.362 | .327/.365 | .327/.365 | .333/.370  |
|  | 336 | .347/.384 | .360/.381 | .356/.382 | .369/.392  |
|  | 720 | .403/.414 | .415/.417 | .419/.414 | .416/.420  |
| ETTm2 | 96 | .159/.246 | .164/.254 | .163/.252 | .166/.256  |
|  | 192 | .214/.286 | .223/.295 | .216/.290 | .223/.296  |
|  | 336 | .266/.322 | .279/.330 | .268/.324 | .274/.329  |
|  | 720 | .344/.374 | .359/.383 | .420/.422 | .362/.385  |

**Table 8.** Source P, Table 3. PatchTST/42 and DLinear use 336 steps. FEDformer and Autoformer are the results selected in that study across candidate context lengths. Each cell gives MSE/MAE.

| Dataset | $H$ | PatchTST/42 | DLinear | FEDformer | Autoformer |
|---|---|---|---|---|---|
| ETTh1 | 96 | .375/.399 | .375/.399 | .376/.415 | .435/.446  |
|  | 192 | .414/.421 | .405/.416 | .423/.446 | .456/.457  |
|  | 336 | .431/.436 | .439/.443 | .444/.462 | .486/.487  |
|  | 720 | .449/.466 | .472/.490 | .469/.492 | .515/.517  |
| ETTh2 | 96 | .274/.336 | .289/.353 | .332/.374 | .332/.368  |
|  | 192 | .339/.379 | .383/.418 | .407/.446 | .426/.434  |
|  | 336 | .331/.380 | .448/.465 | .400/.447 | .477/.479  |
|  | 720 | .379/.422 | .605/.551 | .412/.469 | .453/.490  |
| ETTm1 | 96 | .290/.342 | .299/.343 | .326/.390 | .510/.492  |
|  | 192 | .332/.369 | .335/.365 | .365/.415 | .514/.495  |
|  | 336 | .366/.392 | .369/.386 | .392/.425 | .510/.492  |
|  | 720 | .420/.424 | .425/.421 | .446/.458 | .527/.493  |
| ETTm2 | 96 | .165/.255 | .167/.260 | .180/.271 | .205/.293  |
|  | 192 | .220/.292 | .224/.303 | .252/.318 | .278/.336  |
|  | 336 | .278/.329 | .281/.342 | .324/.364 | .343/.379  |
|  | 720 | .367/.385 | .397/.421 | .410/.420 | .414/.419  |

### Fixed 96-step input

**Table 9.** iTransformer, PatchTST, TimesNet and FEDformer from source I, Table 10. WDformer from source D, Table 2. Both sources specify 96 input observations. Each cell gives MSE/MAE.

| Dataset | $H$ | iTransformer | PatchTST | TimesNet | FEDformer | WDformer |
|---|---|---|---|---|---|---|
| ETTh1 | 96 | .386/.405 | .414/.419 | .384/.402 | .376/.419 | .391/.409  |
|  | 192 | .441/.436 | .460/.445 | .436/.429 | .420/.448 | .445/.438  |
|  | 336 | .487/.458 | .501/.466 | .491/.469 | .459/.465 | .491/.466  |
|  | 720 | .503/.491 | .500/.488 | .521/.500 | .506/.507 | .514/.496  |
| ETTh2 | 96 | .297/.349 | .302/.348 | .340/.374 | .358/.397 | .302/.349  |
|  | 192 | .380/.400 | .388/.400 | .402/.414 | .429/.439 | .382/.402  |
|  | 336 | .428/.432 | .426/.433 | .452/.452 | .496/.487 | .425/.432  |
|  | 720 | .427/.445 | .431/.446 | .462/.468 | .463/.474 | .433/.446  |
| ETTm1 | 96 | .334/.368 | .329/.367 | .338/.375 | .379/.419 | .339/.373  |
|  | 192 | .377/.391 | .367/.385 | .374/.387 | .426/.441 | .384/.399  |
|  | 336 | .426/.420 | .399/.410 | .410/.411 | .445/.459 | .422/.423  |
|  | 720 | .491/.459 | .454/.439 | .478/.450 | .543/.490 | .489/.461  |
| ETTm2 | 96 | .180/.264 | .175/.259 | .187/.267 | .203/.287 | .181/.263  |
|  | 192 | .250/.309 | .241/.302 | .249/.309 | .269/.328 | .247/.305  |
|  | 336 | .311/.348 | .305/.343 | .321/.351 | .325/.366 | .314/.350  |
|  | 720 | .412/.407 | .402/.400 | .408/.403 | .421/.415 | .417/.408  |

### How the horizon changes the comparison

The next table averages over the four datasets at each length. It answers a different question from the dataset averages in the main text. Each row now mixes two physical forecast durations. For example, the 720-step column combines 30 days and 7.5 days.

**Table 10.** Across-dataset MSE/MAE by forecast length. A row is computed from a single source.

| Model | Source | 96 | 192 | 336 | 720 |
|---|---|---|---|---|---|
| WPMixer | W | .2585/.3225 | .3043/.3550 | .3250/.3723 | .3813/.4093  |
| TimeMixer | W | .2718/.3285 | .3190/.3690 | .3503/.3840 | .3903/.4170  |
| TSMixer | W | .2708/.3310 | .3215/.3645 | .3513/.3858 | .4368/.4445  |
| PatchTST/64 | P | .2758/.3348 | .3275/.3693 | .3485/.3863 | .4010/.4238  |
| PatchTST/42 | P | .2760/.3330 | .3263/.3653 | .3515/.3843 | .4038/.4243  |
| DLinear | P | .2825/.3388 | .3368/.3755 | .3843/.4090 | .4748/.4708  |
| FEDformer | P | .3035/.3625 | .3618/.4063 | .3900/.4245 | .4343/.4598  |
| Autoformer | P | .3705/.3998 | .4185/.4305 | .4540/.4593 | .4773/.4798  |
| iTransformer | I | .2993/.3465 | .3620/.3840 | .4130/.4145 | .4583/.4505  |
| PatchTST | I | .3050/.3483 | .3640/.3830 | .4078/.4130 | .4468/.4433  |
| TimesNet | I | .3123/.3545 | .3653/.3848 | .4185/.4208 | .4673/.4553  |
| DLinear | I | .3143/.3628 | .3945/.4148 | .4643/.4600 | .5945/.5370  |
| FEDformer | I | .3290/.3805 | .3860/.4140 | .4313/.4443 | .4833/.4715  |
| Autoformer | I | .3888/.4153 | .4475/.4425 | .4908/.4728 | .5333/.5040  |
| WDformer | D | .3033/.3485 | .3645/.3860 | .4130/.4178 | .4633/.4528  |

WPMixer's average MSE rises from 0.25850 to 0.38125 across this range. DLinear in source P rises from 0.28250 to 0.47475. A single dataset can drive part of that separation. For ETTh2 at 720, DLinear records 0.605 compared with 0.373 for WPMixer. At the same horizon on ETTm1 the difference is only 0.022. This variation is why per-task observations and pooled means serve complementary purposes.
