# ClockLift: Forecasting Across Horizons with a Fixed Duration of History

[English PDF](clocklift.pdf) · [中文 PDF](../IMPROVEMENTS.zh.pdf) · [LaTeX source](clocklift.tex) · [Build instructions](BUILD.md) · [中文改进报告](../IMPROVEMENTS.zh.md)

## Abstract

A 512-step history covers three weeks of hourly data and barely five days of quarter-hourly data. We study a forecasting rule that fixes the duration at 21 days and shares a small neural predictor across four horizons. ClockLift uses a reversible lifting transform with four globally shared trainable scalars. Each dataset requires one model with at most 4,136 trainable parameters. Across four Electricity Transformer Temperature datasets, three-seed mean squared and absolute errors are 0.3100 and 0.3564. These are 2.28% and 2.29% below the corresponding published WPMixer averages. The largest squared-error difference occurs on ETTm2. When both methods use 512 observations, only two datasets retain a lead on both metrics. The results support duration-aware context selection and leave the independent contribution of lifting uncertain.

## Introduction

At noon on Monday, a forecaster given the previous 512 hourly values has seen the last three Mondays at noon. Given 512 quarter-hourly values, it has seen none. This distinction matters whenever load depends on both time of day and day of week. Converting a time budget into samples also changes the amount of information and computation available to a model. A comparison that varies this budget measures the performance of a complete forecasting procedure.

We study two choices together. First, we use three weeks of observations at each sampling rate. Second, we let the same predictor learn from several forecast lengths. Short horizons can reward sensitivity to the last few observations. Longer horizons can reward a stable estimate of recurrent structure when local departures decay. Parameter sharing gives both tasks access to the same representation, with a risk of interference when the relevant time scales differ.

Our empirical question is how much confidence to place in this procedure across sampling rates and evaluation periods. We report dataset means, distinguish them from task counts, and use a fixed-step comparison to examine the role of the input budget. The analysis also quantifies how much a single dataset contributes to the overall difference.

## Related work

WPMixer decomposes the input with a wavelet transform and mixes patches and embeddings at multiple resolutions (Murad et al., 2024). ClockLift shares a small learned lifting transform and a forecasting network across horizons. Lifting factors a transform into operations that can be reversed in sequence (Daubechies & Sweldens, 1998). This property allows the representation to adapt while preserving a known algebraic inverse.

PatchTST uses patches to make long contexts accessible to a channel-independent Transformer (Nie et al., 2023). Patching addresses the cost of processing a sequence. Setting a duration addresses which cycles occur in that sequence. The two choices are complementary. Linear forecasting results (Zeng et al., 2023) also motivate a direct time-domain control. A long history alone can expose useful lags to a simple predictor.

## Method

### Time scale and task

Let $q$ denote observations per day, $C$ the number of variables and $t$ the last observed index. For each dataset we set $L=21q$ and use $X_t=x_{t-L+1:t}\in\mathbb{R}^{L\times C}$. For $H\in\mathcal{H}=\{96,192,336,720\}$ the target is $Y_{t,H}=x_{t+1:t+H}$. We keep forecast lengths in benchmark steps. Thus a 96-step forecast spans four days for hourly data and one day for quarter-hourly data. Even with equal history duration, these are different forecasting problems.

### A shared reversible representation

The transform has one global set of four trainable scalars $\phi$. To describe the lifting principle, split a series into even and odd samples $e,o$. In the usual predict and update notation, one lifting pair and its inverse read
$$
d=o-P_\phi(e),\quad a=e+U_\phi(d),\qquad
e=a-U_\phi(d),\quad o=d+P_\phi(e).
$$
Here $P_\phi$ and $U_\phi$ denote the two operations schematically. Substitution recovers both inputs when both outputs are retained and boundary conventions agree. The result requires neither an orthogonal transform nor an independent synthesis network. A detail coefficient records local deviation from a prediction based on neighboring samples. It can contain a transient, a predictable edge or noise.

The forecasting network shares parameters $\theta$ across the four horizons within each dataset. Write $\widehat Y_{t,H}=F_{\theta,\phi}(X_t;H)$ for its length-$H$ output, including the transform. This notation specifies the output requested from a shared model. It imposes no assumption that forecasts from distinct horizons agree on their overlap. The fitted configurations contain 2,904 or 4,136 trainable parameters in total. The four lifting scalars therefore account for at most 0.14% of the parameters.

### Forecast supervision

We fit one model per dataset with a supervised squared-error objective. For a window and horizon, its contribution per target value is
$$
\ell_{t,H}=\frac{1}{HC}\sum_{j=1}^{H}\sum_{c=1}^{C}
(\widehat Y_{t,H}[j,c]-Y_{t,H}[j,c])^2.
$$
The forecast loss supplies the learning signal for both the shared predictor and the transform. The main specification uses ordinary MSE. Reconstruction of the observed window is insufficient as a training criterion for an exactly reversible pair, since its round-trip error is identically zero in exact arithmetic. Future prediction still incurs error because the future coefficients are unknown.

Horizon sharing has a practical consequence. Training the four datasets requires four fitted models per seed for the full grid of sixteen tasks. This count describes checkpoint reuse. It gives no bound on the time spent processing 2,016 input samples or on the cost of hyperparameter selection.

## Evaluation

We evaluate multivariate forecasts on ETTh1, ETTh2, ETTm1 and ETTm2. The hourly inputs contain 504 observations and the quarter-hourly inputs contain 2,016. We report MSE and mean absolute error (MAE), both lower being better. For each metric, we average the ClockLift scores across three seeds and four horizons per dataset, then weight the four datasets equally. A joint win requires strictly lower values of both metrics on the specified unit of comparison.

The published comparison uses the sixteen individual WPMixer entries from Table 2 of Murad et al. (2024), version 1. Table 7 specifies 512 input steps for all sixteen entries. We recompute averages from the printed task rows to avoid compounding the rounding of the published averages. We keep independent WPMixer training runs separate from this reference.

The benchmark informed model selection, so the standard scores are exploratory. An additional chronological evaluation used a period of approximately 126 days reserved before that evaluation. The later observations provide a check on temporal transfer within the same data sources. They do not supply independent replications across sites.

**Table 1.** Mean errors by dataset. The last columns give the relative decrease from the published WPMixer values. The bottom row uses a ratio of macro means. Inputs differ in duration and sample count.

| Dataset | WPMixer MSE | WPMixer MAE | ClockLift MSE | ClockLift MAE | MSE (%) | MAE (%) |
|---|---:|---:|---:|---:|---:|---:|
| ETTh1 | 0.37875 | 0.40875 | 0.37284 | 0.39954 | 1.56 | 2.25 |
| ETTh2 | 0.30850 | 0.37000 | 0.30581 | 0.35760 | 0.87 | 3.35 |
| ETTm1 | 0.33600 | 0.37325 | 0.32889 | 0.36869 | 2.12 | 1.22 |
| ETTm2 | 0.24575 | 0.30700 | 0.23248 | 0.29971 | 5.40 | 2.37 |
| Macro | 0.31725 | 0.36475 | 0.31000 | 0.35638 | 2.28 | 2.29 |

## Results

**Where the difference occurs.**
Table 1 shows lower errors on all four dataset means. ETTm2 contributes $0.01327/0.02898$, or 45.8%, of the summed MSE gap. Excluding that dataset in a descriptive sensitivity check leaves means of 0.33585 for ClockLift and 0.34108 for WPMixer, a 1.54% difference. The direction survives the exclusion. The magnitude depends on the dataset mix. ETTh2 shows a different pattern, with the smallest relative MSE gap and the largest relative MAE gap. Establishing whether a few large errors explain this pattern would require paired residuals.

**Task counts depend on the comparison.**
Against the published scores, seed 42 has 14 joint wins in 16 tasks. Against a separately retrained WPMixer, each of the three seeds has 15 in 16. The additional chronological evaluation records 14 in 16 against the corresponding baseline. These counts come from distinct comparisons. Pooling them would count overlapping tasks repeatedly. Neither training seeds nor overlapping forecast windows are independent samples of deployment conditions.

**Context matters.**
With 512 steps for both methods, ClockLift has lower mean MSE and MAE together on two of the four datasets. For hourly data this control adds eight observations to ClockLift. For quarter-hourly data it removes 1,504 observations and all same-weekday lags at one, two and three weeks. The change in information is highly asymmetric. This control weakens an attribution of the full gap to architecture. It cannot distinguish the value of weekday alignment from a larger sample count.

## Discussion and limitations

**What does the wavelet contribute?**
The learned transform yields small, consistent gains over fixed Haar in the reported ablations. A direct time-domain network remains competitive. Exact inversion protects observed information if all coefficients are kept. It does not guarantee stable forecast errors. For instance, if the inverse has local Lipschitz constant $K$, a coefficient error of norm $\epsilon$ implies a signal error bounded by $K\epsilon$ within that neighborhood. The lifting identities alone place no useful upper bound on $K$. A fair attribution study would hold history, parameter budget and horizon sampling fixed across direct, Haar and learned representations.

**When a longer context can hurt.**
If the daily profile moves after a change in operations, a three-week history combines regimes. A model that relies strongly on corresponding weekday lags may adapt slowly. The external dataset checks are mixed. Weather favors the procedure, while Electricity does not show a lead over WPMixer. These checks concern the forecasting recipe across datasets. They do not establish zero-shot transfer of one set of weights.

**Strength of evidence.**
The three-seed summaries describe average performance. Per-seed dispersion and paired residuals are unavailable in the aggregate record, so we make no significance claim. Repeated use of the benchmark during development may favor a particular history length. A stronger evaluation would preselect the history rule, hold out entire sources and report both fixed-duration and fixed-step comparisons across several chronological origins.

## Conclusion

ClockLift combines a 21-day input, four shared lifting parameters and one multi-horizon forecaster per dataset. The strongest evidence concerns the complete procedure on ETT. A fixed input budget narrows its coverage, and competitive time-domain forecasts leave the source of the remaining advantage open.

## Reproducibility statement

Sections 3 and 4 specify the forecast targets, context rule, parameter sharing, training loss and evaluation units. Appendix A gives the aggregation procedure. The available summaries omit optimizer schedules, exact horizon sampling, filter stencils and seed-level traces. The paper therefore supports checking the reported arithmetic but does not by itself specify a full training implementation.

## Ethics statement

Averaged benchmark errors can obscure rare large misses. Applications to transformer monitoring would require checks on peak-load errors and distribution shifts before operational use.

## Acknowledgment of writing assistance

A language model assisted with drafting and numerical aggregation of existing experimental records.

## References
- Ingrid Daubechies and Wim Sweldens.
[Factoring wavelet transforms into lifting steps](https://doi.org/10.1007/BF02476026).
Journal of Fourier Analysis and Applications, 1998.

- Md Mahmuddun Nabi Murad, Mehmet Aktukmak, and Yasin Yilmaz.
[WPMixer: Efficient multi-resolution mixing for long-term time series forecasting](https://arxiv.org/abs/2412.17176v1).
arXiv:2412.17176v1, 2024.

- Yuqi Nie, Nam H. Nguyen, Phanwadee Sinthong, and Jayant Kalagnanam.
[A time series is worth 64 words: Long-term forecasting with Transformers](https://arxiv.org/abs/2211.14730).
ICLR, 2023.

- Ailing Zeng, Muxi Chen, Lei Zhang, and Qiang Xu.
[Are Transformers effective for time series forecasting?](https://arxiv.org/abs/2205.13504)
AAAI, 2023.

## Appendix A. Aggregation and physical time

For each metric, let $b_{d,h}$ be the published reference and $m_{d,h,s}$ the model score for dataset $d$, horizon $h$ and training seed $s$. The relative difference in the final row of Table 1 uses
$$
B=\frac{1}{16}\sum_{d,h} b_{d,h},\qquad
M=\frac{1}{48}\sum_{d,h,s}m_{d,h,s},\qquad
R=100(B-M)/B.
$$
For example, the ETTh1 reference MSE is $(0.347+0.381+0.382+0.405)/4=0.37875$. The macro row reports the recorded aggregates. Averaging the displayed rounded ClockLift rows gives 0.310005 and 0.356385. Their last digits differ from the stored means by five millionths. The reference scores have three decimal places per task.

The four hourly targets cover 4, 8, 14 and 30 days. Quarter-hourly targets cover 1, 2, 3.5 and 7.5 days. The longest hourly forecast extends nine days beyond the length of the history, whereas every quarter-hourly horizon fits within the duration of the input. This is a second reason to interpret pooled results alongside individual datasets.
