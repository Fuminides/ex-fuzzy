# TabArena at equal time: Ex-Fuzzy and interpretable baselines

Written by `benchmarks/aggregate_equal_time.py`: the 38 classification tasks of TabArena-v0.1 on their OpenML splits, 7,722 units, 600 s of fitting and validation per learner and split on one thread. The protocol is described in `benchmarks/equal_time.py`.

## Performance

ROC AUC is the mean over the 30 binary tasks and log-loss over the 8 multiclass ones; the rank is over all tasks. *Equal time* takes the model with the best validation score within the budget, *tuned* the best of the default and 25 random configurations, whatever their time. The genetic learner spends its equal-time budget on one search with its default configuration, while the others search configurations.

| Method | Mean rank | Best on | ROC AUC | Log-loss | Mean rank, tuned | ROC AUC, tuned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Explainable Boosting Machine | 1.47 | 26 | 0.8353 | 0.3014 | 1.50 | 0.8351 |
| FERL deep | 4.00 | 1 | 0.8175 | 0.3534 | 4.08 | 0.8157 |
| RuleFit | 4.00 | 0 | 0.8216 | 0.3921 | 4.11 | 0.8212 |
| Boosted rules | 4.95 | 5 | 0.8256 | 1.0094 | 4.82 | 0.8252 |
| Logistic regression | 6.26 | 4 | 0.7926 | 0.4041 | 6.13 | 0.7930 |
| Hierarchical shrinkage tree | 6.87 | 1 | 0.7925 | 0.3372 | 7.08 | 0.7909 |
| Decision tree | 7.13 | 0 | 0.8018 | 0.4656 | 6.82 | 0.8010 |
| Mine+Search, additive | 7.53 | 0 | 0.7803 | 0.4042 | 8.32 | 0.7715 |
| Mine+Search, sufficient | 8.39 | 1 | 0.7713 | 0.4170 | 8.45 | 0.7696 |
| FIGS | 8.55 | 0 | 0.7915 | 0.8132 | 8.34 | 0.7925 |
| FERL | 9.42 | 0 | 0.7619 | 0.5004 | 9.79 | 0.7558 |
| RIPPER | 10.79 | 0 | 0.6864 | 0.3852 | 10.92 | 0.6805 |
| Genetic Search Rules | 11.63 | 0 | 0.7165 | 0.6184 | 10.66 | 0.7446 |

## What there is to read

Of the equal-time models. Rules and conditions are medians over the tasks. *Significant rules*: share of a model's rules whose region holds more of their class than chance on the test fold (permutation test, Benjamini-Hochberg at 0.05 within the model). It favours models with few, broad rules: a rule that covers few samples cannot show much. *By significant rules*: share of test samples at least one of them covers. The last three columns compare the models of different splits (`benchmarks/equal_time_stability.py`): the share of samples with the same prediction, and how much the regions of their rules agree, every rule counted once or by the samples it covers. Between splits the data, the seed and the chosen configuration all change.

| Method | Rules | Conditions | Significant rules | By significant rules | Same prediction | Same regions | Same regions, by coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FERL deep | 90 | 438 | 0.39 | 0.80 | 0.940 | 0.168 | 0.333 |
| RuleFit | 72 | 192 | 0.68 | 0.97 | 0.956 | 0.416 | 0.631 |
| Boosted rules | 150 | 394 | 0.52 | 0.97 | 0.948 | 0.333 | 0.553 |
| Hierarchical shrinkage tree | 38 | 189 | 0.32 | 0.72 | 0.931 | 0.274 | 0.615 |
| Decision tree | 21 | 99 | 0.45 | 0.67 | 0.926 | 0.253 | 0.459 |
| Mine+Search, additive | 12 | 25 | 0.87 | 0.82 | 0.913 | 0.329 | 0.458 |
| Mine+Search, sufficient | 10 | 24 | 0.86 | 0.80 | 0.910 | 0.347 | 0.473 |
| FIGS | 20 | 97 | 0.44 | 0.87 | 0.936 | 0.291 | 0.568 |
| FERL | 36 | 84 | 0.60 | 0.84 | 0.936 | 0.299 | 0.484 |
| RIPPER | 14 | 36 | 0.60 | 0.30 | 0.928 | 0.244 | 0.382 |
| Genetic Search Rules | 6 | 15 | 0.55 | 0.72 | 0.854 | 0.183 | 0.304 |

Without a rule form: Explainable Boosting Machine, Logistic regression.

## Notes

- Units that stopped at the hard cap before the 26 configurations were done: Explainable Boosting Machine 45, RuleFit 36, FERL 7.
- Units that have too many fuzzy rules for the permutation test and are left out of the significance columns: FERL deep 26.
- Units that chose a model without rules: FERL deep 2, Mine+Search, additive 7, Mine+Search, sufficient 9.
- Code: 7,380 units at `27242fd`, 342 units at `688e354`.

## Error per task

`1 - ROC AUC` (binary) or log-loss (multiclass), mean over the splits; the best is bold.

| Task | Rows | Features | Classes | Explainable Boosting Machine | FERL deep | RuleFit | Boosted rules | Logistic regression | Hierarchical shrinkage tree | Decision tree | Mine+Search, additive | Mine+Search, sufficient | FIGS | FERL | RIPPER | Genetic Search Rules |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | 748 | 4 | 2 | 0.2567 | 0.2760 | 0.2896 | 0.2829 | **0.2471** | 0.3030 | 0.3033 | 0.3080 | 0.3077 | 0.3062 | 0.2798 | 0.4381 | 0.2995 |
| diabetes | 768 | 8 | 2 | **0.1677** | 0.1881 | 0.1863 | 0.1869 | 0.1713 | 0.2235 | 0.2160 | 0.1917 | 0.2146 | 0.2284 | 0.2138 | 0.3111 | 0.2403 |
| anneal | 898 | 38 | 5 | 0.0900 | 0.1157 | 0.1223 | 1.3820 | 0.1515 | **0.0614** | 0.2830 | 0.3101 | 0.3090 | 0.9182 | 0.4901 | 0.0752 | 0.4673 |
| credit-g | 1,000 | 20 | 2 | **0.2313** | 0.2713 | 0.2468 | 0.2557 | 0.2749 | 0.2857 | 0.2977 | 0.2745 | 0.2927 | 0.2962 | 0.2892 | 0.3093 | 0.3478 |
| maternal_health_risk | 1,014 | 6 | 3 | **0.5907** | 0.6460 | 0.7704 | 0.8992 | 0.7920 | 0.6219 | 0.8808 | 0.7804 | 0.7817 | 0.8126 | 0.7709 | 0.7458 | 0.8903 |
| qsar-biodeg | 1,054 | 41 | 2 | **0.0766** | 0.1175 | 0.0915 | 0.0869 | 0.0790 | 0.1458 | 0.1491 | 0.1228 | 0.1367 | 0.1566 | 0.1417 | 0.2175 | 0.1652 |
| website_phishing | 1,353 | 9 | 3 | **0.3050** | 0.3693 | 0.3404 | 0.7995 | 0.5121 | 0.3223 | 0.6062 | 0.3655 | 0.3889 | 0.6714 | 0.5160 | 0.3398 | 0.5635 |
| Fitness_Club | 1,500 | 6 | 2 | 0.1911 | 0.1873 | 0.1927 | 0.1906 | **0.1820** | 0.2074 | 0.2030 | 0.1990 | 0.2028 | 0.2096 | 0.2073 | 0.2543 | 0.2183 |
| MIC | 1,699 | 111 | 8 | 0.4743 | 0.5213 | 0.6156 | 1.9573 | **0.4533** | 0.5262 | 0.6692 | 0.5824 | 0.5858 | 1.4427 | 0.6109 | 0.5746 | 0.6604 |
| Is-this-a-good-customer | 1,723 | 13 | 2 | 0.2781 | 0.2935 | 0.2850 | **0.2771** | 0.2980 | 0.3357 | 0.3268 | 0.3181 | 0.3386 | 0.3458 | 0.3285 | 0.4686 | 0.3745 |
| Marketing_Campaign | 2,240 | 25 | 2 | **0.1165** | 0.1693 | 0.1366 | 0.1347 | 0.1347 | 0.2033 | 0.2038 | 0.2014 | 0.2274 | 0.2070 | 0.2858 | 0.3367 | 0.2544 |
| hazelnut-spread-contaminant-detection | 2,400 | 30 | 2 | **0.0297** | 0.0781 | 0.0539 | 0.0421 | 0.0497 | 0.1120 | 0.1101 | 0.1031 | 0.1055 | 0.1191 | 0.1090 | 0.1775 | 0.1634 |
| seismic-bumps | 2,584 | 15 | 2 | 0.2350 | 0.2359 | 0.2508 | 0.2448 | **0.2274** | 0.2702 | 0.2509 | 0.2648 | 0.2583 | 0.2684 | 0.2797 | 0.4629 | 0.2607 |
| splice | 3,190 | 60 | 3 | **0.1261** | 0.2805 | 0.1870 | 0.7895 | 0.4224 | 0.2484 | 0.3366 | 0.1853 | 0.2350 | 0.6417 | 0.5152 | 0.2705 | 0.7309 |
| Bioresponse | 3,751 | 1776 | 2 | **0.1536** | 0.1861 | 0.1715 | 0.1619 | 0.1675 | 0.2021 | 0.2008 | 0.2098 | 0.2150 | 0.1953 | 0.2528 | 0.2335 | 0.4094 |
| hiva_agnostic | 3,845 | 1617 | 3 | 0.1756 | 0.1783 | 0.2094 | 0.6915 | 0.1921 | 0.1789 | 0.2101 | 0.1745 | **0.1744** | 0.6089 | 0.1756 | 0.1759 | 0.1917 |
| students_dropout_and_academic_success | 4,424 | 36 | 3 | **0.5736** | 0.6287 | 0.7616 | 0.8556 | 0.5842 | 0.6477 | 0.6502 | 0.6781 | 0.6862 | 0.8258 | 0.7343 | 0.7158 | 0.7799 |
| churn | 5,000 | 19 | 2 | **0.0800** | 0.0842 | 0.0832 | 0.0865 | 0.1776 | 0.1046 | 0.1103 | 0.1937 | 0.2100 | 0.1079 | 0.1832 | 0.1506 | 0.2355 |
| polish_companies_bankruptcy | 5,910 | 64 | 2 | **0.0520** | 0.0879 | 0.0780 | 0.0616 | 0.1222 | 0.1228 | 0.0960 | 0.1847 | 0.2091 | 0.1550 | 0.2464 | 0.2447 | 0.2530 |
| taiwanese_bankruptcy_prediction | 6,819 | 94 | 2 | **0.0643** | 0.0901 | 0.0828 | 0.0855 | 0.0845 | 0.1602 | 0.1309 | 0.1002 | 0.1228 | 0.1806 | 0.1423 | 0.3412 | 0.1811 |
| NATICUSdroid | 7,491 | 86 | 2 | **0.0172** | 0.0299 | 0.0187 | 0.0213 | 0.0195 | 0.0340 | 0.0308 | 0.0327 | 0.0373 | 0.0382 | 0.0387 | 0.0613 | 0.0759 |
| coil2000_insurance_policies | 9,822 | 85 | 2 | **0.2526** | 0.2764 | 0.2605 | 0.2639 | 0.2639 | 0.2878 | 0.2764 | 0.2971 | 0.3069 | 0.2906 | 0.3485 | 0.4853 | 0.3784 |
| Bank_Customer_Churn | 10,000 | 10 | 2 | **0.1368** | 0.1518 | 0.1413 | 0.1451 | 0.2457 | 0.1682 | 0.1682 | 0.1656 | 0.1788 | 0.1478 | 0.2243 | 0.3009 | 0.1980 |
| heloc | 10,459 | 23 | 2 | **0.2035** | 0.2213 | 0.2055 | 0.2102 | 0.2196 | 0.2358 | 0.2375 | 0.2229 | 0.2324 | 0.2214 | 0.2364 | 0.2851 | 0.2526 |
| jm1 | 10,885 | 21 | 2 | 0.2752 | **0.2729** | 0.2762 | 0.2754 | 0.2869 | 0.2908 | 0.2904 | 0.3078 | 0.3071 | 0.2923 | 0.3105 | 0.4056 | 0.3638 |
| E-CommereShippingData | 10,999 | 10 | 2 | 0.2590 | 0.2592 | 0.2582 | **0.2569** | 0.2783 | 0.2604 | 0.2610 | 0.2622 | 0.2587 | 0.2599 | 0.2629 | 0.2780 | 0.2966 |
| online_shoppers_intention | 12,330 | 17 | 2 | 0.0730 | 0.0736 | 0.0763 | **0.0726** | 0.1150 | 0.0917 | 0.0810 | 0.0940 | 0.1019 | 0.0883 | 0.0936 | 0.1875 | 0.1881 |
| in_vehicle_coupon_recommendation | 12,684 | 24 | 2 | **0.2045** | 0.2457 | 0.2303 | 0.2261 | 0.3393 | 0.2578 | 0.2571 | 0.2617 | 0.2713 | 0.2390 | 0.3308 | 0.3202 | 0.3226 |
| HR_Analytics_Job_Change_of_Data_Scientists | 19,158 | 12 | 2 | **0.1996** | 0.2035 | 0.2032 | 0.2032 | 0.2349 | 0.2087 | 0.2076 | 0.2213 | 0.2256 | 0.2102 | 0.2284 | 0.2474 | 0.2789 |
| credit_card_clients_default | 30,000 | 23 | 2 | **0.2194** | 0.2262 | 0.2223 | 0.2261 | 0.2775 | 0.2374 | 0.2359 | 0.2680 | 0.2682 | 0.2316 | 0.2736 | 0.3333 | 0.3052 |
| Amazon_employee_access | 32,769 | 9 | 2 | **0.2371** | 0.2663 | 0.3175 | 0.2824 | 0.4199 | 0.3645 | 0.2855 | 0.3781 | 0.3870 | 0.3653 | 0.3850 | 0.4038 | 0.4555 |
| bank-marketing | 45,211 | 13 | 2 | **0.2387** | 0.2488 | 0.2393 | 0.2420 | 0.2784 | 0.2577 | 0.2567 | 0.3100 | 0.3128 | 0.2535 | 0.2968 | 0.4086 | 0.3486 |
| kddcup09_appetency | 50,000 | 212 | 2 | 0.1887 | 0.2018 | 0.2130 | **0.1840** | 0.2138 | 0.2444 | 0.1996 | 0.3909 | 0.4245 | 0.2386 | 0.2840 | 0.4957 | 0.4979 |
| Diabetes130US | 71,518 | 47 | 2 | **0.3466** | 0.3574 | 0.3586 | 0.3521 | 0.3940 | 0.3691 | 0.3647 | 0.3965 | 0.3960 | 0.3642 | 0.4828 | 0.4970 | 0.4523 |
| APSFailure | 76,000 | 170 | 2 | 0.0121 | 0.0227 | 0.0200 | **0.0117** | 0.0191 | 0.0499 | 0.0280 | 0.0631 | 0.0720 | 0.0633 | 0.0989 | 0.2059 | 0.1228 |
| SDSS17 | 78,053 | 11 | 3 | **0.0756** | 0.0878 | 0.1304 | 0.7003 | 0.1249 | 0.0911 | 0.0889 | 0.1574 | 0.1753 | 0.5845 | 0.1904 | 0.1841 | 0.6630 |
| customer_satisfaction_in_airline | 129,880 | 21 | 2 | **0.0092** | 0.0123 | 0.0206 | 0.0198 | 0.0979 | 0.0352 | 0.0197 | 0.0784 | 0.0707 | 0.0304 | 0.0675 | 0.1057 | 0.1375 |
| GiveMeSomeCredit | 150,000 | 10 | 2 | **0.1354** | 0.1408 | 0.1418 | 0.1418 | 0.3009 | 0.1547 | 0.1468 | 0.1679 | 0.1679 | 0.1454 | 0.2198 | 0.4407 | 0.4269 |

## Rules per model

Median over the splits.

| Task | Rows | Features | Classes | FERL deep | RuleFit | Boosted rules | Hierarchical shrinkage tree | Decision tree | Mine+Search, additive | Mine+Search, sufficient | FIGS | FERL | RIPPER | Genetic Search Rules |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | 748 | 4 | 2 | 30 | 26 | 38 | 11 | 11 | 5 | 4 | 6 | 26 | 3 | 4 |
| diabetes | 768 | 8 | 2 | 27 | 26 | 42 | 11 | 12 | 12 | 14 | 14 | 30 | 6 | 6 |
| anneal | 898 | 38 | 5 | 12 | 144 | 14 | 13 | 12 | 18 | 20 | 13 | 112 | 22 | 9 |
| credit-g | 1,000 | 20 | 2 | 39 | 52 | 106 | 28 | 16 | 24 | 19 | 14 | 23 | 6 | 16 |
| maternal_health_risk | 1,014 | 6 | 3 | 60 | 40 | 18 | 60 | 9 | 32 | 24 | 50 | 30 | 32 | 10 |
| qsar-biodeg | 1,054 | 41 | 2 | 61 | 67 | 208 | 41 | 22 | 14 | 12 | 20 | 35 | 7 | 7 |
| website_phishing | 1,353 | 9 | 3 | 50 | 95 | 10 | 48 | 13 | 28 | 22 | 50 | 51 | 33 | 14 |
| Fitness_Club | 1,500 | 6 | 2 | 21 | 25 | 36 | 8 | 11 | 5 | 5 | 7 | 20 | 6 | 6 |
| MIC | 1,699 | 111 | 8 | 8 | 36 | 4 | 6 | 4 | 20 | 18 | 20 | 6 | 23 | 12 |
| Is-this-a-good-customer | 1,723 | 13 | 2 | 35 | 34 | 52 | 27 | 18 | 6 | 10 | 14 | 29 | 3 | 14 |
| Marketing_Campaign | 2,240 | 25 | 2 | 107 | 74 | 223 | 32 | 19 | 14 | 14 | 18 | 86 | 12 | 11 |
| hazelnut-spread-contaminant-detection | 2,400 | 30 | 2 | 128 | 84 | 400 | 48 | 32 | 24 | 20 | 24 | 58 | 24 | 8 |
| seismic-bumps | 2,584 | 15 | 2 | 27 | 32 | 105 | 34 | 12 | 4 | 4 | 5 | 97 | 4 | 9 |
| splice | 3,190 | 60 | 3 | 58 | 116 | 16 | 42 | 18 | 42 | 18 | 49 | 26 | 62 | 6 |
| Bioresponse | 3,751 | 1776 | 2 | 167 | 80 | 383 | 38 | 37 | 24 | 12 | 18 | 7 | 9 | 6 |
| hiva_agnostic | 3,845 | 1617 | 3 | 2 | 16 | 4 | 4 | 5 | 0 | 0 | 5 | 6 | 3 | 6 |
| students_dropout_and_academic_success | 4,424 | 36 | 3 | 46 | 27 | 19 | 22 | 17 | 19 | 21 | 37 | 24 | 42 | 9 |
| churn | 5,000 | 19 | 2 | 55 | 76 | 281 | 54 | 33 | 19 | 11 | 24 | 30 | 19 | 8 |
| polish_companies_bankruptcy | 5,910 | 64 | 2 | 125 | 75 | 388 | 59 | 21 | 8 | 7 | 20 | 37 | 16 | 4 |
| taiwanese_bankruptcy_prediction | 6,819 | 94 | 2 | 101 | 49 | 145 | 56 | 11 | 8 | 7 | 19 | 90 | 14 | 5 |
| NATICUSdroid | 7,491 | 86 | 2 | 57 | 84 | 184 | 62 | 45 | 14 | 15 | 45 | 47 | 16 | 5 |
| coil2000_insurance_policies | 9,822 | 85 | 2 | 36 | 37 | 69 | 21 | 12 | 4 | 4 | 15 | 113 | 2 | 8 |
| Bank_Customer_Churn | 10,000 | 10 | 2 | 78 | 77 | 155 | 38 | 32 | 23 | 12 | 35 | 45 | 15 | 10 |
| heloc | 10,459 | 23 | 2 | 132 | 73 | 179 | 22 | 42 | 13 | 10 | 19 | 56 | 13 | 5 |
| jm1 | 10,885 | 21 | 2 | 638 | 73 | 139 | 16 | 21 | 3 | 3 | 15 | 14 | 3 | 4 |
| E-CommereShippingData | 10,999 | 10 | 2 | 417 | 66 | 49 | 34 | 21 | 8 | 8 | 11 | 30 | 7 | 5 |
| online_shoppers_intention | 12,330 | 17 | 2 | 164 | 66 | 165 | 38 | 27 | 6 | 7 | 18 | 48 | 22 | 5 |
| in_vehicle_coupon_recommendation | 12,684 | 24 | 2 | 224 | 82 | 334 | 59 | 86 | 16 | 14 | 50 | 56 | 26 | 12 |
| HR_Analytics_Job_Change_of_Data_Scientists | 19,158 | 12 | 2 | 115 | 77 | 226 | 34 | 24 | 10 | 8 | 27 | 30 | 18 | 6 |
| credit_card_clients_default | 30,000 | 23 | 2 | 264 | 72 | 216 | 34 | 29 | 3 | 3 | 35 | 28 | 7 | 5 |
| Amazon_employee_access | 32,769 | 9 | 2 | 1,887 | 88 | 300 | 61 | 102 | 18 | 15 | 44 | 65 | 15 | 10 |
| bank-marketing | 45,211 | 13 | 2 | 177 | 79 | 170 | 38 | 44 | 4 | 4 | 36 | 65 | 3 | 6 |
| kddcup09_appetency | 50,000 | 212 | 2 | 26 | 25 | 84 | 30 | 9 | 2 | 2 | 11 | 84 | 3 | 3 |
| Diabetes130US | 71,518 | 47 | 2 | 279 | 74 | 211 | 38 | 29 | 2 | 2 | 49 | 84 | 4 | 5 |
| APSFailure | 76,000 | 170 | 2 | 210 | 25 | 305 | 61 | 29 | 5 | 7 | 25 | 78 | 40 | 4 |
| SDSS17 | 78,053 | 11 | 3 | 281 | 224 | 21 | 62 | 55 | 24 | 8 | 51 | 20 | 387 | 7 |
| customer_satisfaction_in_airline | 129,880 | 21 | 2 | 2,350 | 77 | 309 | 64 | 114 | 17 | 16 | 51 | 114 | 60 | 10 |
| GiveMeSomeCredit | 150,000 | 10 | 2 | 834 | 72 | 248 | 59 | 51 | 2 | 2 | 52 | 31 | 8 | 3 |
