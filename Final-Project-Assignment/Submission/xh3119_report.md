# Final Project Report
#### Xiaohua Huo

## R.1 Pipeline Design

### - What order did you set in PIPELINE_ORDER, and why that order?

My initial processing sequence was: Policy → Binary Classification → Multiclass Classification. The policy stage comes first, acting as a low-overhead filtering mechanism that can discard certain packets before they reach the models. Next, the binary classification model determines whether a packet is an attack; if it is flagged as such, the multiclass classification model retrieves the binary result (`binary_pred`) from `context["stage_results"]` and identifies the specific attack type from among eight possible categories—ensuring that every packet marked for "DROP" is associated with a definitive attack class. I later realized that the output of the multiclass model implicitly contains the binary classification result: if the predicted class is anything other than "Normal," the packet is, by definition, an attack. Consequently, I adjusted the processing sequence to: Policy → Multiclass Classification → Binary Classification. In this revised setup, the binary classification stage no longer functions as an independent model; instead, it simply maps the packet’s predicted class to a `binary_pred` value. Furthermore, the multiclass model now classifies a packet as an attack only when the value "1 − P(Normal)" reaches a specific threshold. I determined this processing sequence and the corresponding threshold through experimentation.

**Table 1. Choosing the attack threshold on the validation sets**

| Rule | Combined detection (/60) | Combined IOC proxy (/30) | Objective (/90) |
|---|---|---|---|
| Plain argmax (no threshold) | 54.76 | 16.99 | 71.75 |
| t = 0.80 | 56.62 | 19.76 | 76.39 |
| t = 0.85 | **56.80** | 20.82 | 77.62 |
| t = 0.90 | 56.66 | 21.93 | 78.59 |
| **t = 0.95 (chosen)** | 56.17 | 23.76 | **79.93** |
| t = 0.97 | 55.63 | 24.11 | 79.73 |
| t = 0.98 | 55.24 | **24.49** | 79.72 |
| t = 0.99 | 54.55 | 24.35 | 78.90 |

Combined detection measures how often the final action (PERMIT, DROP or DENY) is correct, weighted like the grading: 15 for normal, 15 for attack and 30 for realistic traffic. Combined IOC proxy is my local estimate of the IOC score: correct DENY and DROP entries earn credit, and every wrongly flagged packet lowers it. Both are computed on my validation set. The objective is their sum, so it rewards a threshold that is accurate in both the final actions and the IOC report. I chose the threshold with the highest objective: from the table, t = 0.95.

**Table 2. Comparing the original and final pipeline order**

| Metric | A: policy → binary → multiclass | M2: policy → multiclass → binary (t = 0.95) |
|---|---|---|
| Validation objective (/90) | 79.66 | **79.93** |
| Test objective (/90) | 77.76 | **78.37** |
| Model files | 2 (2.14 MB) | **1 (1.93 MB)** |
| CPU time (s) | 6.03 | **5.13** |
| Throughput (packets/s) | 6,937 | **7,260** |

From the table, M2 was better on every metric. This is why I kept policy → multiclass → binary as the final order.

### - Did any task use the results of an earlier task through `context["stage_results"]`? Which results, and what did they change?

Yes, the binary stage reads `attack_cat_pred` from `context["stage_results"]["multiclass"]` and aligns it to its own packets by `packet_id` in my final pipeline. No other task reads `stage_results`. By using this method, the time cost of the binary stage in my final pipeline decreased from 0.143s to 0.007s. It also means the binary and multiclass stages can never conflict, because both come from the same model prediction. This method also ensures that every DROP packet has a non-Normal category. Thus, there will not be DROP packets with normal category in IOC report. 

### - Did you set `SKIP_CLASSIFICATION_FOR_DENIED` to `True` or `False`, and why?

I set `SKIP_CLASSIFICATION_FOR_DENIED = True`. A packet that violates a policy is always DENY, whatever the classifiers predict, so classifying it is wasted work. I tested on my final pipeline by running both settings on my realistic test set, and no final action changed. The total time cost reduced from 3.967 s to 3.915 s, which is small but comes at no cost, so I just keep the skipping on.

## R.2 My approach for each task

#### **Multi-class Classification**

I used a combination of a machine-learning model and hand-written rules. A LightGBM model predicts the probabilities of all 9 categories for each packet, and a threshold rule decides the final category. If 1 − P(Normal) ≥ 0.95, the packet gets the most probable of the eight attack categories; otherwise it is Normal.

The model uses 43 columns from the CSV: proto, state and service, both ports, and 38 numeric flow fields covering bytes, packets, duration, load, TTL, TCP details, inter-packet timing, application content and connection counts. I left out IP addresses and timestamps so that the model learns traffic behaviour rather than specific hosts or capture times. The saved model `xh3119_multiClassClassification_lgbm.joblib` also contains the cleaning steps, so it takes the CSV data directly. Hexadecimal ports are converted to decimal; `-`, unreadable values, ports outside 0–65535, text and infinite values in numeric columns, and the ports of ARP packets become missing. Empty HTTP/FTP counts become 0. Unseen text categories are encoded as -1. LightGBM handles missing values natively, so no imputation is needed. Run on its own, the module reached 0.966 accuracy on my realistic test set and a macro attack F1 of 0.597 on my attack test set; Analysis and Backdoor were the hardest classes (F1 0.13 and 0.16).

I used a model because it is difficult to classify the nine categories with hand-written rules. I avoided an LLM because it would cost far more resources. I evaluated Random Forest, Logistic Regression and LightGBM, which scored 79.58, 75.08 and 79.66 on the validation set in an earlier two-model version of my pipeline, respectively. Random Forest was almost as accurate, but its multiclass model needed 9.98 MB against 1.93 MB. So I chose LightGBM.

#### **Policy Checking**

I used hand-written rules only. The policies are loaded from `policy.yaml` once, and each policy is checked against all packets at the same time. A packet is denied when its protocol matches the policy's transport and its source or destination port is in that policy's port list. Every other packet is allowed.

This task only reads `proto`, `sport` and `dsport`. Ports are parsed by the same `parse_port` function used for the multiclass features, so a hexadecimal port such as `0x0015` still matches port 21, while `-`, unreadable values and ports outside 0–65535 never match. Protocols are compared after removing spaces and ignoring case, and port ranges such as `"6660-6669"` in the YAML are expanded into single ports.

I chose rules because the policies are exact: the protocol and port fully decide the result, so a model or an LLM could only add errors and cost. Run on its own, this module reached 1.0 accuracy, DENY precision and DENY recall on all three of my test sets.

#### **Binary Classification**

I used a hand-written rule with no model. Binary runs after multiclass and reads each packet's `attack_cat_pred` from `context["stage_results"]["multiclass"]`, matched by `packet_id`. A packet is an attack if its category is anything other than Normal, and normal otherwise. Since there is no separate model, `binary_confidence` is left as NaN.

This task uses no CSV columns and no model file; all features and data quirks are handled in the multiclass stage. Measured after multiclass, it reached 0.981 accuracy and 0.946 attack precision on my realistic test set.

I chose this rule because a separate binary model did not help, since both models used the same training data. The final design without it scored higher and used less CPU time (Table 2). The gain came from the threshold rule, which adds up the probabilities of all eight attack classes, so a packet spread across similar classes, such as Analysis and Backdoor, is still caught.

#### **IOC Report**

I wrote the IOC report with hand-written rules and text templates, with no model or LLM. The report lists every packet that my pipeline dropped or denied, one entry per packet, in the format given in the README. Each entry has two parts: what was observed, and what my pipeline concluded about it. Severity follows the README's table. A denied packet's summary reuses the reason from the policy stage. A dropped packet's summary answers three questions: why it was flagged, what could happen, and what an analyst should do next. Optional details are dropped when it gets too long, so my summaries were 47–59 words, within the 20–80 limit.

The report uses `srcip`, `dstip`, `sport`, `dsport`, `proto` and `timestamp` for the observed traffic. It also uses `service`, `sbytes`, `dbytes` and `dur` as evidence in the summary, plus each packet's final action, predicted category and policy reason. Hexadecimal ports are converted to decimal, and `-` or invalid ports are written as `"-"`. If `service` is empty or `-`, the service is guessed from well-known ports, such as 445 for SMB. Byte counts or durations that are missing, unreadable or zero are left out of the summary instead of being printed as wrong values.

I chose templates over an LLM because an LLM would have to be fine-tuned by me and would cost far more run time, while templates always produce the required format and cite each packet's own values. Writing the report took only 0.038 s for 2,967 entries, and every entry passed the official format check. 

## R.3 Conflict rule and test data

### - Explain the rule in your `resolve_conflict()` and why you chose it.

In my pipeline, the binary and multiclass classification results won't disagree. The binary classification output is derived directly from the multiclass classification results: if 1 - P(Normal) >= 0.95, the instance is classified as an attack; otherwise, it is labeled as normal. Consequently, the results from both stages are entirely consistent. Therefore, `resolve_conflict()` simply returns the binary action. I chose this design because a separate binary model added little accuracy but cost extra run time.

**Table 3. Best setting of each conflict rule on the validation sets**

| Rule (best setting) | Detection (/60) | IOC proxy (/30) | Objective (/90) |
| --- | --- | --- | --- |
| Final: binary follows multiclass | 56.17 | 23.76 | 79.93 |
| Original two-model design | 55.79 | 23.86 | 79.66 |
| Both models must agree (AND) | 56.08 | 23.96 | 80.04 |
| Either model is enough (OR) | 56.19 | 23.77 | 79.96 |

These are the best settings of the main rules I tried, and they all got similar results. However, the "binary follows multiclass" strategy uses only one model in the pipeline, which reduces the run time. That is why I chose it.

### - Describe how you built your normal, attack and realistic test sets

I constructed the test sets by combining the 30k dataset provided in the course with the complete UNSW-NB15 dataset. Since the 30k dataset is a subset of UNSW-NB15, I removed any overlapping entries from the UNSW-NB15 dataset prior to training and testing to ensure it did not contain any data from the 30k set. Subsequently, I split the 30k dataset using a 50/25/25 ratio, and the UNSW-NB15 dataset using a 70/10/20 ratio.

My three test sets were drawn only from the test splits of both datasets:

**Table 4. Size and composition of my test sets**

| Test set | Packets | Normal | Attack |
| --- | --- | --- | --- |
| Normal | 13,753 | 13,753 (100%) | 0 (0%) |
| Attack | 17,552 | 0 (0%) | 17,552 (100%) |
| Realistic | 24,170 | 21,753 (90%) | 2,417 (10%) |

The attacks in the realistic set keep the category proportions of the attack test split: Exploits 803 (3.3%), Fuzzers 601 (2.5%), Generic 532 (2.2%), Reconnaissance 322 (1.3%), Analysis 55 (0.2%), Backdoor 52 (0.2%), Shellcode 41 (0.2%) and Worms 11 (0.05%).

### - Report benchmark.py results on each set, say what they told you, and what you changed as a result.

**Table 5. Final `benchmark.py` detection accuracy on each test set**

| Test set | Packets | Correct | Detection accuracy | DENY correct | Normal wrongly dropped | Attacks missed |
| --- | --- | --- | --- | --- | --- | --- |
| Normal | 13,753 | 13,670 | 99.40% | 540 / 540 | 83 / 13,213 | — |
| Attack | 17,552 | 15,115 | 86.12% | 903 / 903 | — | 2,437 / 16,649 |
| Realistic | 24,170 | 23,744 | 98.24% | 901 / 901 | 110 / 20,997 | 316 / 2,272 |

Estimated detection score: **57.30 / 60**.

From the table, all DENY packets were correct and few normal packets were dropped; most errors were missed attacks (about one in seven), the cost of my 0.95 threshold.

The benchmark results changed my pipeline three times. First, my early test sets came only from the full dataset; my pipeline scored 59.41/60 on them but only 86.3% on the course 30k file, mostly from wrongly dropped normal packets. This told me that the two sources differ, so I added half of the course data to training and chose settings on course validation sets. Second, 12.3% of the rows in those early test sets closely matched the course file I now trained on, so I rebuilt all test sets. Third, on the rebuilt sets, my final design beat the original two-model design (Table 2).

## R.4 Accuracy versus efficiency

### - Where did you set the balance between accuracy and efficiency, and why?

I put accuracy first, because detection and the IOC report are worth 90 of the 100 points, and efficiency only 10. Efficiency only broke ties: a more expensive option had to beat a cheaper one by at least 0.2 on my validation objective, or I chose the cheaper one.

### - What did you measure locally, and what did you change because of it?

I ran my final pipeline on the 20,000-packet full-dataset realistic set and read the timings in `run_metadata.json`, plus CPU time and peak memory. It took 2.74 s in total, 5.13 s of CPU time (Table 2) and 219 MiB of memory. Most of the time went to model prediction (1.64 s) and loading the model (0.73 s), while policy, binary and the report together took under 0.1 s. This showed that the models were the main cost, so I removed the separate binary model, which cut the binary stage from 0.143 s to 0.007 s and CPU time by 15% (Table 2). I also ran prediction on one thread: four threads processed 3.4 times more packets per second, but used more CPU time (2.30 s vs 1.94 s).

### - What did you give up on one side to gain on the other?

In an earlier two-model version, a larger model scored 79.53 on my validation objective, against 79.35 for a compact model half its size (4.16 MB vs 2.14 MB). The gap was below 0.2, so I kept the compact one. I also traded four-thread throughput and random-forest speed for lower CPU time and memory, and the varied text of an LLM for IOC templates that take only 0.038 s.
