# Midterm Project Report

## Dataset Balancing Strategy

I believe that a balanced dataset is better suited for model training than an unbalanced one. Statistical analysis of the UNSW-NB15 training set reveals that approximately 96.2304% of the data consists of "normal" traffic. Using the original class distribution would bias the model toward predicting "normal" traffic, causing it to overlook actual attacks. Furthermore, given a fixed total volume of data, an unbalanced dataset results in the model learning fewer attack types and less attack-related information. I conducted a simple controlled experiment to verify this.

I created two subsets—one unbalanced and one rebalanced—each containing 26,811 samples, and used them to train separate models. Key results include:
- The multiclass macro F1 score for the model trained on the unbalanced dataset is 0.2460, with zero correct predictions for the "Backdoor," "DoS," and "Worms" categories.
- The multiclass macro F1 score for the model trained on the rebalanced dataset is 0.7492, with correct prediction counts of 15/35 for "Backdoor," 61/100 for "DoS," and 3/16 for "Worms."

The results indicate that the model trained on the balanced dataset possesses a superior ability to distinguish between different types of attacks. However, due to the higher proportion of attack samples, this model occasionally misclassifies normal traffic as an attack. Conversely, while the model trained on the unbalanced dataset produces fewer such false positives, achieving the same level of accuracy as the balanced model would require significantly more training time and a much larger dataset—the vast majority of which would simply be normal traffic. For the purposes of this project, using an unbalanced dataset to simulate routine network traffic is unnecessary and would lead to excessive training times. Consequently, all subsequent model training was performed using a dataset that was both expanded and rebalanced to enhance the model's performance.

## The "All Normal" Majority Blindness

My initial experiments revealed that while an imbalanced dataset could achieve an accuracy of 0.8956 for binary classification, the Macro F1 score for multi-class classification was only 0.2460. This highlights a significant risk: models trained on highly imbalanced data may default to predicting "Normal" for every instance or adopting other degenerate strategies. Consequently, I constructed my first dataset using 10,000 "Normal" traffic samples, supplemented by up to 3,000 samples for each attack category. While this model yielded binary classification metrics close to 1.0, its multi-class performance remained poor.

Upon analyzing the results, I observed that the model struggled to distinguish between different types of attacks. I tested models using 30 features versus 41 features—keeping the dataset size constant—and found that the 41-feature model performed slightly better, though the improvement was marginal; the 30-feature model actually resulted in lower accuracy. I subsequently expanded the training dataset, but the disparity in sample counts across attack categories led to "majority-class blindness," where the model became biased toward predicting the more prevalent attack types. To address this, I reverted to the original proportions and balanced the dataset by oversampling the underrepresented attack categories. Furthermore, the high number of features led to excessively long training times, so I returned to my initial 18-feature model and adjusted the dataset accordingly.

Finally, I incorporated 6,400 examples from a CIC-IDS2017 PCAP-derived feature dataset to increase the representation of DoS attacks. I also boosted the number of "Exploits" samples to improve the model's ability to distinguish these specific threats. Additionally, I made minor adjustments to the proportions of other attack types and "Normal" traffic to prevent the recurrence of majority-class blindness.

## Prompting vs. Machine Learning Boundaries

In my Random Forest assignment, categorical features such as proto, service, and state were converted into one-hot indicators. For example, service=http became a column with a value of either zero or one. Each tree classified records through a series of conditions, such as whether the service was HTTP and whether the packet count exceeded a threshold. These splits divided the feature space into regions associated with different classes. Combining predictions from many trees produced the forest’s decision boundary.

My LFM2.5-350M model receives these features as text, such as service=http and spkts=100. It converts the text into tokens and represents each token with a learned embedding vector. These embeddings capture associations learned during pretraining and fine-tuning. Field names help connect each value to the information it describes.

Attention combines information from different parts of the prompt. For example, the model can process an HTTP service together with packet counts, connection state, and traffic volume. LFM2.5 combines attention with convolutional layers to build a representation of the flow.

The model then predicts the tokens forming the JSON answer. Fine-tuning increases the probability of the correct answer for each training example. Its classification boundary occurs where changes in the input change which category the model is most likely to generate.

My prompt defines how the flow is presented to this process. Fixed field names and ordering provide a consistent structure, while instructions specify the task and allowed answers. Therefore, Random Forest learns boundaries through feature splits, while LFM2.5 learns them through contextual token representations and output probabilities. Both combine multiple features, but they represent and process those features differently.

## Prompting Strategy

I employed a fixed instruction header to enforce a consistent output format from the LLM. Each selected feature is presented in a "feature=value" format, followed by a brief concluding prompt (a "footer").

The submitted `prompter.py` includes the following 18 features:
`proto`, `service`, `state`, `dur`, `spkts`, `dpkts`, `sbytes`, `dbytes`, `sttl`, `dttl`, `sload`, `dload`, `tcprtt`, `synack`, `ackdat`, `ct_srv_dst`, `ct_dst_src_ltm`, and `ct_state_ttl`.

These features encompass protocols and services, connection states, duration, traffic volume, TTL (Time-to-Live), load, TCP timing, and connection statistics. Using a fixed order ensures consistency throughout the training and evaluation processes. Missing values ​​are labeled as `missing`, with the instructions explicitly distinguishing between missing values ​​and zero values.

The instruction header mandates that the output must be a JSON object containing only the `label` and `type` fields. The specifications define the permitted labels and the ten allowed types; specifically, if the type is `Normal`, the label must be `normal`. Furthermore, the inclusion of any explanatory text or Markdown formatting is prohibited. In the training data, each record pairs this prompt with its corresponding JSON-formatted response. Inputs used for local evaluation are likewise generated by this prompt-construction function. Although the prompt is designed to guide the model toward the required output format, strict adherence cannot be guaranteed; therefore, I have verified the actual output generated by the model.

I compared models trained using 18, 30, and 41 features (each trained for 3 epochs) and evaluated them on a validation set consisting of 795 samples. The macro-averaged F1 scores for the multi-class classification tasks were 0.7492, 0.7412, and 0.7549, respectively. Increasing the feature count to 41 yielded only marginal gains, offering no significant advantage over the version using 18 features. In a subsequent experiment, I incorporated the `ct_srv_src` feature and adjusted the weights; this resulted in a macro-averaged F1 score of 0.7736 across 5,456 samples—lower than the 0.7939 score achieved by the previously selected 18-feature model. Consequently, I opted to retain the 18-feature configuration, discarding the assumption that "more features are always better."

A final footer serves as a brief reminder regarding the required output format, ensuring the LLM consistently adheres to the specified structure. This measure guaranteed that the model’s output could be correctly parsed throughout all subsequent tests.

## Base Model Choice

I selected `LiquidAI/LFM2.5-350M` rather than its encoder-only variant. The chosen model is an autoregressive language model that predicts the next token based on the input and previously generated tokens, thereby producing a sequence of text—a format well-suited for the JSON-formatted responses required by this assignment.

In contrast, `LFM2.5-Encoder-350M` is a bidirectional encoder. It leverages information from both sides of an input sequence to generate contextual representations; by adding a task-specific output head, these representations can be converted into classification scores. Its GGUF interface provides embeddings for each token, rather than the autoregressive, JSON-formatted output required here. The encoder version produces representations that necessitate a task-specific head for classification, as well as an additional processing step to format the final result as JSON.

Section 1.3 requires the model to output a JSON object containing a label and a type. The provided evaluation code invokes `create_chat_completion()` and reads the generated text. Therefore, I selected `LiquidAI/LFM2.5-350M` as the model for this project.

 I trained the selected model using Unsloth Studio. The training process employed LoRA (Low-Rank Adaptation) and spanned 3 epochs, with a learning rate of 0.0002, rank and alpha parameters set to 16, a batch size of 2, 4 gradient accumulation steps, and a context length of 2,048 tokens. An 8-bit AdamW optimizer was used, and the training was conducted on an RTX 3090 GPU with a random seed of 3407. LoRA allowed me to adapt the model without needing to update all of its base weights. Finally, I merged the adapter into the base model and exported the result as a GGUF file in F16 format.
