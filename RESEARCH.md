# Research Note – AZ4C Level 2: Customer Complaints

## 1. What I Compared

I compared two approaches using the 600 labelled customer reviews.

The dataset was divided into 80% training data and 20% testing data using `train_test_split` with `random_state=42`. This gave 480 training reviews and 120 testing reviews.

The same test split was used to evaluate both approaches.

| Approach | Theme Accuracy | Sentiment Accuracy | Cost per 1,000 reviews (time, money) | Notes |
|---|---:|---:|---|---|
| Keywords and rules | 60% | 54.17% | 0.025 sec, ₹0 additional software/API cost | Fast but depends on predefined keywords. |
| TF-IDF + Logistic Regression | 85.83% | 90% | 0.2645 sec, ₹0 additional software/API cost | More accurate and handles varied expressions better. |

The theme model uses word and character TF-IDF features. The sentiment model uses word TF-IDF features. Both use Logistic Regression.

The ML training time was approximately 0.3677 seconds on the experiment's training dataset. Prediction time was measured separately using Python's `perf_counter()`. The per-1,000-review figures are estimates extrapolated from the 120-review test set.

No paid AI API or software service was used. Hardware, electricity and internet costs are excluded.

## 2. Labels

The dataset contains approximately 1,500 reviews, including 600 labelled and 900 unlabelled reviews.

Only the 600 labelled reviews were used for model training and evaluation. The 900 unlabelled reviews were not used as ground-truth training or evaluation data.

During weekly report generation, the classifier predicts labels for reviews that do not already contain both theme and sentiment labels. Existing labels are used when both are available.

The original labels were not manually audited, so some incorrect labels may remain in the dataset.

## 3. What I Chose and Why

I selected TF-IDF with Logistic Regression because it achieved 85.83% theme accuracy and 90% sentiment accuracy, compared with 60% and 54.17% for keyword matching.

Although keyword matching is faster, the ML approach provides better classification performance. It runs locally without paid API costs and is suitable for processing approximately 2,000 reviews per week.

## 4. Where It Goes Wrong

The model has limitations when handling sarcasm, Hinglish, neutral sentiment and reviews containing multiple complaints.

For example, a sarcastic review such as "great, only 90 minutes late" requires understanding the customer's actual meaning rather than relying only on positive words.

Neutral reviews can also be difficult to classify. The sentiment model achieved a recall of 0.68 for the neutral category.

A systematic review of individual incorrect predictions is still needed to identify specific failure examples.

## 5. One Number That Shows It Works

The machine learning model achieved **85.83% theme accuracy on 120 held-out labelled reviews** that were not used during training.

It also achieved **90% sentiment accuracy** on the same test set.

The results show that the trained model performed better than the keyword-based baseline on this dataset.

## Conclusion

The experiments indicate that TF-IDF with Logistic Regression is a better choice than simple keyword rules for this customer complaint classification task.

The model provides better accuracy while keeping prediction costs low through local execution. Further improvements could focus on sarcasm, neutral sentiment, Hinglish and multiple complaints.