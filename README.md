# Assignment 3 – Healthcare Disease Prediction Using Apache Spark MLlib

**Before running:** keep `diabetes.csv` in the project root, or pass its path explicitly with `sbt "run /path/to/diabetes.csv"`.
**Run:** open this folder in VS Code → `sbt run` → screenshots at http://localhost:4040 → press ENTER.

## Task-to-code map (`src/main/scala/DiabetesPrediction.scala`)
| Task | Implementation |
|---|---|
| 1. Dataset | Pima Indians Diabetes (768 × 9), Kaggle / UCI |
| 2. Load | `spark.read.csv` with header + `inferSchema`, all columns cast to `double` |
| 3a. Missing/invalid | null count per column + **zero count**: 0 is impossible for Glucose, BloodPressure, SkinThickness, Insulin, BMI |
| 3b. Handle missing | zeros → `null`, then **`Imputer` (median)** inside the pipeline |
| 3c. Features/target | 8 features; target `Outcome` (1 = diabetic) |
| 3d. MLlib format | `VectorAssembler` → `features` vector + label |
| 4. Pipeline | `Imputer → VectorAssembler → StandardScaler → Classifier`, then evaluators |
| 5. Algorithms | `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier` (100 trees) |
| 6. Split | `randomSplit(Array(0.8, 0.2), seed = 42)` |
| 7. Train & evaluate | `pipeline.fit(train)`, `model.transform(test)`, confusion matrix |
| 8. Metrics | `MulticlassClassificationEvaluator`: accuracy, precision, recall, F1 (positive class) + weighted; AUC via `BinaryClassificationEvaluator` |
| 9. Best model | highest F1 (tie → accuracy), plus feature importances / coefficients |
| 10. New patients | 6 new records → best pipeline → prediction + probability |

## Performance comparison table
*(Fill in with the numbers printed under "8. PERFORMANCE COMPARISON" after you run it.)*

| Model | Accuracy | Precision | Recall | F1-score | AUC |
|---|---|---|---|---|---|
| Logistic Regression | | | | | |
| Decision Tree | | | | | |
| Random Forest | | | | | |

Typical results on this dataset are roughly 0.73–0.80 accuracy and 0.60–0.70 F1; Logistic Regression and Random Forest usually beat a single Decision Tree. Your exact values depend on the random split.

## Brief interpretation of results (edit to match your numbers)
- **Accuracy** alone is misleading because only ~35 % of patients are diabetic: a model predicting "not diabetic" for everyone would already get ~65 %. That is why **F1-score** of the diabetic class is used to pick the best model.
- **Recall** (how many real diabetics are caught) matters most in healthcare screening: a missed diabetic (false negative) is more costly than a false alarm. If needed, lowering the classification threshold (`setThreshold`) increases recall at the cost of precision.
- **Glucose** is by far the most important feature, followed by **BMI**, **Age** and **DiabetesPedigreeFunction** – consistent with medical knowledge.
- The **Decision Tree** tends to overfit (strong on training, weaker on test); the **Random Forest** averages 100 trees and is more stable; **Logistic Regression** performs well because the relationships are close to linear after scaling.
- New patients with high glucose and BMI (e.g. P001, P003, P006) are predicted diabetic; those with normal glucose (P002, P005) are not.

## 11. How Spark MLlib supports distributed, scalable machine learning
1. **Data is distributed** – the training DataFrame is split into partitions spread over the executors; every stage (imputation, assembling, scaling, prediction) runs as parallel tasks, one per partition.
2. **Distributed statistics** – `Imputer` (medians) and `StandardScaler` (mean/std) compute partial statistics on each partition and combine them with `treeAggregate`, so the data never has to fit on one machine.
3. **Distributed training algorithms** –
   - Logistic Regression: each iteration of L-BFGS computes gradients on every partition in parallel; the driver sums them and updates weights.
   - Decision Tree / Random Forest: features are binned, each executor builds **histograms** of label counts for candidate splits on its partition, the driver combines them to choose the best split; Random Forest trains many trees in parallel on bootstrap samples.
4. **Pipeline API** – the same `Pipeline`/`PipelineModel` works on a laptop (`local[*]`) or on a YARN/Kubernetes cluster with terabytes of data; only the `master` setting changes. Fitted pipelines can be saved and reused for batch or streaming prediction.
5. **In-memory caching** – iterative algorithms reuse the cached training data in memory across iterations instead of re-reading it from disk (the main speed advantage over MapReduce).
6. **Fault tolerance** – lost partitions are recomputed from lineage, so long training jobs survive executor failures.
