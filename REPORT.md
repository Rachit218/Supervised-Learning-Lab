# Comparing classification and regression techniques

How does the match between a model and the structure of the data affect its performance on unseen observations? The classification study changes the geometry and class balance. The regression study changes the signal, noise level and amount of training data. Simulation gives us control over these changes and provides a known noise-free regression target.

![Results from the classification and regression benchmarks](results/summary.png)

## Classification

### Design

Two features are generated from either shifted Gaussian clouds with a linear population boundary, two concentric rings, or a noisy XOR pattern with diagonally opposite clouds sharing a label. After generating the features, the simulator flips each label independently with a chosen probability. The saved benchmark uses a 5% flip probability, two pre-flip positive-class shares (50% and 10%), and five seeds per condition.

Each model sees the same 160 training examples, 200 independently generated validation examples and 400 independently generated test examples at each seed. Standardization for logistic regression, KNN and both SVMs uses the training means and standard deviations. KNN chooses among k = 1, 5, 15 and 31. The custom tree chooses a maximum depth of 2, 4 or 8. The linear and RBF SVMs each try C = 0.1, 1 and 10. The RBF SVM also tries γ = 0.25, 1 and 4. Each model with a tuning grid selects the setting that maximizes positive-class F1 on validation. The forest uses 30 bootstrap trees of depth at most 8 with feature subsampling. Logistic regression uses a linear logit and a fixed gradient-descent procedure. Gaussian Naive Bayes fits per-class means and diagonal variances. The majority baseline always predicts the most common training class; a tie predicts zero. No model uses the test labels during fitting or selection.

### Results

| Method | Linear F1 | Rings F1 | XOR F1 |
|---|---:|---:|---:|
| Logistic regression | .869 | .509 | .513 |
| KNN | .867 | .950 | .934 |
| Gaussian Naive Bayes | .872 | .939 | .511 |
| Decision tree | .841 | .915 | .883 |
| Random forest | .837 | .921 | .910 |
| Linear SVM | .871 | .574 | .641 |
| RBF SVM | .871 | .950 | .933 |

Means over five seeds at the 50% class share. Logistic regression assigns class from the sign of an affine function, which gives a straight boundary in two dimensions. On rings, KNN can use local labels on both sides of a curved boundary. Gaussian Naive Bayes also performs well there. The two rings have different per-feature variances, which gives the Gaussian likelihood ratio a quadratic boundary even though the rings themselves are not Gaussian. In the XOR generator the class information is mainly in how the two coordinates vary together. Their marginal distributions are similar across classes, so the diagonal Gaussian approximation loses the interaction. A tree can split one coordinate and then the other to recover it.

The two SVMs show what the kernel changes. The linear SVM learns a straight maximum-margin decision boundary. Its RBF counterpart uses the similarity exp(−γ‖x−z‖²), which allows the boundary to curve around neighborhoods of training points. Both averaged .871 F1 on the linear geometry. On rings, the linear SVM averaged .574 and the RBF SVM averaged .950. The validation search also differs by kernel because γ only applies to the RBF model.

With a 10% class 1 share before flips on Linear, the majority rule averaged **86.0% accuracy**, **0% positive recall** and **50% balanced accuracy**. At a 5% flip rate, the expected positive share is 0.10 × 0.95 + 0.90 × 0.05 = 14%, so an all-zero model has high raw accuracy. Balanced accuracy averages recall for the two classes. F1 combines positive precision and recall. Read the confusion matrix to see which mistakes produce those scores.

## Regression

### Design

Generate x uniformly on [−1, 1], then generate y = f(x) + ε, where f is linear, cubic or sin(2πx) and ε is independent Gaussian noise. The saved study uses training sizes 24, 48, 120 and 240, noise standard deviations .2 and .5, and five seeds per setting. Each seed holds out 120 validation and 400 test observations. The same rows go to every model in that setting.

| Fit | What it compares |
|---|---|
| Linear OLS | A fixed degree-1 baseline |
| High-degree OLS | An unregularized polynomial at the chosen high degree (14 in the benchmark) |
| Validation-selected OLS | Degree with the lowest validation RMSE over degrees 1 through 14 |
| High-degree ridge | The same high-degree basis, with a penalty chosen by validation RMSE |

The basis is [1, x, x², …]. OLS minimizes the residual sum of squares. Ridge adds λ times the sum of squared non-intercept coefficients. Larger penalties pull those coefficients towards zero. The fitted models use the training set, and validation chooses the settings. The degree sweep plots test error for diagnosis after fitting. Choosing a degree by inspecting that test curve would turn the test set into another validation set.

### Results

Mean test RMSE for the sine signal at noise SD .2:

| Method | 24 training points | 48 | 120 | 240 |
|---|---:|---:|---:|---:|
| Linear OLS | .706 | .684 | .680 | .671 |
| High-degree OLS | 870.610 | .476 | .219 | .207 |
| Validation-selected OLS | .375 | .226 | .211 | .204 |
| High-degree ridge | .635 | .271 | .212 | .205 |

With 24 points, increasing degree from 1 to 14 lowered mean training RMSE from .633 to .140. With degree 14, some fits oscillated severely near the ends of [−1, 1], where a small sample may have few points. The mean test RMSE of 870.610 reflects extreme failures across only five seeds. The median was 105.968 and the range was 1.262–3042.151. With 240 points, the degree-14 model had enough coverage to achieve a mean test RMSE of .207. The linear model's error stayed around .67 because a line cannot capture the sine shape.

Test RMSE includes fresh response noise. A predictor equal to f has population RMSE .2 when noise SD is .2. The project also reports **true signal RMSE**, which compares each prediction against f(x) at the test inputs. That directly measures how well the fitted curve recovered the signal. Test R² compares squared error against predicting the test-response mean.

## Implementation and scope

The project reuses the HW4 logistic gradient descent, Gaussian parameter estimates, tree growth and prediction, forest bootstrap, voting and OOB logic, training-based standardization, confusion matrix and metrics. The KNN voting was adapted to reuse one distance ordering for all candidate neighborhood sizes. The Gaussian scoring step was completed in log space. The Gini split retains the homework criterion and uses cumulative class counts over sorted points. The forest uses scikit-learn decision trees as base learners, as in the submitted implementation. Both SVMs use scikit-learn’s SVC optimizer. The RBF variant supplies the precomputed kernel matrix using the HW4 formula with SciPy pairwise distances.

The regression study uses HW5's polynomial basis, least squares, ridge, prediction, MSE and random split. The validation sweeps extend the submitted functions. Ridge uses the homework's penalty on the original polynomial coefficients, so the penalty depends on the basis and feature units. Results apply to these synthetic generators, five-seed runs and hyperparameter grids. The raw CSVs include every seed so individual failures stay visible.
