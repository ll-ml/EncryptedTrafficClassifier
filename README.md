# Machine Learning Project
* To train a new model run:
```
python3 logreg.py --train --data datasets/train_set.csv --n-train 5000 --model-path models/logreg/nameofmodel.joblib
```

model path is where you want to save the model to once trained to eval it on the test set.



### LogReg:
Accuracy on provided dataset: 0.6631

Classification report:
              precision    recall  f1-score   support

           0     0.9035    0.3865    0.5414    168573
           1     0.5952    0.9562    0.7337    159023

    accuracy                         0.6631    327596
   macro avg     0.7494    0.6714    0.6376    327596
weighted avg     0.7539    0.6631    0.6348    327596

### SVM:
Accuracy on provided dataset: 0.7998

Classification report:
              precision    recall  f1-score   support

           0     0.9004    0.6869    0.7793    168573
           1     0.7348    0.9194    0.8168    159023

    accuracy                         0.7998    327596
   macro avg     0.8176    0.8032    0.7980    327596
weighted avg     0.8200    0.7998    0.7975    327596



### LightGBM:
Accuracy on provided dataset: 0.7452

Classification report:
              precision    recall  f1-score   support

           0     0.9837    0.5133    0.6746    168573
           1     0.6576    0.9910    0.7906    159023

    accuracy                         0.7452    327596
   macro avg     0.8206    0.7521    0.7326    327596
weighted avg     0.8254    0.7452    0.7309    327596


# Best Model so far SVM with polynomial kernel
SVM with polynomial kernel of degree 3:

Accuracy on provided dataset: 0.8229

Classification report:
              precision    recall  f1-score   support

           0     0.8001    0.8743    0.8355    168573
           1     0.8522    0.7684    0.8081    159023

    accuracy                         0.8229    327596
   macro avg     0.8261    0.8213    0.8218    327596
weighted avg     0.8254    0.8229    0.8222    327596

Very balanced its malware classification is lower but its not overflagging benign traffic in the way the GBM does. Total accuracy is highest by a large margin.

To train this model yourself use:
```
python3 svm.py --train --data datasets/train_set.csv --n-train 5000 --model-path models/svm/svm2.joblib --kernel poly
```


# Polynomial SVM with degree 2

Accuracy on provided dataset: 0.8349

Classification report:
              precision    recall  f1-score   support

           0     0.8418    0.8363    0.8390    168573
           1     0.8277    0.8333    0.8305    159023

    accuracy                         0.8349    327596
   macro avg     0.8347    0.8348    0.8348    327596
weighted avg     0.8349    0.8349    0.8349    327596

To train this model yourself use:
```
python3 svm.py --train --data datasets/train_set.csv --n-train 5000 --model-path models/svm/svm2.joblib --kernel poly --degree 2
```