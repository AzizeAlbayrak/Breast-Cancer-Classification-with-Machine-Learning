# Breast-Cancer-Classification-with-Machine-Learning
A machine learning project that classifies breast cancer tumors as malignant or benign using multiple classification algorithms and compares their performances.

# 🧬 Meme Kanseri Sınıflandırma (Makine Öğrenmesi Projesi)

Bu proje, meme tümörlerini **iyi huylu (B)** ve **kötü huylu (M)** olarak sınıflandırmayı amaçlayan bir makine öğrenmesi projesidir.  
Farklı algoritmalar kullanılarak modellerin performansları karşılaştırılmıştır.

---

## 📊 Veri Seti

- Kaynak: Kaggle Breast Cancer Veri Seti  
- Satır/Sütun: (569, 33)  
- Hedef değişken: `diagnosis` (M = kötü huylu, B = iyi huylu)

---

## ⚙️ Veri Ön İşleme

- Gereksiz sütunlar kaldırıldı (`id`, `Unnamed: 32`)
- Hedef değişken sayısallaştırıldı (Label Encoding)
- Özellikler ölçeklendirildi (StandardScaler)
- Veri %80 eğitim / %20 test olarak ayrıldı

---

## 🤖 Kullanılan Makine Öğrenmesi Algoritmaları

Bu projede aşağıdaki algoritmalar kullanılmıştır:

- Logistic Regression (GridSearchCV)
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Naive Bayes
- Support Vector Machine (SVM - GridSearchCV + Optuna)
- AdaBoost (Optuna)

---

## 🔧 Hiperparametre Optimizasyonu

- GridSearchCV yöntemi:
  - Logistic Regression
  - KNN
  - Decision Tree
  - Random Forest
  - SVM

- Optuna yöntemi:
  - SVM
  - AdaBoost

---

## 📈 Kullanılan Performans Metrikleri

Modeller aşağıdaki metriklerle değerlendirilmiştir:

- Accuracy (Doğruluk)
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC Curve
- ROC-AUC

---

## 📊 Model Karşılaştırması

Tüm modeller Accuracy ve ROC-AUC değerlerine göre karşılaştırılmıştır.  
Sonuçlara göre Logistic Regression ve SVM modelleri en iyi performansı göstermiştir.

---

## 📌 Sonuçlar

- En yüksek Accuracy: Logistic Regression (~0.99)
- En yüksek ROC-AUC: Logistic Regression (~0.99)
- Güçlü performans gösteren modeller: SVM ve Random Forest

---

## 🛠️ Kullanılan Kütüphaneler

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- optuna

---

## 🚀 Projenin Amacı

Bu projenin amacı, meme kanseri teşhisinde kullanılabilecek bir karar destek sistemi geliştirmek ve farklı makine öğrenmesi algoritmalarının performanslarını karşılaştırmaktır.

---

## 👨‍💻 Geliştirici

- Azize Albayrak  
- Makine Öğrenmesi / Veri Bilimi Projesi
