# 🎬 YouTube Monetization Modeler: End-to-End ML & Streamlit App

## 📌 Project Overview
This project replicates an **end-to-end ML pipeline** for predicting YouTube video ad revenue.  
The goal is to **clean, process, model, and visualize** YouTube video data to estimate potential revenue for creators or analysts.  

The project demonstrates skills in **data cleaning, feature engineering, regression modeling, and interactive web applications**.  
All Python code was implemented in **VS Code** and visualized using **Streamlit**.  

---

## 🧩 Business Use Cases
- **Revenue Estimation:** Predict potential ad revenue based on video metrics.  
- **Content Strategy:** Identify high-performing content types and trends.  
- **Performance Insights:** Compare model predictions with actual revenue to optimize video strategy.  
- **Analytics Dashboard:** Monitor revenue distribution, top-performing categories, and correlation trends.  
- **Model Insights:** Select the best regression model based on R² score and feature importance.

---

## 🔧 Tech Stack
- **Python (Pandas, NumPy, Matplotlib, Seaborn):** Data cleaning, feature engineering, and visualization.  
- **Scikit-learn:** Linear Regression, Ridge, Random Forest, Gradient Boosting, Decision Tree.  
- **Streamlit:** Interactive web app for prediction and analytics dashboards.  
- **Joblib:** Save and load trained models and preprocessing objects.  
- **VS Code:** Python coding and project execution environment.  

---

## 🛠 Data Cleaning & Preprocessing
- Checked all columns for **nulls, duplicates, and inconsistent values**.  
- Filled missing numerical values using **mean imputation**.  
- Removed duplicate rows to ensure dataset consistency.  
- Converted `date` column to datetime and derived **year, month, day, day_of_week** features.  
- Created derived features:  
  - `engagement_rate = (likes + comments) / views`  
  - `average_watch_time = watch_time_minutes / views`  
  - `subscriber_ratio = views / subscribers`  
- One-hot encoded categorical variables: `category`, `device`, `country`.  

---

## ⚡ Models Trained
- **Linear Regression**  
- **Ridge Regression**  
- **Random Forest Regressor**  
- **Gradient Boosting Regressor**  
- **Decision Tree Regressor**  

The **best model** is automatically selected based on **R² score**.  

---

## 🗄 Saved Artifacts
All trained models and preprocessing objects are saved in `model_artifacts/`:

- `Linear Regression_model.pkl` → Best model  
- `scaler.pkl` → StandardScaler for features  
- `training_columns.pkl` → Feature columns used for model  
- `results.pkl` → Performance metrics of all models  

---

## 📊 Streamlit Features

### 1. Predict Revenue
- Input video performance metrics: `views`, `likes`, `comments`, `watch_time`, `video_length`, `subscribers`.  
- Input video context: `category`, `device`, `country`, `date`.  
- Get **predicted ad revenue** in USD.  

### 2. Analytics Dashboard
- Revenue distribution histogram  
- Category-wise average revenue  
- Correlation heatmap  
- Top 5 highest and lowest revenue videos  

### 3. Model Insights
- Compare models with **MSE, MAE, R²** metrics  
- Feature importance visualization for top predictors  
- Automatically identifies the best model  

---

## 📂 Project Workflow
1. **Load dataset** → `youtube_ad_revenue_dataset.csv`  
2. **Data cleaning & preprocessing** → Handle nulls, derive features, encode categoricals  
3. **Train models** → Linear Regression, Ridge, Random Forest, Gradient Boosting, Decision Tree  
4. **Save artifacts** → Scaler, training columns, results, best model  
5. **Streamlit app** → Predict revenue, view dashboards, and insights  

---

## 📂 File Structure

YOUTUBE_MONETIZATION_MODELER/
│   app.py
│   clean_data.py
│   README.md
│   requirements.txt
│   youtube_ad_revenue_dataset.csv
│
├───model_artifacts
│       Linear Regression_model.pkl
│       results.pkl
│       scaler.pkl
│       training_columns.pkl
│
└───Screenshots
        Screenshot_1.png
        Screenshot_2.png
        Screenshot_3.png
        Screenshot_4.png
        Screenshot_5.png
        Screenshot_6.png
        Screenshot_7.png
        Screenshot_8.png
        Screenshot_9.png
        Screenshot_10.png

---

## 📌 How to Run
1. Install dependencies:  
   ```bash
   pip install -r requirements.txt

2. Run Python script: python clean_data.py

3. Launch Streamlit app: python -m streamlit run app.py

---

## 📚 Dataset Source

Synthetic dataset of YouTube video metrics and ad revenue by Guvi

Columns include:
video_id, date, category, device, country,
views, likes, comments, watch_time_minutes, video_length_minutes, subscribers,
ad_revenue_usd (target variable)

---

## 📸 Project Outcome

Here are screenshots of the Power BI dashboard and project outcome:

![Project Outcome 1](Screenshots/Screenshot_1.png)  
![Project Outcome 2](Screenshots/Screenshot_2.png)  
![Project Outcome 3](Screenshots/Screenshot_3.png)  
![Project Outcome 4](Screenshots/Screenshot_4.png)  
![Project Outcome 5](Screenshots/Screenshot_5.png)  
![Project Outcome 6](Screenshots/Screenshot_6.png)  
![Project Outcome 7](Screenshots/Screenshot_7.png)  
![Project Outcome 8](Screenshots/Screenshot_8.png)  
![Project Outcome 9](Screenshots/Screenshot_9.png)  
![Project Outcome 10](Screenshots/Screenshot_10.png)  


---

## 📜 License
This project is for educational purposes only.
