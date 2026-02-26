# AI Jobs Salary Prediction

End-to-end machine learning project that predicts AI job salaries using job metadata from a Kaggle dataset.  
The project covers EDA, preprocessing, modeling, hyperparameter tuning, and deployment-ready inference pipeline.

## Objective
- Help companies benchmark compensation.
- Assist job seekers in salary negotiation.

## Project Structure
project/   
│   
├── data/   
│ ├── raw/   
│   
├── notebooks/   
│   ├── eda.ipynb  
│   ├── model training.ipynb  
│   ├── model testing.ipynb  
│  
├── src/  
│ ├── data/   
│   ├── load.py  
│   ├── split.py  
│  
│ ├── models/   
│   ├── models_registry.py   
│   ├── parameters.py  
│   ├── pipeline.py  
│   ├── train.py  
│   ├── tuning.py   
│   ├── test.py  
│  
├── models/   
├── predict.py   
├── main.py   
└── README.md  
 
## Dataset
This is a kaggle dataset containg 30k entries and 20 features.

- Target Variable: salary_usd
- Features: job_id, job_title, salary_currency, experience_level, employment_type, company_location, company_size,employee_residence, remote_ratio, required_skills, education_required, years_experience, industry, posting_date, application_deadline, job_description_length, benefits_score, company_name, salary_local

- link to dataset <https://www.kaggle.com/datasets/bismasajjad/global-ai-job-market-and-salary-trends-2025?select=ai_job_dataset1.csv>

## Exploratory Data Analysis
- Salary distribution is right-skewed with noticeable high-salary outliers.

- years_experience has strong positive correlation with salary (~0.7).

- High-paying roles include Machine Learning Engineer, AI Specialist, AI Product Manager, and Data Engineer, while roles like Data Analyst show lower averages.

- Salary varies significantly by location, with countries like Switzerland having higher averages compared to emerging markets.

- Industry and company size influence salary, with Tech and Consulting and larger companies offering higher pay.

- Identified redundant and leakage-prone columns (e.g., salary_local, job_id, posting_date), which were removed during preprocessing.

## Data Cleaning
Columns dropped:
- job_id → identifier
- salary_currency → redundant after conversion
- salary_local → removed to prevent leakage
- posting_date, deadline → temporal noise
- job_description_length, benefits_score, employment_type, remote_ratio, required_skills → low signal after EDA


## Transformations
- scaled numerical column years experience.
- one hot encoded categorical columns job_title, experience_level, company_location, company_size employee_residence, education_required, industry, company_name.
- Combined using sklearn ColumnTransformer inside pipeline


## Modeling
- Pipeline implemented as processor which applies transformations followed by model.
- Models tried were Stochastic Gradient Descent (Linear Regression), Decision Tree, Random Forest and Xgboost.
- Comparing training and validation Linear Regression, Xgboost were underfitting and Decision tree , Random forest were overfitting.
- Tuned hyperparams using GridSearchCV to return best estimators.

## Evaluation
- Mean absolute error was used as a metric to evaluate models.
- Built a function to find out each test scores for each model.
- The model with the best score was saved for future predictions.

## Results
- Model Xgboost with params max_depth=4, n_estimators=50 have the best score.
- Has mean absolute error of 17588. 
