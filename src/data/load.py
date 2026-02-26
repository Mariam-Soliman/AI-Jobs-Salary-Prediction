import os
from kaggle.api.kaggle_api_extended import KaggleApi
import pandas as pd
def load_data():
    raw_folder_path='..\\data\\raw\\'
    # checks if folder is empty download data files
    if not os.listdir(raw_folder_path):
        api=KaggleApi()
        api.authenticate()
        api.dataset_download_files("bismasajjad/global-ai-job-market-and-salary-trends-2025",path=raw_folder_path,unzip=True)
    
    #join data files into one data frame
    df1 = pd.read_csv(os.path.join(raw_folder_path,'ai_job_dataset.csv'))
    df2 = pd.read_csv(os.path.join(raw_folder_path,'ai_job_dataset1.csv'))
    df = pd.concat([df1, df2], ignore_index=True)
    X=df.drop(['salary_usd'],axis=1)
    y=df['salary_usd']
    return X,y