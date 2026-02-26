from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LinearRegression

def build_pipeline(model):
    num_cols=['years_experience']
    cat_cols=['job_title','experience_level','company_location','company_size','employee_residence','education_required',
              'industry','company_name']


    processor=ColumnTransformer([
        ('num',StandardScaler(),num_cols),
        ('cols',OneHotEncoder(),cat_cols)
    ],remainder='drop')

    pipeline=Pipeline([
        ('processor',processor),
        ('model',model)
    ])

    return pipeline