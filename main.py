from app.loader import load_model
from app.utils import build_applicant_from_dict
from app.predict import two_stage_predict
import yaml

# Load model
config=yaml.safe_load(open("config.yaml"))

load_model(config)

cls,reg=load_model(config)

def run_cli():
    data={
    'no_of_dependents':input("Enter the number of dependens: "),
    'education':'Graduate',
    'self_employed':"No",
    'income_annum':1200000,
    'loan_amount':30000,
    'loan_term':12,
    'cibil_score':80,
    'residential_assets_value':2000000,
    'commercial_assets_value':2000000,
    'luxury_assets_value':0,
    'bank_asset_value':55000,
    }
    df=build_applicant_from_dict(data,list(cls.feature_names_in_))
    print(two_stage_predict(cls,reg,df))
if __name__=='__main__':
    run_cli()
