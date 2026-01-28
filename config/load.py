import yaml
from config.schema import Config

def load_config(path="config/config.yaml"):
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Config(**raw)
