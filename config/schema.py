from pydantic import BaseModel, Field

class ArcFaceCfg(BaseModel):
    margin: float
    scale: float

class TrainingCfg(BaseModel):
    P: int = Field(gt=0)
    K: int = Field(gt=0)
    epochs: int = Field(gt=0)
    learning_rate: float
    embed_dim: int
    arcface: ArcFaceCfg

class TrainiumCfg(BaseModel):
    multi_core: bool

class S3Cfg(BaseModel):
    bucket: str
    train_shards: str
    checkpoints_prefix: str

class InferenceCfg(BaseModel):
    threshold_accept: float
    threshold_update: float

class ActiveLearningCfg(BaseModel):
    max_daily_reviews: int

class Config(BaseModel):
    environment: str
    training: TrainingCfg
    trainium: TrainiumCfg
    s3: S3Cfg
    inference: InferenceCfg
    active_learning: ActiveLearningCfg
