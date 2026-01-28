from pydantic import BaseModel


class ServiceConfig(BaseModel):
    farm_id: str
    gallery_s3_uri: str
    threshold_accept: float
    threshold_update: float
    max_candidates: int = 5

