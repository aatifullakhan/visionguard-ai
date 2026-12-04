from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VISIONGUARD_", extra="ignore")

    # When true (the default) detection runs on a lightweight OpenCV
    # heuristic detector instead of a real YOLOv8 model. YOLOv8 (via
    # ultralytics + torch) is a multi-hundred-MB dependency that won't fit
    # a free 512MB hosting tier -- the heuristic detector keeps the whole
    # pipeline (detect -> apply safety rules -> caption -> alert) genuinely
    # running end to end without it. See app/detection.py.
    fake_mode: bool = True

    # Real-time alert latency budget referenced in /stats.
    latency_budget_ms: float = 200.0


settings = Settings()
