from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    line_channel_access_token: str
    line_channel_secret: str
    admin_user_id: str
    database_path: str = "./water_level.db"
    public_base_url: str = "https://your-ngrok-url.ngrok-free.app"

    class Config:
        env_file = ".env"
        extra   = "ignore"

settings = Settings()