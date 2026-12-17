"""Settings. Override any of them with FACEAPP_* env vars or server/.env."""
import secrets
from functools import cached_property
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

SERVER_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=SERVER_DIR / ".env", env_prefix="FACEAPP_", extra="ignore")

    data_dir: Path = SERVER_DIR / "data"
    # A FaceFusion 3.7+ checkout and the interpreter it was installed into.
    facefusion_dir: Path = Path.home() / "Projects/facefusion"
    facefusion_python: Path | None = None
    # An interpreter with torch, diffusers >= 0.38, transformers and peft.
    diffusion_python: Path = Path.home() / "Projects/wan-i2v-studio/.venv/bin/python"
    # Folder searched for BFS head LoRAs before Hugging Face is asked.
    lora_dir: Path = SERVER_DIR / "loras"
    qwen_repo: str = "Qwen/Qwen-Image-Edit-2511"
    flux_repo: str = "black-forest-labs/FLUX.2-klein-4B"

    max_sources: int = 8
    max_image_mb: int = 40
    max_video_mb: int = 500
    min_free_disk_gb: float = 2.0
    worker_idle_seconds: int = 600  # then the GPU memory is handed back

    @property
    def ff_python(self) -> Path:
        return self.facefusion_python or self.facefusion_dir / "venv/bin/python"

    @property
    def ff_models(self) -> Path:
        return self.facefusion_dir / ".assets/models"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @cached_property
    def token(self) -> str:
        """Access token, created on first use and readable by this user only."""
        path = self.data_dir / "token"
        if not path.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            path.touch(mode=0o600)
            path.write_text(secrets.token_urlsafe(32))
        return path.read_text().strip()


settings = Settings()
