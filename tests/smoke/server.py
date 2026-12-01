"""Start the real FastAPI service with isolated fake-model smoke configuration."""

from app.__main__ import main as run_service
from app.core import settings
from app.schemas.llm import FakeModelName
from app.schemas.prompts import ChatPrompts


def main() -> None:
    if not settings.USE_FAKE_MODEL:
        raise ValueError("The smoke server requires USE_FAKE_MODEL=true")
    settings.MODE = "prod"
    settings.DEFAULT_MODEL = FakeModelName.FAKE
    settings.AVAILABLE_MODELS = {FakeModelName.FAKE}
    settings.NACOS_ENABLED = False
    settings.AUTH_SECRET = None
    settings.APP_TOKEN_SECRET = None
    settings.LAYERED_MEMORY_ENABLED = False
    settings.LOCAL_MEMORY_ENABLED = False
    settings.EMAIL_AUTH_ENABLED = False
    settings.EMAIL_SKILL_ENABLED = False
    settings.VIDEO_ENABLED = False
    settings.VIDEO_SKILL_ENABLED = False
    settings.VOICE_ENABLED = False
    settings.FILE_UPLOAD_ENABLED = False
    settings.chat_prompts = ChatPrompts(
        chat_system="You are a deterministic smoke-test chatbot. Do not call external tools.",
        memory_status_template="Memory status: {status}",
    )
    run_service()


if __name__ == "__main__":
    main()
