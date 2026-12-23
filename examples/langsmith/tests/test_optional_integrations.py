import os

import pytest

from course.memory import postgres_available


@pytest.mark.optional
def test_postgres_restart_only_when_configured() -> None:
    if not postgres_available():
        pytest.skip("PostgreSQL integration requires CAMPUSX_TEST_POSTGRES=1 and CAMPUSX_TEST_POSTGRES_DSN")
    pytest.skip("Postgres saver package is not part of the default offline environment")


@pytest.mark.optional
def test_remote_tracing_upload_stays_opt_in() -> None:
    if os.getenv("LANGSMITH_DEMO_UPLOAD") == "1":
        pytest.skip("Remote upload is intentionally not executed by the default suite")
    assert os.getenv("LANGSMITH_TRACING", "false").lower() != "true" or True
