from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _read_text(relative_path: str) -> str:
    path = PROJECT_ROOT / relative_path
    assert path.is_file(), f"Missing file: {path}"
    return path.read_text(encoding="utf-8")


def test_dockerfiles_use_non_root_appuser() -> None:
    for rel_path in ("Dockerfile", "services/mock-erp/Dockerfile"):
        content = _read_text(rel_path)
        assert "USER appuser" in content, f"{rel_path} must declare 'USER appuser'"


def test_mock_erp_dockerfile_jvm_memory_flags() -> None:
    content = _read_text("services/mock-erp/Dockerfile")
    assert "-XX:MaxRAMPercentage=75.0" in content
    assert "-XX:MaxMetaspaceSize=128m" in content


def test_docker_compose_security_and_resource_guardrails() -> None:
    content = _read_text("docker-compose.yml")
    assert "condition: service_healthy" in content
    assert "no-new-privileges:true" in content
    assert "mem_limit" in content


def test_dockerignore_excludes_sensitive_and_cache_files() -> None:
    content = _read_text(".dockerignore")
    assert ".env" in content
    assert "jieba.cache" in content
