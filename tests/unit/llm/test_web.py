import pytest

from griptape_nodes_library.llm.web import scrape_url


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/",
        "file:///etc/passwd",
    ],
)
def test_scrape_url_refuses_non_public_destinations(url: str) -> None:
    with pytest.raises(ValueError, match="can't access URL"):
        scrape_url(url)
