- **ScrapeWeb** and the **WebScraper** tool only fetch public HTTP(S) addresses. A URL, or a
  redirect, that points at a private, loopback, or link-local address (such as a cloud metadata
  endpoint) now fails with "can't access URL".
