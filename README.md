# llm-interceptor-proxy

A local HTTP proxy that sits between a client app and the Anthropic Claude API. It accepts the same
`POST /v1/messages` request a client would send to Anthropic, reduces the input tokens used by
attachments (images, PDFs, fetched web pages), forwards the optimized request, and returns the answer
unchanged. It aims to prove the gain with before/after token counts and an answer-quality check.

> Status: early development. Only the project skeleton exists so far.
