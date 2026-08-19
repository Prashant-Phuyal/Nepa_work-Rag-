# FastAPI Service Guide

## Application structure
A production FastAPI service should separate API routes, domain services, schemas, and configuration. Pydantic models validate request and response bodies. Dependency injection makes shared services testable and avoids rebuilding expensive clients on every request.

## Query endpoint
The RAG service exposes `POST /api/v1/query`. The JSON body contains a required `question` string and a `stream` boolean. Non-streaming requests return one JSON object. Validation failures should use 4xx status codes and unexpected failures should return a generic 500 response without leaking internals.

## Health checks
A health endpoint reports the service version, configured model provider, vector collection, and indexed chunk count. A collection with no indexed chunks is degraded rather than healthy because retrieval cannot answer grounded questions.

## API documentation
FastAPI generates OpenAPI documentation automatically. Swagger UI is available at `/docs` and the raw OpenAPI schema at `/openapi.json`.
