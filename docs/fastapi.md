# FastAPI

## Overview
FastAPI is a Python web framework designed for building HTTP APIs. It uses Python type hints for request validation, serialization, and API documentation.

## API Routes
An API route connects an HTTP method and URL path to a Python function. Common methods include GET for retrieving resources, POST for creating or processing data, PUT or PATCH for updates, and DELETE for removal.

## Request Validation
FastAPI uses Pydantic models to validate structured request bodies. A request model can define required fields, optional fields, and data types. Invalid input is rejected before the route handler processes the request.

## Dependency Injection
FastAPI provides a dependency injection mechanism through `Depends`. Dependencies can provide reusable functionality such as authentication checks, database sessions, configuration, or shared request logic.

## Response Models
Response models define the structure of data returned by an endpoint. They can validate output and make the API contract explicit.

## Streaming Responses
FastAPI can return streaming responses when an application needs to send data incrementally instead of waiting for the entire response to be generated. Streaming is useful for long-running or token-by-token AI responses.

## Error Handling
Applications can return HTTP errors using structured exception handling. A consistent error response makes API failures easier for clients to understand and debug.

## API Documentation
FastAPI can generate interactive API documentation from route definitions, type annotations, and request/response models. This makes it easier for developers to inspect and test endpoints.

## Source
Document: fastapi.md
