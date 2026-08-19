# Docker

## Overview
Docker is a platform for packaging applications and their dependencies into containers. Containers provide a consistent environment for running an application.

## Images
A Docker image is a packaged filesystem and configuration used to create containers. Images are normally built from a Dockerfile or obtained from an image registry.

## Containers
A container is a running instance of an image. Containers are isolated processes that share the host operating system kernel while maintaining their own application filesystem and configuration.

## Dockerfile
A Dockerfile describes how to build an image. Common instructions include selecting a base image, copying application files, installing dependencies, defining environment variables, exposing ports, and specifying the command used to start the application.

## Environment Variables
Environment variables allow configuration to be supplied without hard-coding values into application source code. API keys, database URLs, model names, and environment-specific settings are commonly configured this way.

## Port Mapping
A container can expose an application port, while Docker can map that port to a port on the host machine. This allows services running inside containers to be accessed from the host.

## Docker Compose
Docker Compose can define multiple related services in one configuration. A RAG application might use Compose to run the API service together with a Qdrant service.

## Reproducibility
Containerization can make development and evaluation more reproducible because the application and its runtime dependencies are described in version-controlled configuration.

## Source
Document: docker.md
