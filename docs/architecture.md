# Initial Architecture

## Synchronous request flow
Browser/client -> API -> application modules -> PostgreSQL and Redis.

## Asynchronous request flow
API -> RabbitMQ -> background worker -> PostgreSQL -> job status/result.

## Planned components
- FastAPI backend and API gateway/rate limiting
- PostgreSQL catalogue, inventory, jobs, and recommendation records
- Redis cache and rate-limit counters
- RabbitMQ worker for real asynchronous processing
- ML recommendation module
- Frontend showroom interface
- GitHub Actions CI/CD and AWS EC2 deployment

This document describes the target architecture, not a claim that all components are implemented.
