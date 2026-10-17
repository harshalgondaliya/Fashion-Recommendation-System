# AI-Powered Fashion Recommendation and Smart Outfit Builder

A student project for fashion showroom catalogue browsing and explainable outfit recommendations.

## Current implementation
- FastAPI application
- Root endpoint: `/`
- Basic process health endpoint: `/health`
- Interactive API documentation: `/docs`
- Initial automated API smoke tests

Database integration, recommendation algorithms, frontend, caching, asynchronous processing, and cloud deployment are planned stages, not completed features.

## Prerequisites
- Python 3.12 recommended for the project environment
- Git
- Docker Desktop with Docker Compose
- VS Code

## Local environment
Copy `.env.example` to `.env` if `.env` does not already exist. Change local passwords if needed. Never commit `.env`.

## Run with Docker
```powershell
docker compose config
docker compose up --build -d
docker compose ps
```

Open:
- API: http://localhost:8000/
- Health: http://localhost:8000/health
- Swagger UI: http://localhost:8000/docs
- RabbitMQ management: http://localhost:15673/

## Run tests in Docker
```powershell
docker compose exec backend pytest -q
```

## Stop containers
```powershell
docker compose down
```

To also remove the local PostgreSQL volume and its data, use `docker compose down -v`. This is destructive.

## Git
Review changes before committing:
```powershell
git status
git diff
```

## Planned work
1. Product dataset and explainable ML recommendation baseline.
2. PostgreSQL models, migrations, catalogue and inventory APIs.
3. Redis caching and rate limiting.
4. RabbitMQ worker and persistent job status.
5. Frontend showroom experience.
6. Automated testing, load testing and fault handling.
7. GitHub Actions CI/CD and AWS EC2 deployment.
8. now i connect to harshal's repo


## Git Push (Send the data to Github)
Review changes before committing:
```powershell
git add .
git commit -m "Changes"
git push
```

## Git Fetch (Fetch or Get Updated data from Github)
Review changes before committing:
```powershell
git pull
```