# AI-Powered Fashion Recommendation and Smart Outfit Builder

A student project for fashion showroom catalogue browsing and explainable outfit recommendations.

## Project Progress

### Stage 1: Backend Foundation ✅
- Created the FastAPI application.
- Added root (`/`) and health (`/health`) endpoints.
- Added interactive API documentation (`/docs`).
- Created initial automated API smoke tests.

### Stage 2: Dataset Preparation and Initial ML ✅
- Cleaned the H&M article catalogue.
- Cleaned the Fashion Product Images catalogue (approximately 44,000 images).
- Prepared a sample of 200,000 H&M transaction rows.
- Trained the initial Apriori model.
- Generated 1,295 association rules and preliminary evaluation metrics.

*Note: The ML results are preliminary. The two datasets have different product IDs and must not be joined without a valid mapping.*

### Stage 3: Hybrid Recommendation Engine ⏳
- Improve ML evaluation.
- Combine Apriori rules with category and colour compatibility.
- Include popularity, recency, and customer behaviour where available.
- Add cold-start recommendations and explainable results.

### Stage 4: System Design and Backend Integration ⏳
- PostgreSQL models, migrations, and catalogue APIs.
- Integrate the recommendation engine with FastAPI.
- Redis caching and rate limiting.
- RabbitMQ workers and persistent job status.
- Logging, error handling, and API testing.

### Stage 5: Frontend Showroom Experience ⏳
- Build the product browsing interface.
- Display recommended products and compatible outfits.
- Connect the frontend to the backend.
- Show recommendation explanations.

### Stage 6: Testing and Deployment ⏳
- Automated and load testing.
- Docker configuration and fault handling.
- GitHub Actions CI/CD.
- AWS EC2 deployment.

## Prerequisites
- Python 3.12 recommended
- Git
- Docker Desktop with Docker Compose
- VS Code

## Local Environment
Copy `.env.example` to `.env` if it does not already exist.
Never commit `.env` or secrets.

## Run with Docker
```powershell
docker compose config
docker compose up --build -d
docker compose ps
```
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